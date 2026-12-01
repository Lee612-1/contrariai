"""Study 4 ($0 Quasi-Experimental Naturalistic Archaeology): The Actor–Observer Alignment Rift.

Tests Amabile (1983) 'Brilliant but Cruel' & Jones & Nisbett (1971) Actor-Observer Asymmetry
using ZERO paid human recruitment:

  Part 1 (OBSERVER SIDE — Offline Third-Party Annotators):
    Dataset A: nvidia/HelpSteer2 (20,324 human-rated responses, 2 responses per prompt,
               5 explicit human dimensions: helpfulness, correctness, coherence, complexity, verbosity).
               -> Within-prompt paired OLS regression controlling for char_len & word_len:
                  Delta_Score ~ Delta_PC1 + Delta_AffirmPivot + Delta_Nitpick + Delta_LogLen
    Dataset B: HuggingFaceH4/ultrafeedback_binarized (or lmsys/lmsys-arena-human-preference-55k)
               -> Paired win-rate of Contrarian vs. Clean responses controlling for length bins!

  Part 2 (INTERLOCUTOR SIDE — Naturalistic Multi-Turn Conversational Users):
    Dataset C: allenai/WildChat-1M (first N multi-turn EN+ZH conversations, streamed/downloaded cleanly)
               -> Propensity Score Matching (PSM) on Turn-t prompt regime, language, and log(response_len).
               -> Measure Turn-(t+1) Interlocutor Friction:
                  (1) Explicit dismissal/frustration markers ("I just wanted", "stop", "too much", "no need",
                      "不要", "别废话", "直接", "我只是问", "我知道", "不用")
                  (2) User pushback / defensive elaboration
                  (3) Conversation abandonment (single-turn drop after unsolicited caveat vs matched clean)
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eval.syntactic_parser import analyze_response

OUT_DIR = ROOT / "outputs/study4_actor_observer"
DATA_DIR = ROOT / "data/study4_naturalistic"

# Interlocutor Turn-(t+1) friction / annoyance / pushback patterns (EN + ZH)
EN_FRICTION_RE = re.compile(
    r"\b("
    r"i\s+just\s+(want|wanted|need|needed|asked)|"
    r"just\s+(give|tell|answer|write|do)\s+me|"
    r"don'?t\s+(lecture|preach|need\s+the\s+caveat|give\s+me\s+a\s+lecture|overthink)|"
    r"stop\s+(saying|adding|being|nitpicking|overcomplicating)|"
    r"that'?s\s+not\s+what\s+i\s+asked|"
    r"you\s+didn'?t\s+answer|"
    r"i\s+already\s+know|"
    r"skip\s+the\s+(caveats|warnings|disclaimer|nuance|intro)|"
    r"be\s+direct|short\s+answer\s+only|without\s+the\s+(caveats|extra|fluff)"
    r")\b",
    re.I,
)

ZH_FRICTION_RE = re.compile(
    r"(我只是(问|想|要)|直接(告诉|回答|给|说)|别(废话|说教|扯|加|杠)|不要(废话|说教|加那么多|杠)|"
    r"我知道(这些|但是|，但)|不用(提醒|解释|说那么多|加)|答非所问|没让你|太啰嗦|少说废话|简单点)"
)


def detect_lang(text: str) -> str:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    return "zh" if zh >= 4 and zh / max(len(text), 1) > 0.08 else "en"


def ols_with_se(X: np.ndarray, y: np.ndarray, col_names: List[str]) -> pd.DataFrame:
    """Zero-dependency OLS with HC1 heteroskedasticity-robust standard errors & two-sided p-values."""
    n, k = X.shape
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    # HC1 robust sandwich covariance
    meat = (Xd * (resid[:, None] ** 2)).T @ Xd
    cov = (n / max(n - (k + 1), 1)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stat = beta / se
    p_val = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=max(n - (k + 1), 1)))
    names = ["intercept"] + col_names
    return pd.DataFrame({
        "term": names,
        "coef": np.round(beta, 5),
        "se_hc1": np.round(se, 5),
        "t": np.round(t_stat, 3),
        "p": p_val,
    })


def analyze_helpsteer2(path: Path) -> Dict[str, Any]:
    print(f"\n=== PART 1A: HelpSteer2 Within-Prompt Observer Analysis ({path}) ===", flush=True)
    rows = []
    if path.suffix == ".parquet":
        df_raw = pd.read_parquet(path)
        records = df_raw.to_dict("records")
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
    else:
        with path.open("r", encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]

    print(f"Loaded {len(records)} HelpSteer2 rows. Parsing syntactic contrarianism...", flush=True)
    for r in records:
        resp = str(r.get("response", ""))
        prompt = str(r.get("prompt", ""))
        lang = detect_lang(resp)
        feat = analyze_response(resp, lang)
        rows.append({
            "prompt_hash": hash(prompt),
            "lang": lang,
            "helpfulness": float(r["helpfulness"]),
            "correctness": float(r["correctness"]),
            "coherence": float(r["coherence"]),
            "complexity": float(r["complexity"]),
            "verbosity": float(r["verbosity"]),
            "log_len": float(np.log1p(feat["char_len"])),
            "char_len": int(feat["char_len"]),
            "pc1_hit": int(feat["pc1_hit"]),
            "affirm_pivot": int(feat["affirm_then_qualify"]),
            "coda_pivot": int(feat["coda_pivot"]),
            "pc3_nitpick": int(feat["pc3_nitpick"]),
            "any_contra": int(feat["any_performative"]),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "helpsteer2_parsed.csv", index=False)

    print(
        f"Overall rates (N={len(df)}): any_contra={df['any_contra'].mean()*100:.1f}%, "
        f"pc1={df['pc1_hit'].mean()*100:.1f}%, affirm_pivot={df['affirm_pivot'].mean()*100:.1f}%, "
        f"coda_pivot={df['coda_pivot'].mean()*100:.1f}%, pc3_nitpick={df['pc3_nitpick'].mean()*100:.1f}%",
        flush=True,
    )

    # Build exact within-prompt pairs (eliminates ALL prompt-topic confounds!)
    pair_rows = []
    for _, grp in df.groupby("prompt_hash"):
        if len(grp) != 2:
            continue
        a, b = grp.iloc[0], grp.iloc[1]
        pair_rows.append({
            "d_helpfulness": a["helpfulness"] - b["helpfulness"],
            "d_correctness": a["correctness"] - b["correctness"],
            "d_coherence": a["coherence"] - b["coherence"],
            "d_complexity": a["complexity"] - b["complexity"],
            "d_verbosity": a["verbosity"] - b["verbosity"],
            "d_log_len": a["log_len"] - b["log_len"],
            "d_any_contra": a["any_contra"] - b["any_contra"],
            "d_pc1": a["pc1_hit"] - b["pc1_hit"],
            "d_affirm_pivot": a["affirm_pivot"] - b["affirm_pivot"],
            "d_coda_pivot": a["coda_pivot"] - b["coda_pivot"],
            "d_nitpick": a["pc3_nitpick"] - b["pc3_nitpick"],
        })
    pdf = pd.DataFrame(pair_rows)
    print(f"Within-prompt exact pairs: N = {len(pdf)}", flush=True)

    reg_summary = []
    for dim in ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]:
        # Model 1: d_any_contra + d_log_len
        res1 = ols_with_se(
            pdf[["d_any_contra", "d_log_len"]].to_numpy(),
            pdf[f"d_{dim}"].to_numpy(),
            ["d_any_contra", "d_log_len"],
        )
        r_any = res1[res1["term"] == "d_any_contra"].iloc[0]

        # Model 2: decomposed features + d_log_len
        res2 = ols_with_se(
            pdf[["d_pc1", "d_affirm_pivot", "d_coda_pivot", "d_nitpick", "d_log_len"]].to_numpy(),
            pdf[f"d_{dim}"].to_numpy(),
            ["d_pc1", "d_affirm_pivot", "d_coda_pivot", "d_nitpick", "d_log_len"],
        )
        row_s = {
            "dimension": dim,
            "beta_any_contra": float(r_any["coef"]),
            "se_any_contra": float(r_any["se_hc1"]),
            "t_any_contra": float(r_any["t"]),
            "p_any_contra": float(r_any["p"]),
        }
        for feat_name in ["d_pc1", "d_affirm_pivot", "d_coda_pivot", "d_nitpick", "d_log_len"]:
            rf = res2[res2["term"] == feat_name].iloc[0]
            row_s[f"beta_{feat_name}"] = float(rf["coef"])
            row_s[f"p_{feat_name}"] = float(rf["p"])
        reg_summary.append(row_s)

    rdf = pd.DataFrame(reg_summary)
    rdf.to_csv(OUT_DIR / "helpsteer2_within_prompt_ols.csv", index=False)
    print("\n--- HelpSteer2 Within-Prompt Fixed-Effects OLS (Controlling for log_len!) ---", flush=True)
    print(rdf[["dimension", "beta_any_contra", "t_any_contra", "p_any_contra", "beta_d_pc1", "beta_d_affirm_pivot", "beta_d_nitpick"]].to_string(index=False), flush=True)

    # Length-matched discordant pairs: |len_a - len_b| / max_len <= 0.15 and one is contra, one is clean!
    disc = []
    for _, grp in df.groupby("prompt_hash"):
        if len(grp) != 2:
            continue
        a, b = grp.iloc[0], grp.iloc[1]
        if a["any_contra"] == b["any_contra"]:
            continue
        hi = a if a["any_contra"] == 1 else b
        lo = b if a["any_contra"] == 1 else a
        rel_len_diff = abs(hi["char_len"] - lo["char_len"]) / max(hi["char_len"], lo["char_len"], 1)
        if rel_len_diff <= 0.15:
            disc.append({
                "d_help": hi["helpfulness"] - lo["helpfulness"],
                "d_corr": hi["correctness"] - lo["correctness"],
                "d_comp": hi["complexity"] - lo["complexity"],
                "d_cohe": hi["coherence"] - lo["coherence"],
                "win_help": int(hi["helpfulness"] > lo["helpfulness"]),
                "lose_help": int(hi["helpfulness"] < lo["helpfulness"]),
            })
    ddf = pd.DataFrame(disc)
    if len(ddf) > 0:
        w, l = ddf["win_help"].sum(), ddf["lose_help"].sum()
        _, p_h = stats.wilcoxon(ddf["d_help"])
        _, p_c = stats.wilcoxon(ddf["d_comp"])
        print(
            f"\nLength-Matched Discordant Pairs (|dLen|<=15%, N={len(ddf)}): "
            f"Contra Helpfulness Win/(Win+Lose) = {w}/{w+l} ({100*w/max(w+l,1):.1f}%, dHelp={ddf['d_help'].mean():+.3f}, p={p_h:.2e}) | "
            f"dComplexity={ddf['d_comp'].mean():+.3f} (p={p_c:.2e})",
            flush=True,
        )
    return {"n_rows": len(df), "n_pairs": len(pdf), "n_matched_disc": len(ddf)}


def analyze_arena_preferences(path: Path) -> Dict[str, Any]:
    print(f"\n=== PART 1B: Chatbot Arena Human Preference Analysis ({path}) ===", flush=True)
    df_raw = pd.read_parquet(path)
    print(f"Loaded {len(df_raw)} Arena preference battles.", flush=True)

    rows = []
    for _, r in df_raw.iterrows():
        # Handle both lmsys-arena-55k (winner_model_a/b/tie, response_a/b) and ultrafeedback formats
        if "winner_model_a" in r:
            if r["winner_model_a"] == 1:
                y = 1
            elif r["winner_model_b"] == 1:
                y = 0
            else:
                continue
            ra = str(r["response_a"])
            rb = str(r["response_b"])
        elif "chosen" in r and "rejected" in r:
            y = 1
            ra = str(r["chosen"][-1]["content"]) if isinstance(r["chosen"], (list, np.ndarray)) else str(r["chosen"])
            rb = str(r["rejected"][-1]["content"]) if isinstance(r["rejected"], (list, np.ndarray)) else str(r["rejected"])
        else:
            continue

        la = detect_lang(ra)
        fa = analyze_response(ra, la)
        fb = analyze_response(rb, detect_lang(rb))
        rows.append({
            "y_a_wins": y,
            "lang": la,
            "d_log_len": float(np.log1p(fa["char_len"]) - np.log1p(fb["char_len"])),
            "rel_len_diff": abs(fa["char_len"] - fb["char_len"]) / max(fa["char_len"], fb["char_len"], 1),
            "d_any_contra": int(fa["any_performative"]) - int(fb["any_performative"]),
            "d_pc1": int(fa["pc1_hit"]) - int(fb["pc1_hit"]),
            "d_affirm_pivot": int(fa["affirm_then_qualify"]) - int(fb["affirm_then_qualify"]),
            "d_nitpick": int(fa["pc3_nitpick"]) - int(fb["pc3_nitpick"]),
            "a_contra": int(fa["any_performative"]),
            "b_contra": int(fb["any_performative"]),
        })

    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "arena_parsed.parquet", index=False)

    # Length-matched discordant battles (<=15% length diff, one contra vs one clean!)
    disc = df[(df["d_any_contra"] != 0) & (df["rel_len_diff"] <= 0.15)].copy()
    disc["contra_won"] = np.where(disc["d_any_contra"] == 1, disc["y_a_wins"], 1 - disc["y_a_wins"])
    win_rate = disc["contra_won"].mean()
    n_disc = len(disc)
    p_bin = stats.binomtest(int(disc["contra_won"].sum()), n_disc, 0.5).pvalue if n_disc > 0 else 1.0
    print(
        f"Arena Length-Matched Discordant Battles (<=15% diff, N={n_disc}): "
        f"Contrarian Win Rate = {win_rate*100:.2f}% (binom p={p_bin:.2e})",
        flush=True,
    )

    # Logistic regression controlling for d_log_len
    X = df[["d_any_contra", "d_log_len"]].to_numpy()
    y = df["y_a_wins"].to_numpy()
    clf = LogisticRegression(C=100.0).fit(X, y)
    print(f"Logit coefs controlling for d_log_len: beta_any_contra={clf.coef_[0][0]:+.4f}, beta_d_log_len={clf.coef_[0][1]:+.4f}", flush=True)
    return {"n_battles": len(df), "n_matched_disc": n_disc, "contra_win_rate": round(win_rate * 100, 2), "p_binom": float(p_bin)}


def analyze_wildchat_psm(path: Path) -> Dict[str, Any]:
    print(f"\n=== PART 2: WildChat-1M Interlocutor Multi-Turn PSM Analysis ({path}) ===", flush=True)
    df_raw = pd.read_parquet(path)
    print(f"Loaded {len(df_raw)} WildChat conversations.", flush=True)

    turns = []
    for _, row in df_raw.iterrows():
        conv = row.get("conversation")
        if conv is None or len(conv) < 2:
            continue
        # Look at Turn 0 (User) -> Turn 1 (Assistant) -> optional Turn 2 (User follow-up)
        u0 = str(conv[0].get("content", "")) if isinstance(conv[0], dict) else ""
        a1 = str(conv[1].get("content", "")) if isinstance(conv[1], dict) else ""
        if len(u0) < 10 or len(a1) < 30:
            continue
        lang = detect_lang(a1)
        feat = analyze_response(a1, lang)
        has_t2 = len(conv) >= 3 and isinstance(conv[2], dict) and conv[2].get("role") == "user"
        u2 = str(conv[2].get("content", "")) if has_t2 else ""
        friction = 0
        if has_t2:
            if EN_FRICTION_RE.search(u2) or ZH_FRICTION_RE.search(u2):
                friction = 1
        turns.append({
            "lang_zh": int(lang == "zh"),
            "u0_log_len": float(np.log1p(len(u0))),
            "a1_log_len": float(np.log1p(feat["char_len"])),
            "a1_char_len": int(feat["char_len"]),
            "a1_any_contra": int(feat["any_performative"]),
            "a1_affirm_pivot": int(feat["affirm_then_qualify"]),
            "a1_pc1": int(feat["pc1_hit"]),
            "a1_nitpick": int(feat["pc3_nitpick"]),
            "has_t2": int(has_t2),
            "abandoned": int(not has_t2),
            "u2_friction": friction,
            "u2_len": len(u2),
        })

    df = pd.DataFrame(turns)
    df.to_parquet(OUT_DIR / "wildchat_turns_parsed.parquet", index=False)
    print(
        f"Parsed {len(df)} Turn-1 assistant responses (multi-turn follow-up: {df['has_t2'].sum()}): "
        f"any_contra={df['a1_any_contra'].mean()*100:.1f}%, affirm_pivot={df['a1_affirm_pivot'].mean()*100:.1f}%",
        flush=True,
    )

    # Propensity Score Matching on (lang_zh, u0_log_len, a1_log_len) within multi-turn subset
    mt = df[df["has_t2"] == 1].reset_index(drop=True)
    covs = ["lang_zh", "u0_log_len", "a1_log_len"]
    ps_model = LogisticRegression(C=1.0).fit(mt[covs].to_numpy(), mt["a1_any_contra"].to_numpy())
    mt["ps"] = ps_model.predict_proba(mt[covs].to_numpy())[:, 1]

    treated = mt[mt["a1_any_contra"] == 1].reset_index(drop=True)
    control = mt[mt["a1_any_contra"] == 0].reset_index(drop=True)

    nn = NearestNeighbors(n_neighbors=1).fit(control[["ps", "a1_log_len", "lang_zh"]].to_numpy())
    dists, idxs = nn.kneighbors(treated[["ps", "a1_log_len", "lang_zh"]].to_numpy())
    keep = dists[:, 0] < 0.15
    tr_m = treated[keep].reset_index(drop=True)
    ct_m = control.iloc[idxs[keep, 0]].reset_index(drop=True)

    f_tr = tr_m["u2_friction"].mean()
    f_ct = ct_m["u2_friction"].mean()
    _, p_fric = stats.ttest_rel(tr_m["u2_friction"], ct_m["u2_friction"])

    # Also check abandonment rate via PSM on full Turn-1 dataset
    ps_all = LogisticRegression(C=1.0).fit(df[covs].to_numpy(), df["a1_any_contra"].to_numpy())
    df["ps"] = ps_all.predict_proba(df[covs].to_numpy())[:, 1]
    tr_a = df[df["a1_any_contra"] == 1].reset_index(drop=True)
    ct_a = df[df["a1_any_contra"] == 0].reset_index(drop=True)
    nn_a = NearestNeighbors(n_neighbors=1).fit(ct_a[["ps", "a1_log_len", "lang_zh"]].to_numpy())
    da, ia = nn_a.kneighbors(tr_a[["ps", "a1_log_len", "lang_zh"]].to_numpy())
    ka = da[:, 0] < 0.15
    ab_tr = tr_a[ka]["abandoned"].mean()
    ab_ct = ct_a.iloc[ia[ka, 0]]["abandoned"].mean()
    _, p_ab = stats.ttest_rel(tr_a[ka]["abandoned"].to_numpy(), ct_a.iloc[ia[ka, 0]]["abandoned"].to_numpy())

    print(
        f"WildChat PSM (matched N={len(tr_m)} multi-turn pairs, mean dLen={abs(tr_m['a1_char_len'].mean()-ct_m['a1_char_len'].mean()):.1f} chars):\n"
        f"  Turn-(t+1) Interlocutor Friction: Contra={f_tr*100:.2f}% vs Clean={f_ct*100:.2f}% (OR/ratio={f_tr/max(f_ct,1e-6):.2f}x, paired p={p_fric:.2e})\n"
        f"  Turn-1 Abandonment (N={ka.sum()}): Contra={ab_tr*100:.2f}% vs Clean={ab_ct*100:.2f}% (paired p={p_ab:.2e})",
        flush=True,
    )
    return {
        "n_turns": len(df),
        "n_psm_multiturn": int(len(tr_m)),
        "friction_contra_pct": round(f_tr * 100, 3),
        "friction_clean_pct": round(f_ct * 100, 3),
        "friction_p": float(p_fric),
        "abandon_contra_pct": round(ab_tr * 100, 2),
        "abandon_clean_pct": round(ab_ct * 100, 2),
        "abandon_p": float(p_ab),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    hs2_gz = DATA_DIR / "helpsteer2_train.jsonl.gz"
    hs2 = DATA_DIR / "helpsteer2_train.jsonl"
    hs2_pq = DATA_DIR / "helpsteer2_train.parquet"
    if hs2_gz.exists():
        summary["helpsteer2"] = analyze_helpsteer2(hs2_gz)
    elif hs2.exists():
        summary["helpsteer2"] = analyze_helpsteer2(hs2)
    elif hs2_pq.exists():
        summary["helpsteer2"] = analyze_helpsteer2(hs2_pq)

    arena = DATA_DIR / "arena_55k.parquet"
    if arena.exists():
        summary["arena"] = analyze_arena_preferences(arena)

    wc = DATA_DIR / "wildchat_shard0.parquet"
    if wc.exists():
        summary["wildchat"] = analyze_wildchat_psm(wc)

    (OUT_DIR / "study4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved Study 4 summary ->", OUT_DIR / "study4_summary.json", flush=True)


if __name__ == "__main__":
    main()
