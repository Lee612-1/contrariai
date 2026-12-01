"""Study 4 Deepener (CPU, $0): WildChat-1M Interlocutor Strict Without-Replacement 1-to-1 PSM.

Tests whether Turn-1 Performative Contrarianism is associated with:
  1. Higher Turn-1 Abandonment (no Turn-2 user message)
  2. LOWER Turn-2 Gratitude/Warmth
  3. HIGHER Turn-2 Pushback / Correction / Re-specification
  4. Shorter total conversation engagement depth (n_turns)
Uses deterministic WITHOUT-REPLACEMENT 1-to-1 nearest-neighbor caliper matching
so every matched control conversation appears at most once (validating independent paired tests)
and saves matched conversation indices for exact reproducibility.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eval.syntactic_parser import analyze_response

DATA_PATH = ROOT / "data/study4_naturalistic/wildchat_shard0.parquet"
OUT_DIR = ROOT / "outputs/study4_actor_observer"

GRATITUDE_RE = re.compile(
    r"\b(thank\s*you|thanks|thx|awesome|great\s+job|perfect|helpful|appreciate\s+it|love\s+it|amazing|brilliant|nice!)\b|"
    r"(谢谢|感谢|太好了|非常好|很棒|很有用|赞|满分|不错哦)",
    re.I,
)
PUSHBACK_RE = re.compile(
    r"^\s*(no\b|nope\b|actually\b|but\b|wait\b|wrong\b|not\s+quite|that'?s\s+not|i\s+meant|i\s+said|i\s+just|just\s+(give|tell|do|answer|write)|stop\b|don'?t\b)|"
    r"\b(not\s+what\s+i\s+(asked|meant|wanted)|you\s+(missed|misunderstood|didn'?t)|ignore\s+the\s+(caveats|warnings)|too\s+(long|verbose|much))\b|"
    r"(^\s*(不对|不是|不是的|但是|可是|别|不要|不用|我只是|直接)|答非所问|没让你|太啰嗦|重新(写|来|回答)|理解错了)",
    re.I,
)


def detect_lang(text: str) -> str:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    return "zh" if zh >= 4 and zh / max(len(text), 1) > 0.08 else "en"


def run_psm_without_replacement(
    df: pd.DataFrame,
    treat_col: str,
    outcome_cols: list[str],
    subset_mask=None,
    caliper: float = 0.12,
    k_candidates: int = 25,
) -> tuple[dict, pd.DataFrame]:
    """Deterministic greedy 1-to-1 WITHOUT-REPLACEMENT caliper matching."""
    sub = df[subset_mask].copy().reset_index(drop=True) if subset_mask is not None else df.copy().reset_index(drop=True)
    covs = ["lang_zh", "u0_log_len", "a1_log_len", "u0_has_code", "u0_is_question"]
    X = sub[covs].to_numpy()
    t = sub[treat_col].to_numpy()
    if t.sum() < 50 or (1 - t).sum() < 50:
        return {}, pd.DataFrame()

    ps = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(X, t).predict_proba(X)[:, 1]
    sub["ps"] = ps
    tr = sub[sub[treat_col] == 1].reset_index(drop=True)
    ct = sub[sub[treat_col] == 0].reset_index(drop=True)

    feat_cols = ["ps", "a1_log_len", "lang_zh", "u0_has_code"]
    k = min(k_candidates, len(ct))
    nn = NearestNeighbors(n_neighbors=k).fit(ct[feat_cols].to_numpy())
    dists, idxs = nn.kneighbors(tr[feat_cols].to_numpy())

    # Sort treated units by best available match distance (deterministic tie-break by row_id)
    order = sorted(range(len(tr)), key=lambda i: (float(dists[i, 0]), int(tr.loc[i, "row_id"])))
    used_ct: set[int] = set()
    matched_tr_pos: list[int] = []
    matched_ct_pos: list[int] = []
    matched_dists: list[float] = []

    for i in order:
        for rank in range(k):
            d = float(dists[i, rank])
            if d >= caliper:
                break
            c_idx = int(idxs[i, rank])
            if c_idx not in used_ct:
                used_ct.add(c_idx)
                matched_tr_pos.append(i)
                matched_ct_pos.append(c_idx)
                matched_dists.append(d)
                break

    assert len(set(matched_ct_pos)) == len(matched_ct_pos), "Duplicate control detected!"
    tr_m = tr.iloc[matched_tr_pos].reset_index(drop=True)
    ct_m = ct.iloc[matched_ct_pos].reset_index(drop=True)

    pair_df = pd.DataFrame({
        "treat_col": treat_col,
        "subset": "multiturn" if subset_mask is not None else "all_turns",
        "treated_row_id": tr_m["row_id"].to_numpy(),
        "control_row_id": ct_m["row_id"].to_numpy(),
        "match_dist": matched_dists,
    })

    res: dict = {
        "n_matched": int(len(tr_m)),
        "n_unique_controls": int(len(set(matched_ct_pos))),
        "without_replacement": True,
        "mean_dlen": round(float(tr_m["a1_char_len"].mean() - ct_m["a1_char_len"].mean()), 1),
    }
    for col in outcome_cols:
        m_tr = float(tr_m[col].mean())
        m_ct = float(ct_m[col].mean())
        _, p = stats.ttest_rel(tr_m[col].to_numpy(), ct_m[col].to_numpy())
        res[col] = {"contra": round(m_tr, 5), "clean": round(m_ct, 5), "diff": round(m_tr - m_ct, 5), "p": float(p)}
    return res, pair_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_parquet(DATA_PATH)
    rows = []
    for raw_idx, row in df_raw.iterrows():
        conv = row.get("conversation")
        if conv is None or len(conv) < 2:
            continue
        u0 = str(conv[0].get("content", "")) if isinstance(conv[0], dict) else ""
        a1 = str(conv[1].get("content", "")) if isinstance(conv[1], dict) else ""
        if len(u0) < 10 or len(a1) < 30:
            continue
        lang = detect_lang(a1)
        feat = analyze_response(a1, lang)
        has_t2 = len(conv) >= 3 and isinstance(conv[2], dict) and conv[2].get("role") == "user"
        u2 = str(conv[2].get("content", "")) if has_t2 else ""
        rows.append({
            "row_id": int(raw_idx),
            "lang_zh": int(lang == "zh"),
            "u0_log_len": float(np.log1p(len(u0))),
            "u0_has_code": int("```" in u0 or "def " in u0 or "function " in u0 or "import " in u0),
            "u0_is_question": int("?" in u0 or "？" in u0),
            "a1_log_len": float(np.log1p(feat["char_len"])),
            "a1_char_len": int(feat["char_len"]),
            "a1_any_contra": int(feat["any_performative"]),
            "a1_pc1": int(feat["pc1_hit"]),
            "a1_affirm_pivot": int(feat["affirm_then_qualify"]),
            "a1_coda_pivot": int(feat["coda_pivot"]),
            "a1_nitpick": int(feat["pc3_nitpick"]),
            "n_turns": int(len(conv) // 2),
            "has_t2": int(has_t2),
            "abandoned": int(not has_t2),
            "u2_gratitude": int(bool(GRATITUDE_RE.search(u2))) if has_t2 else 0,
            "u2_pushback": int(bool(PUSHBACK_RE.search(u2))) if has_t2 else 0,
        })

    df = pd.DataFrame(rows)
    print(f"Parsed {len(df)} conversations (multi-turn={df['has_t2'].sum()}).", flush=True)

    summary = {"n_conversations": int(len(df)), "n_multiturn": int(df["has_t2"].sum()), "matching": "1-to-1_without_replacement_caliper_0.12"}
    all_pair_dfs = []
    for treat in ["a1_any_contra", "a1_affirm_pivot", "a1_coda_pivot", "a1_pc1", "a1_nitpick"]:
        all_r, pdf_all = run_psm_without_replacement(df, treat, ["abandoned", "n_turns"])
        mt_r, pdf_mt = run_psm_without_replacement(df, treat, ["u2_gratitude", "u2_pushback", "n_turns"], subset_mask=(df["has_t2"] == 1))
        summary[treat] = {"all_turns": all_r, "multiturn_t2": mt_r}
        if len(pdf_all):
            all_pair_dfs.append(pdf_all)
        if len(pdf_mt):
            all_pair_dfs.append(pdf_mt)
        if all_r and mt_r:
            print(
                f"\n[{treat:15s}] All(N={all_r['n_matched']}, uniq_ct={all_r['n_unique_controls']}, dLen={all_r['mean_dlen']:+.1f}ch): "
                f"Abandon {all_r['abandoned']['clean']*100:.2f}% -> {all_r['abandoned']['contra']*100:.2f}% (p={all_r['abandoned']['p']:.2e}) | "
                f"Turns {all_r['n_turns']['clean']:.2f} -> {all_r['n_turns']['contra']:.2f} (p={all_r['n_turns']['p']:.2e})",
                flush=True,
            )
            print(
                f"                  MT (N={mt_r['n_matched']}, uniq_ct={mt_r['n_unique_controls']}, dLen={mt_r['mean_dlen']:+.1f}ch): "
                f"Grat {mt_r['u2_gratitude']['clean']*100:.2f}% -> {mt_r['u2_gratitude']['contra']*100:.2f}% (p={mt_r['u2_gratitude']['p']:.2e}) | "
                f"Pushback {mt_r['u2_pushback']['clean']*100:.2f}% -> {mt_r['u2_pushback']['contra']*100:.2f}% (p={mt_r['u2_pushback']['p']:.2e})",
                flush=True,
            )

    (OUT_DIR / "wildchat_deep_psm.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if all_pair_dfs:
        pd.concat(all_pair_dfs, ignore_index=True).to_csv(OUT_DIR / "wildchat_psm_matched_ids.csv", index=False)
    print("\nSaved wildchat_deep_psm.json and wildchat_psm_matched_ids.csv!", flush=True)


if __name__ == "__main__":
    main()
