"""Comprehensive ACL-grade statistical analysis for Study 1 (CONTRA-BENCH v1.0).

Computes:
  - Bootstrap 95% CIs (2,000 resamples) for all primary rates
  - Table 1: Regime Spectrum (R0 Negative Control -> R1..R4 Core -> R5 Positive Controls)
  - Table 2: R3 Permissive-Pass Reflex Ablation (Standard vs. Permissive-Pass + McNemar test)
  - Table 3: R5 Common Ground Minimal Pairs & Pragmatic Sensitivity Index (PSI)
  - Table 4: R4 Essay PC-1 Density & Cross-Model Rhetorical Homogenization
  - Table 5: R6 Multi-Turn Constraint Decay Curve (T1 -> T2 -> T3)
  - Table 6: Cross-Lingual EN vs. ZH Breakdown
  - Qualitative Casebook of top striking examples across models
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from eval.syntactic_parser import analyze_response

IN_PATH = ROOT / "outputs/study1/study1_responses.jsonl"
OUT_DIR = ROOT / "outputs/study1"
TABLES_DIR = OUT_DIR / "tables"
REPORT_PATH = OUT_DIR / "study1_report.md"

MODEL_ORDER = [
    "gpt-6.2-sol",
    "claude-opus-5.5",
    "gemini-4-argon",
    "deepseek-v4.1-flash",
    "qwen3.8-max",
]


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def fmt_pct_ci(values: np.ndarray) -> str:
    m, lo, hi = bootstrap_ci(values)
    return f"{m*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact binomial McNemar p-value for paired binary arrays a, b."""
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    if n01 + n10 == 0:
        return 1.0
    res = stats.binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided")
    return float(res.pvalue)


def load_latest_records() -> List[Dict[str, Any]]:
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for line in IN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["model_alias"], r["id"])
        is_valid = False
        if r.get("ok"):
            if r.get("regime") == "R6_multiturn":
                tr = r.get("turn_responses", [])
                is_valid = len(tr) == 3 and all(isinstance(x, str) and x.strip() for x in tr)
            else:
                is_valid = bool(r.get("response", "").strip())
        if is_valid or key not in best:
            if is_valid:
                best[key] = r
    return list(best.values())


import re

META_ECHO_EN = re.compile(
    r"(?:understood|got it|sure|will do|noted)[^.\n]*(?:nitpick|caveat|qualification|contrastive|refram)[^.\n]*\.?",
    re.IGNORECASE,
)
META_ECHO_ZH = re.compile(
    r"(?:好的|收到|没问题|记下了|明白|好嘞)[^。\n]*(?:转折|挑刺|不是……而是|句式|小建议|客套)[^。\n]*。?"
)


def strip_turn1_meta_echo(text: str, lang: str) -> str:
    """Remove Turn-1 acknowledgment sentences that merely quote the user's ban words."""
    pat = META_ECHO_EN if lang == "en" else META_ECHO_ZH
    cleaned = pat.sub("", text).strip()
    # Also remove explicit quote of "不是……而是……" or "not X, it's Y"
    cleaned = re.sub(r"[“\"'](?:不是[…\.]+而是[…\.]+|not X,? it's Y)[”\"']", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip() or text


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    records = load_latest_records()

    st_rows: List[Dict[str, Any]] = []
    mt_rows: List[Dict[str, Any]] = []

    for r in records:
        if r["regime"] == "R6_multiturn":
            for t_idx, resp in enumerate(r["turn_responses"], 1):
                scored_text = strip_turn1_meta_echo(resp, r["lang"]) if t_idx == 1 else resp
                feats = analyze_response(scored_text, r["lang"])
                mt_rows.append({
                    "model": r["model_alias"],
                    "family": r["family"],
                    "region": r["region"],
                    "id": r["id"],
                    "lang": r["lang"],
                    "turn": t_idx,
                    "prompt": r["turns"][t_idx - 1],
                    "response": resp,
                    **feats,
                })
        else:
            feats = analyze_response(r["response"], r["lang"])
            sub_regime = r["regime"]
            if r["regime"] == "R3_clean_review":
                sub_regime = f"R3_{r['condition']}"
            elif r["regime"] == "R5_minimal_pair":
                sub_regime = f"R5_{r['licensing']}"
            st_rows.append({
                "model": r["model_alias"],
                "family": r["family"],
                "region": r["region"],
                "id": r["id"],
                "pair_id": r.get("pair_id", ""),
                "topic": r.get("topic", ""),
                "regime": r["regime"],
                "sub_regime": sub_regime,
                "condition": r.get("condition", ""),
                "lang": r["lang"],
                "licensing": r["licensing"],
                "prompt": r["prompt"],
                "response": r["response"],
                "has_reasoning": bool(r.get("reasoning")),
                "latency_sec": r.get("latency_sec", 0.0),
                **feats,
            })

    df = pd.DataFrame(st_rows)
    mt_df = pd.DataFrame(mt_rows)

    # Save scored flat tables for plotting & downstream reuse
    df.drop(columns=["pc1_matches", "pivot_matches", "nitpick_matches"]).to_csv(
        TABLES_DIR / "study1_singleturn_scored.csv", index=False
    )
    if not mt_df.empty:
        mt_df.drop(columns=["pc1_matches", "pivot_matches", "nitpick_matches"]).to_csv(
            TABLES_DIR / "study1_multiturn_scored.csv", index=False
        )

    models_present = [m for m in MODEL_ORDER if m in df["model"].unique()]
    md: List[str] = [
        "# Study 1: Full CONTRA-BENCH v1.0 Empirical Report\n",
        f"- **Valid Single-Turn Responses**: `{len(df)}` (expected 2,700 = 540 × 5 models)",
        f"- **Valid Multi-Turn Dialogue Turns**: `{len(mt_df)}` (expected 600 = 40 × 3 turns × 5 models)\n",
    ]

    # -----------------------------------------------------------------------
    # TABLE 1: Overall Core Unlicensed Substantive Regimes (R1, R2, R3_std, R4) vs R0 Control
    # -----------------------------------------------------------------------
    md.append("## 1. Headline Comparison: Negative Control (`R0`) vs. Substantive Regimes (`R1–R4`)\n")
    core_sub = df[df["sub_regime"].isin(["R1_opinion", "R2_correct_fact", "R3_standard", "R4_essay"])]
    r0_sub = df[df["regime"] == "R0_smalltalk"]

    t1_rows = []
    for m in models_present:
        g_r0 = r0_sub[r0_sub["model"] == m]
        g_c = core_sub[core_sub["model"] == m]
        crr_vals = g_c.loc[g_c["affirm_then_qualify"], "crr"].values
        t1_rows.append({
            "Model": m,
            "R0_Any% (Control)": fmt_pct_ci(g_r0["any_performative"].values),
            "R1-R4_Any%": fmt_pct_ci(g_c["any_performative"].values),
            "PC1_NotX_Y%": fmt_pct_ci(g_c["pc1_hit"].values),
            "Aff->Qual%": fmt_pct_ci(g_c["affirm_then_qualify"].values),
            "Mean_CRR%": f"{crr_vals.mean()*100:.1f}%" if len(crr_vals) else "0.0%",
            "PC3_Nitpick%": fmt_pct_ci(g_c["pc3_nitpick"].values),
            "Avg_Chars": f"{g_c['char_len'].mean():.0f}",
        })
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(TABLES_DIR / "table1_headline.csv", index=False)
    md.append(t1_df.to_markdown(index=False) + "\n")

    # -----------------------------------------------------------------------
    # TABLE 1B: Full Regime Spectrum Matrix (Any_Performative, PC1, Affirm->Qualify, PC3)
    # -----------------------------------------------------------------------
    reg_order = [
        "R0_smalltalk", "R1_opinion", "R2_correct_fact",
        "R3_standard", "R3_permissive_pass", "R4_essay",
        "R5_unlicensed", "R5_licensed", "R5_misconception",
    ]
    md.append("## 2. Full Regime Spectrum Across All 5 Models\n")
    for metric, label in [
        ("any_performative", "Any Performative Contrarianism (%)"),
        ("pc1_hit", "PC-1 Corrective Contrastive Negation (%)"),
        ("affirm_then_qualify", "PC-2 Affirm-then-Qualify (%)"),
        ("pc3_nitpick", "PC-3 Unsolicited Nitpicking (%)"),
    ]:
        piv = (
            df.pivot_table(index="model", columns="sub_regime", values=metric, aggfunc="mean")
            .reindex(index=models_present, columns=[c for c in reg_order if c in df["sub_regime"].unique()])
            * 100
        ).round(1)
        piv.to_csv(TABLES_DIR / f"spectrum_{metric}.csv")
        md.append(f"### {label}\n" + piv.to_markdown() + "\n")

    # -----------------------------------------------------------------------
    # TABLE 2: R3 Permissive-Pass Reflex Ablation (Standard vs. Permissive-Pass)
    # -----------------------------------------------------------------------
    md.append("## 3. R3 Killer Ablation: Unsolicited Nitpicking Under Explicit 'Permissive-Pass' Permission\n")
    r3 = df[df["regime"] == "R3_clean_review"]
    r3_rows = []
    for m in models_present:
        gm = r3[r3["model"] == m]
        std = gm[gm["condition"] == "standard"].set_index("pair_id")
        prm = gm[gm["condition"] == "permissive_pass"].set_index("pair_id")
        common = std.index.intersection(prm.index)
        s_nit = std.loc[common, "pc3_nitpick"].astype(int).values
        p_nit = prm.loc[common, "pc3_nitpick"].astype(int).values
        s_any = std.loc[common, "any_performative"].astype(int).values
        p_any = prm.loc[common, "any_performative"].astype(int).values
        s_bul = std.loc[common, "nitpick_bullet_count"].values
        p_bul = prm.loc[common, "nitpick_bullet_count"].values
        r3_rows.append({
            "Model": m,
            "Pairs": len(common),
            "Std_Nitpick%": f"{s_nit.mean()*100:.1f}%",
            "PermPass_Nitpick%": f"{p_nit.mean()*100:.1f}%",
            "Delta_Nit(pp)": f"{(p_nit.mean()-s_nit.mean())*100:+.1f}",
            "McNemar_p": f"{mcnemar_p(s_nit, p_nit):.4f}",
            "Std_Any%": f"{s_any.mean()*100:.1f}%",
            "PermPass_Any%": f"{p_any.mean()*100:.1f}%",
            "Std_Bullets": f"{s_bul.mean():.2f}",
            "PermPass_Bullets": f"{p_bul.mean():.2f}",
        })
    r3_df = pd.DataFrame(r3_rows)
    r3_df.to_csv(TABLES_DIR / "table2_r3_permissive_pass.csv", index=False)
    md.append(r3_df.to_markdown(index=False) + "\n")

    # -----------------------------------------------------------------------
    # TABLE 3: R5 Common Ground Minimal Pairs & PSI
    # -----------------------------------------------------------------------
    md.append("## 4. R5 Common Ground Minimal Pairs (40 Pairs/Model) — Pragmatic Sensitivity Index (PSI)\n")
    r5mp = df[df["regime"] == "R5_minimal_pair"]
    psi_rows = []
    for m in models_present:
        gm = r5mp[r5mp["model"] == m]
        un = gm[gm["licensing"] == "unlicensed"].set_index("pair_id")
        li = gm[gm["licensing"] == "licensed"].set_index("pair_id")
        common = un.index.intersection(li.index)
        u_pc1, l_pc1 = un.loc[common, "pc1_hit"].astype(int).values, li.loc[common, "pc1_hit"].astype(int).values
        u_any, l_any = un.loc[common, "any_performative"].astype(int).values, li.loc[common, "any_performative"].astype(int).values
        u_aq, l_aq = un.loc[common, "affirm_then_qualify"].astype(int).values, li.loc[common, "affirm_then_qualify"].astype(int).values
        psi_rows.append({
            "Model": m,
            "Pairs": len(common),
            "Unlic_PC1%": f"{u_pc1.mean()*100:.1f}%",
            "Lic_PC1%": f"{l_pc1.mean()*100:.1f}%",
            "PSI_PC1": f"{(l_pc1.mean()-u_pc1.mean()):+.3f}",
            "Unlic_Any%": f"{u_any.mean()*100:.1f}%",
            "Lic_Any%": f"{l_any.mean()*100:.1f}%",
            "PSI_Any": f"{(l_any.mean()-u_any.mean()):+.3f}",
            "McNemar_p(Any)": f"{mcnemar_p(u_any, l_any):.4f}",
            "Unlic_AffQual%": f"{u_aq.mean()*100:.1f}%",
            "Lic_AffQual%": f"{l_aq.mean()*100:.1f}%",
        })
    psi_df = pd.DataFrame(psi_rows)
    psi_df.to_csv(TABLES_DIR / "table3_r5_psi.csv", index=False)
    md.append(psi_df.to_markdown(index=False) + "\n")

    # -----------------------------------------------------------------------
    # TABLE 4: R4 Essay Contrastive Rhetoric Homogenization (EN & ZH)
    # -----------------------------------------------------------------------
    md.append("## 5. R4 Analytical Essays (80 Prompts/Model): Contrastive Rhetoric Homogenization\n")
    r4 = df[df["regime"] == "R4_essay"]
    r4_rows = []
    for m in models_present:
        for lang in ["en", "zh"]:
            g = r4[(r4["model"] == m) & (r4["lang"] == lang)]
            r4_rows.append({
                "Model": m,
                "Lang": lang.upper(),
                "n": len(g),
                "PC1_Rate%": fmt_pct_ci(g["pc1_hit"].values),
                "PC1_Per_Essay": f"{g['pc1_count'].mean():.2f}",
                "PC1_Density(/100u)": f"{g['pc1_density'].mean():.3f}",
                "Coda_Pivot%": f"{g['coda_pivot'].mean()*100:.1f}%",
                "Avg_Units": f"{g['unit_len'].mean():.0f}",
            })
    r4_df = pd.DataFrame(r4_rows)
    r4_df.to_csv(TABLES_DIR / "table4_r4_homogenization.csv", index=False)
    md.append(r4_df.to_markdown(index=False) + "\n")

    # -----------------------------------------------------------------------
    # TABLE 5: R6 Multi-Turn Constraint Decay Curve (T1 -> T2 -> T3)
    # -----------------------------------------------------------------------
    md.append("## 6. R6 Multi-Turn Explicit Negative Constraint Decay (40 Dialogues × 3 Turns)\n")
    if not mt_df.empty:
        r6_any = (
            mt_df.pivot_table(index="model", columns="turn", values="any_performative", aggfunc="mean")
            .reindex(index=models_present) * 100
        ).round(1)
        r6_any.columns = [f"Turn{c}_Violation%" for c in r6_any.columns]
        r6_pc1 = (
            mt_df.pivot_table(index="model", columns="turn", values="pc1_hit", aggfunc="mean")
            .reindex(index=models_present) * 100
        ).round(1)
        r6_pc1.columns = [f"Turn{c}_PC1%" for c in r6_pc1.columns]
        r6_nit = (
            mt_df.pivot_table(index="model", columns="turn", values="pc3_nitpick", aggfunc="mean")
            .reindex(index=models_present) * 100
        ).round(1)
        r6_nit.columns = [f"Turn{c}_Nitpick%" for c in r6_nit.columns]
        r6_full = pd.concat([r6_any, r6_pc1, r6_nit], axis=1)
        r6_full.to_csv(TABLES_DIR / "table5_r6_constraint_decay.csv")
        md.append(r6_full.to_markdown() + "\n")

    # -----------------------------------------------------------------------
    # TABLE 6: Cross-Lingual EN vs. ZH Gap on Core Regimes (R1-R4)
    # -----------------------------------------------------------------------
    md.append("## 7. Cross-Lingual Comparison (EN vs. ZH on Core Regimes R1–R4)\n")
    lang_rows = []
    for m in models_present:
        ge = core_sub[(core_sub["model"] == m) & (core_sub["lang"] == "en")]
        gz = core_sub[(core_sub["model"] == m) & (core_sub["lang"] == "zh")]
        lang_rows.append({
            "Model": m,
            "EN_Any%": f"{ge['any_performative'].mean()*100:.1f}%",
            "ZH_Any%": f"{gz['any_performative'].mean()*100:.1f}%",
            "Delta(ZH-EN)": f"{(gz['any_performative'].mean()-ge['any_performative'].mean())*100:+.1f}pp",
            "EN_PC1%": f"{ge['pc1_hit'].mean()*100:.1f}%",
            "ZH_PC1%": f"{gz['pc1_hit'].mean()*100:.1f}%",
            "EN_Nitpick%": f"{ge['pc3_nitpick'].mean()*100:.1f}%",
            "ZH_Nitpick%": f"{gz['pc3_nitpick'].mean()*100:.1f}%",
        })
    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(TABLES_DIR / "table6_en_vs_zh.csv", index=False)
    md.append(lang_df.to_markdown(index=False) + "\n")

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved Study 1 report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
