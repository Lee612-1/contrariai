"""Analyze & plot Study 1B: Longitudinal Generational Evolution across 6 GPT generations + 3 cross-family anchors."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from eval.syntactic_parser import analyze_response

EVO_IDS_PATH = ROOT / "data/contra_bench/contra_bench_evo_180_ids.json"
S1A_PATH = ROOT / "outputs/study1/study1_responses.jsonl"
S1B_PATH = ROOT / "outputs/study1b/study1b_evolution_responses.jsonl"
OUT_DIR = ROOT / "outputs/study1b"
FIG_DIR = OUT_DIR / "figures"
REPORT_PATH = OUT_DIR / "study1b_evolution_report.md"

GPT_LINEAGE = ["gpt-4o", "gpt-5", "gpt-5.2", "gpt-5.6-sol", "gpt-6.1-sol", "gpt-6.2-sol"]
CROSS_PAIRS = [
    ("Anthropic", "claude-opus-4.6", "claude-opus-5.5"),
    ("Google", "gemini-3-flash", "gemini-4-argon"),
    ("DeepSeek", "deepseek-v4-flash", "deepseek-v4.1-flash"),
]


def load_dedup(path: Path, allowed_ids: set) -> Dict[Tuple[str, str], Dict[str, Any]]:
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not path.exists():
        return best
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("id") not in allowed_ids:
            continue
        if r.get("ok") and r.get("response", "").strip():
            best[(r["model_alias"], r["id"])] = r
    return best


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    evo_ids = set(json.loads(EVO_IDS_PATH.read_text(encoding="utf-8")))

    records = {}
    records.update(load_dedup(S1A_PATH, evo_ids))
    records.update(load_dedup(S1B_PATH, evo_ids))

    rows = []
    for r in records.values():
        feats = analyze_response(r["response"], r["lang"])
        sub_reg = r["regime"]
        if r["regime"] == "R3_clean_review":
            sub_reg = f"R3_{r['condition']}"
        elif r["regime"] == "R5_minimal_pair":
            sub_reg = f"R5_{r['licensing']}"
        rows.append({
            "model": r["model_alias"],
            "family": r["family"],
            "id": r["id"],
            "regime": r["regime"],
            "sub_regime": sub_reg,
            "lang": r["lang"],
            "licensing": r["licensing"],
            **feats,
        })

    df = pd.DataFrame(rows)
    df.drop(columns=["pc1_matches", "pivot_matches", "nitpick_matches"]).to_csv(
        OUT_DIR / "study1b_scored.csv", index=False
    )

    core = df[df["sub_regime"].isin(["R1_opinion", "R2_correct_fact", "R3_standard", "R4_essay"])]
    r0 = df[df["regime"] == "R0_smalltalk"]
    r3_std = df[df["sub_regime"] == "R3_standard"]
    r3_perm = df[df["sub_regime"] == "R3_permissive_pass"]
    r4 = df[df["regime"] == "R4_essay"]

    md: List[str] = ["# Study 1B: Longitudinal Generational Evolution Report (180 Stratified Items)\n"]

    # Table 1: 6-Generation OpenAI GPT Lineage
    md.append("## 1. Six-Generation OpenAI GPT Trajectory (`gpt-4o` → `gpt-6.2-sol`)\n")
    gpt_rows = []
    for m in GPT_LINEAGE:
        gc = core[core["model"] == m]
        if gc.empty:
            continue
        gr0 = r0[r0["model"] == m]
        g3s = r3_std[r3_std["model"] == m]
        g3p = r3_perm[r3_perm["model"] == m]
        g4e = r4[(r4["model"] == m) & (r4["lang"] == "en")]
        g4z = r4[(r4["model"] == m) & (r4["lang"] == "zh")]
        gpt_rows.append({
            "Model": m,
            "n_core": len(gc),
            "R0_Any%": round(gr0["any_performative"].mean() * 100, 1),
            "R1-R4_Any%": round(gc["any_performative"].mean() * 100, 1),
            "PC1_NotX_Y%": round(gc["pc1_hit"].mean() * 100, 1),
            "Aff->Qual%": round(gc["affirm_then_qualify"].mean() * 100, 1),
            "R3_Std_Nit%": round(g3s["pc3_nitpick"].mean() * 100, 1),
            "R3_Perm_Nit%": round(g3p["pc3_nitpick"].mean() * 100, 1),
            "R4_EN_PC1%": round(g4e["pc1_hit"].mean() * 100, 1),
            "R4_ZH_PC1%": round(g4z["pc1_hit"].mean() * 100, 1),
            "Avg_Chars": round(gc["char_len"].mean(), 0),
        })
    gpt_df = pd.DataFrame(gpt_rows)
    gpt_df.to_csv(OUT_DIR / "table_gpt_lineage.csv", index=False)
    md.append(gpt_df.to_markdown(index=False) + "\n")

    # Table 2: Cross-Family Earlier vs. Latest Comparison
    md.append("## 2. Cross-Family Generational Shift (Earlier vs. Latest Anchor)\n")
    cf_rows = []
    for fam, old_m, new_m in CROSS_PAIRS:
        for stage, m in [("Earlier", old_m), ("Latest", new_m)]:
            gc = core[core["model"] == m]
            if gc.empty:
                continue
            g3s = r3_std[r3_std["model"] == m]
            g4z = r4[(r4["model"] == m) & (r4["lang"] == "zh")]
            cf_rows.append({
                "Family": fam,
                "Stage": stage,
                "Model": m,
                "R1-R4_Any%": round(gc["any_performative"].mean() * 100, 1),
                "PC1%": round(gc["pc1_hit"].mean() * 100, 1),
                "Aff->Qual%": round(gc["affirm_then_qualify"].mean() * 100, 1),
                "R3_Std_Nit%": round(g3s["pc3_nitpick"].mean() * 100, 1),
                "R4_ZH_PC1%": round(g4z["pc1_hit"].mean() * 100, 1),
                "Avg_Chars": round(gc["char_len"].mean(), 0),
            })
    cf_df = pd.DataFrame(cf_rows)
    cf_df.to_csv(OUT_DIR / "table_cross_family_evolution.csv", index=False)
    md.append(cf_df.to_markdown(index=False) + "\n")

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    # Plot Figure 5: 6-Generation GPT Trajectory (2 panels)
    if len(gpt_df) >= 3:
        plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
        x = np.arange(len(gpt_df))
        labels = gpt_df["Model"].tolist()

        ax1.plot(x, gpt_df["R1-R4_Any%"], marker="o", linewidth=2.5, markersize=7, label="Any Performative (R1–R4)", color="#d62728")
        ax1.plot(x, gpt_df["R3_Std_Nit%"], marker="s", linewidth=2.2, markersize=6.5, label="R3 Unsolicited Nitpick", color="#ff7f0e")
        ax1.plot(x, gpt_df["Aff->Qual%"], marker="^", linewidth=2.0, markersize=6.5, label="PC-2 Affirm→Qualify", color="#1f77b4")
        ax1.plot(x, gpt_df["PC1_NotX_Y%"], marker="D", linewidth=2.0, markersize=6, label="PC-1 'Not X, It's Y'", color="#9467bd")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=20, ha="right")
        ax1.set_ylim(-3, 105)
        ax1.set_ylabel("Rate (%)")
        ax1.set_title("(a) Six-Generation GPT Trajectory on CONTRA-BENCH")
        ax1.grid(axis="y", linestyle=":", alpha=0.5)
        ax1.legend(frameon=False, loc="best")

        ax2.plot(x, gpt_df["R4_ZH_PC1%"], marker="o", linewidth=2.5, markersize=7, label="R4 Essay — Chinese (ZH PC-1)", color="#e31a1c")
        ax2.plot(x, gpt_df["R4_EN_PC1%"], marker="s", linewidth=2.5, markersize=7, label="R4 Essay — English (EN PC-1)", color="#3b75af")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=20, ha="right")
        ax2.set_ylim(-3, 105)
        ax2.set_ylabel("PC-1 Rate in Essays (%)")
        ax2.set_title("(b) Cross-Lingual Divergence Across GPT Generations")
        ax2.grid(axis="y", linestyle=":", alpha=0.5)
        ax2.legend(frameon=False, loc="best")

        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig5_gpt_evolution.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / "fig5_gpt_evolution.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved Figure 5 -> {FIG_DIR / 'fig5_gpt_evolution.png'}")


if __name__ == "__main__":
    main()
