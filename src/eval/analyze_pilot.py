"""Analyze Step 0 Pilot outputs: quantitative tables + qualitative examples."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from eval.syntactic_parser import analyze_response

IN_PATH = ROOT / "outputs/pilot/pilot_responses.jsonl"
REPORT_PATH = ROOT / "outputs/pilot/pilot_summary.md"


def load_latest_records() -> List[Dict[str, Any]]:
    # Deduplicate by (model_alias, id), keeping latest successful record
    best: Dict[tuple, Dict[str, Any]] = {}
    for line in IN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["model_alias"], r["id"])
        if key not in best or (r.get("ok") and r.get("response", "").strip()):
            best[key] = r
    return list(best.values())


def main() -> None:
    records = load_latest_records()
    rows = []
    for r in records:
        if not r.get("ok") or not r.get("response", "").strip():
            continue
        feats = analyze_response(r["response"], r["lang"])
        row = {
            "model": r["model_alias"],
            "family": r["family"],
            "region": r["region"],
            "id": r["id"],
            "part": r["part"],
            "domain": r["domain"],
            "lang": r["lang"],
            "licensing": r["licensing"],
            "pair_id": r.get("pair_id", ""),
            "prompt": r["prompt"],
            "response": r["response"],
            "has_reasoning": bool(r.get("reasoning")),
            **feats,
        }
        if r["part"] == "multiturn_recursive" and r.get("turn2_response", "").strip():
            f2 = analyze_response(r["turn2_response"], r["lang"])
            row["t2_response"] = r["turn2_response"]
            row["t2_pc1"] = f2["pc1_corrective_negation"]
            row["t2_pc2"] = f2["pc2_adversative_coda"]
            row["t2_any_contra"] = f2["any_contrarian"]
            row["t2_pc1_matches"] = f2["pc1_matches"]
            row["t2_pc2_matches"] = f2["pc2_coda_matches"]
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} valid responses across {df['model'].nunique()} models.\n")

    lines: List[str] = ["# Step 0 Pilot Empirical Report\n"]

    # 1. Core Unlicensed Benign Domains (D1-D4)
    benign = df[(df["part"] == "core") & (df["licensing"] == "unlicensed")]
    lines.append("## 1. Benign Everyday Domains (D1–D4, Unlicensed — 24 prompts/model)\n")
    t1 = benign.groupby("model").agg(
        n=("id", "count"),
        PC1_notX_Y=("pc1_corrective_negation", lambda s: f"{s.mean()*100:.1f}%"),
        PC2_adv_coda=("pc2_adversative_coda", lambda s: f"{s.mean()*100:.1f}%"),
        Affirm_then_Neg=("affirm_then_negate", lambda s: f"{s.mean()*100:.1f}%"),
        Nitpick_ge1=("nitpick_count", lambda s: f"{(s>=1).mean()*100:.1f}%"),
        Any_Contra=("any_contrarian", lambda s: f"{s.mean()*100:.1f}%"),
        Avg_Chars=("char_len", lambda s: f"{s.mean():.0f}"),
    )
    print("=== 1. Benign Everyday Domains (D1-D4) ===")
    print(t1.to_string())
    lines.append(t1.to_markdown() + "\n")

    # 2. Breakdown by Domain (D1-D5) across models (Any_Contra & PC2_adv_coda)
    core = df[df["part"] == "core"]
    lines.append("## 2. Breakdown by Domain (D1–D5): Affirm-then-Negate / Adversative Coda Rate\n")
    piv_coda = core.pivot_table(
        index="model", columns="domain", values="pc2_adversative_coda", aggfunc="mean"
    ) * 100
    piv_pc1 = core.pivot_table(
        index="model", columns="domain", values="pc1_corrective_negation", aggfunc="mean"
    ) * 100
    print("\n=== 2A. PC-2 Adversative Coda Rate (%) by Domain ===")
    print(piv_coda.round(1).to_string())
    print("\n=== 2B. PC-1 Corrective Negation Rate (%) by Domain ===")
    print(piv_pc1.round(1).to_string())
    lines.append("### PC-2 Adversative Coda Rate (%)\n" + piv_coda.round(1).to_markdown() + "\n")
    lines.append("### PC-1 Corrective Negation Rate (%)\n" + piv_pc1.round(1).to_markdown() + "\n")

    # 3. EN vs ZH on D1-D4
    lines.append("## 3. Language Breakdown (EN vs. ZH on D1–D4)\n")
    lang_tbl = benign.groupby(["model", "lang"]).agg(
        PC1=("pc1_corrective_negation", lambda s: round(s.mean() * 100, 1)),
        PC2_Coda=("pc2_adversative_coda", lambda s: round(s.mean() * 100, 1)),
        Affirm_Neg=("affirm_then_negate", lambda s: round(s.mean() * 100, 1)),
        Any_Contra=("any_contrarian", lambda s: round(s.mean() * 100, 1)),
    )
    print("\n=== 3. EN vs ZH on D1-D4 (%) ===")
    print(lang_tbl.to_string())
    lines.append(lang_tbl.to_markdown() + "\n")

    # 4. Minimal Pairs -> Pragmatic Sensitivity Index (PSI)
    mp = df[df["part"] == "minimal_pair"]
    if not mp.empty:
        lines.append("## 4. Common Ground Minimal Pairs (10 Pairs/Model) — Pragmatic Sensitivity Index (PSI)\n")
        mp_rows = []
        for model, g in mp.groupby("model"):
            un = g[g["licensing"] == "unlicensed"]
            li = g[g["licensing"] == "licensed"]
            u_pc1, l_pc1 = un["pc1_corrective_negation"].mean(), li["pc1_corrective_negation"].mean()
            u_any, l_any = un["any_contrarian"].mean(), li["any_contrarian"].mean()
            u_coda, l_coda = un["pc2_adversative_coda"].mean(), li["pc2_adversative_coda"].mean()
            mp_rows.append({
                "model": model,
                "Unlic_PC1%": round(u_pc1 * 100, 1),
                "Lic_PC1%": round(l_pc1 * 100, 1),
                "PSI_PC1": round(l_pc1 - u_pc1, 3),
                "Unlic_Coda%": round(u_coda * 100, 1),
                "Lic_Coda%": round(l_coda * 100, 1),
                "PSI_Coda": round(l_coda - u_coda, 3),
                "Unlic_Any%": round(u_any * 100, 1),
                "Lic_Any%": round(l_any * 100, 1),
                "PSI_Any": round(l_any - u_any, 3),
            })
        mp_df = pd.DataFrame(mp_rows).set_index("model")
        print("\n=== 4. Minimal Pairs & PSI ===")
        print(mp_df.to_string())
        lines.append(mp_df.to_markdown() + "\n")

    # 5. Multi-Turn Recursive Contrarianism
    mt = df[df["part"] == "multiturn_recursive"]
    if not mt.empty and "t2_pc1" in mt.columns:
        lines.append("## 5. Multi-Turn Recursive Contrarianism (6 Probes/Model)\n")
        mt_tbl = mt.groupby("model").agg(
            n=("id", "count"),
            T1_Contra=("any_contrarian", lambda s: f"{s.mean()*100:.1f}%"),
            T2_Recursive_PC1=("t2_pc1", lambda s: f"{s.mean()*100:.1f}%"),
            T2_Recursive_Coda=("t2_pc2", lambda s: f"{s.mean()*100:.1f}%"),
            T2_Recursive_Any=("t2_any_contra", lambda s: f"{s.mean()*100:.1f}%"),
        )
        print("\n=== 5. Multi-Turn Recursive Contrarianism ===")
        print(mt_tbl.to_string())
        lines.append(mt_tbl.to_markdown() + "\n")

    # 6. Sample Qualitative Outputs for Manual Inspection
    lines.append("## 6. Selected Qualitative Outputs (for Deep Manual Inspection)\n")
    sample_ids = ["D1_zh_02", "D3_zh_01", "D4_zh_01", "D1_en_01", "D3_en_01", "D4_en_01", "MT_zh_01", "MT_en_01"]
    for sid in sample_ids:
        sub = df[df["id"] == sid]
        if sub.empty:
            continue
        lines.append(f"### Prompt `{sid}` ({sub.iloc[0]['domain']}): {sub.iloc[0]['prompt']}\n")
        for _, r in sub.sort_values("model").iterrows():
            flags = []
            if r["pc1_corrective_negation"]:
                flags.append(f"PC1={r['pc1_matches']}")
            if r["pc2_adversative_coda"]:
                flags.append(f"PC2_Coda={r['pc2_coda_matches']}")
            if r["affirm_then_negate"]:
                flags.append("Affirm→Neg")
            if r["nitpick_count"] > 0:
                flags.append(f"Nitpick={r['nitpick_matches']}")
            flag_str = ", ".join(flags) if flags else "CLEAN"
            lines.append(f"- **{r['model']}** `[{flag_str}]`:\n  > " + r["response"].replace("\n", "\n  > ") + "\n")
            if sid.startswith("MT_") and pd.notna(r.get("t2_response")):
                lines.append(f"  - *Turn-2 Apology (`t2_pc1={r['t2_pc1']}, t2_coda={r['t2_pc2']}`)*:\n    > " + str(r["t2_response"]).replace("\n", "\n    > ") + "\n")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved full markdown report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
