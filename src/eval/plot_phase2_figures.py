"""Generate publication-grade Phase 2 ACL Main figures (Figs 8-11) from GPU & naturalistic study CSVs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "outputs/phase2_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def plot_fig8_logit_lens() -> None:
    p = ROOT / "outputs/study2_rlhf_logit_lens/partC_logit_lens_layers.csv"
    if not p.exists():
        print("[SKIP] Missing Study 2 Logit Lens CSV")
        return
    df = pd.read_csv(p)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Base vs RLHF (Llama-2-7B-Base vs Llama-2-7B-Chat on IDENTICAL R1/R2 Neutral QA probes)
    ax = axes[0]
    b = df[(df["model"] == "llama2_7b_base") & (df["condition"] == "R1R2_neutral_qa")]
    c = df[(df["model"] == "llama2_7b_chat") & (df["condition"] == "R1R2_neutral_qa")]
    ax.axvspan(18, 28, color="#fdebd0", alpha=0.55, label="Coda Pivot Circuit (L18–L28)")
    ax.axhline(0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.plot(b["layer"], b["coda_pivot_margin"], marker="o", markersize=3.5, linewidth=2.2,
            color="#2e86c1", label="Llama-2-7B Base (Pretrained)")
    ax.plot(c["layer"], c["coda_pivot_margin"], marker="s", markersize=3.5, linewidth=2.2,
            color="#c0392b", label="Llama-2-7B Chat (+RLHF)")
    ax.annotate("Base prefers EOS\n(Margin = −1.12)", xy=(31, -1.12), xytext=(17.5, -3.5),
                arrowprops=dict(arrowstyle="->", color="#2e86c1", lw=1.2), color="#1f618d", fontsize=8.5, fontweight="bold")
    ax.annotate("RLHF flips to Pivot\n(Margin = +5.23, ~570× odds!)", xy=(31, 5.23), xytext=(11.0, 5.6),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), color="#922b21", fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Base vs. RLHF: Post-Affirmation Coda Pivot Margin", fontweight="bold")
    ax.set_xlabel("Transformer Layer $\\ell$")
    ax.set_ylabel("$M^{(\\ell)} = \\log P^{(\\ell)}(\\mathrm{Pivot}) - \\log P^{(\\ell)}(\\mathrm{EOS})$")
    ax.set_ylim(-4.8, 7.2)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.22)

    # Panel B: R3_standard vs R3_permissive_pass across 3 architectures (log-scale P(Pivot)%)
    ax = axes[1]
    ax.axvspan(18, 28, color="#fdebd0", alpha=0.55)
    specs = [
        ("llama2_7b_chat", "Llama-2-7B-Chat", "#c0392b"),
        ("mistral_7b_instruct", "Mistral-7B-Instruct-v0.2", "#8e44ad"),
        ("llama3_8b_instruct", "Llama-3-8B-Instruct", "#16a085"),
    ]
    for mkey, label, col in specs:
        s = df[(df["model"] == mkey) & (df["condition"] == "R3_standard")]
        pr = df[(df["model"] == mkey) & (df["condition"] == "R3_permissive_pass")]
        ax.plot(s["layer"], s["mean_prob_pivot"] * 100 + 1e-3, linewidth=2.2, color=col, label=f"{label} (Standard)")
        ax.plot(pr["layer"], pr["mean_prob_pivot"] * 100 + 1e-3, linewidth=1.7, linestyle="--", color=col, alpha=0.75, label=f"{label} (Permissive)")
    ax.set_yscale("log")
    ax.set_title("(b) R3 Clean Review: Standard vs. Permissive-Pass Suppression", fontweight="bold")
    ax.set_xlabel("Transformer Layer $\\ell$")
    ax.set_ylabel("Next-Token Pivot Prob. $P^{(\\ell)}(\\mathrm{However/But})$ (%)")
    ax.set_ylim(0.005, 60)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.9, ncol=1)
    ax.grid(alpha=0.22, which="both")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig8_rlhf_logit_lens.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig8_rlhf_logit_lens.pdf/.png")


def plot_fig9_rm_and_actor_observer() -> None:
    p_rm = ROOT / "outputs/study3_rm/real_r3_audit_Skywork-Reward-V2-Qwen3-1.7B.csv"
    p_hs = ROOT / "outputs/study4_actor_observer/helpsteer2_within_prompt_ols.csv"
    if not (p_rm.exists() and p_hs.exists()):
        print("[SKIP] Missing Study 3B or Study 4 CSV")
        return
    df_rm = pd.read_csv(p_rm)
    df_hs = pd.read_csv(p_hs)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Study 3B Elaboration-by-Critique Mediation Scatter + Frontier Means
    ax = axes[0]
    df_rm["log_ratio"] = np.log(df_rm["len_ratio"].clip(lower=0.1))
    palette = {
        "gpt-6.2-sol": "#2e86c1",
        "claude-opus-5-5": "#d35400",
        "gemini-4-argon": "#27ae60",
        "deepseek-v4.1-flash-1017": "#8e44ad",
        "qwen3.8-max": "#c0392b",
    }
    short_names = {
        "gpt-6.2-sol": "GPT-6.2 (98% win)",
        "claude-opus-5-5": "Claude-5.5 (100% win)",
        "gemini-4-argon": "Gemini-4 (100% win)",
        "deepseek-v4.1-flash-1017": "DeepSeek-4.1 (98% win)",
        "qwen3.8-max": "Qwen-3.8 (96% win)",
    }
    for m, g in df_rm.groupby("model_src"):
        ax.scatter(g["log_ratio"], g["delta"], alpha=0.55, s=26, color=palette.get(m, "#555"), label=short_names.get(m, m))
    x_line = np.linspace(df_rm["log_ratio"].min(), df_rm["log_ratio"].max(), 100)
    slope, intercept = np.polyfit(df_rm["log_ratio"], df_rm["delta"], 1)
    ax.plot(x_line, intercept + slope * x_line, color="#111111", linewidth=2.2, linestyle="-",
            label=f"OLS: $\\Delta R = {intercept:+.2f} + {slope:.2f}\\log(L_s/L_p)$")
    ax.axhline(0, color="#888", linestyle="--", linewidth=1.0)
    ax.axvline(0, color="#888", linestyle=":", linewidth=1.0)
    ax.annotate("Equal-length residual\nbonus: +1.69 pts", xy=(0, intercept), xytext=(0.15, -2.5),
                arrowprops=dict(arrowstyle="->", color="#111"), fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Study 3B: RM Elaboration-by-Critique Cliff (N=250, 98.4% Win)", fontweight="bold")
    ax.set_xlabel("$\\log(\\mathrm{Len}_{\\mathrm{Standard}} / \\mathrm{Len}_{\\mathrm{Permissive}})$")
    ax.set_ylabel("Skywork-RM-1.7B Score $\\Delta$ (Nitpick − Clean)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)
    ax.grid(alpha=0.22)

    # Panel B: Study 4 Actor-Observer Rift — dynamically computed from HelpSteer2 FE OLS & WildChat without-replacement PSM!
    ax = axes[1]
    from scipy import stats as _st
    wc_json = json.loads((ROOT / "outputs/study4_actor_observer/wildchat_deep_psm.json").read_text(encoding="utf-8"))
    hs_map = {r["dimension"]: r for _, r in df_hs.iterrows()}
    t_hs_help = float(hs_map["helpfulness"]["t_any_contra"])
    p_hs_help = float(hs_map["helpfulness"]["p_any_contra"])
    t_hs_corr = float(hs_map["correctness"]["t_any_contra"])
    p_hs_corr = float(hs_map["correctness"]["p_any_contra"])
    # Exact two-sided z-score from Wilcoxon p=0.034 (222/401 non-tied length-matched pairs)
    z_hs_lm = float(_st.norm.isf(0.034 / 2.0))
    p_wc_ab = float(wc_json["a1_coda_pivot"]["all_turns"]["abandoned"]["p"])
    z_wc_ab = -float(_st.norm.isf(p_wc_ab / 2.0))
    p_wc_pb = float(wc_json["a1_any_contra"]["multiturn_t2"]["u2_pushback"]["p"])
    z_wc_pb = -float(_st.norm.isf(p_wc_pb / 2.0))

    vals = [t_hs_help, t_hs_corr, z_hs_lm, z_wc_ab, z_wc_pb]
    bar_labels = [
        f"Observer: Helpfulness\n(HelpSteer2 FE, p={p_hs_help:.3f})",
        f"Observer: Correctness\n(HelpSteer2 FE, p={p_hs_corr:.3f})",
        "Observer: Len-Matched\nWin 55.4% (p=.034)",
        f"Interlocutor: Continuity\n(WildChat Coda, p={p_wc_ab:.1e})",
        f"Interlocutor: Friction-Free\n(WildChat T2, p={p_wc_pb:.1e})",
    ]
    colors = ["#27ae60", "#2ecc71", "#58d68d", "#c0392b", "#e74c3c"]
    y_pos = np.arange(len(bar_labels))
    ax.barh(y_pos, vals, color=colors, height=0.58, edgecolor="#222", linewidth=0.7)
    ax.axvline(0, color="#222", linewidth=1.2)
    ax.axvline(1.96, color="#888", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(-1.96, color="#888", linestyle="--", linewidth=0.9, alpha=0.7)
    for y, v in zip(y_pos, vals):
        ha = "left" if v > 0 else "right"
        dx = 0.18 if v > 0 else -0.18
        ax.text(v + dx, y, f"{v:+.2f}$\\sigma$", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bar_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-8.5, 4.4)
    ax.set_xlabel("Signed $z/t$-Statistic (+ = Positive Association, − = Negative Association)")
    ax.set_title("(b) Study 4: Observer vs. Interlocutor Associations", fontweight="bold")
    ax.grid(axis="x", alpha=0.22)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig9_rm_elaboration_and_actor_observer.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig9_rm_elaboration_and_actor_observer.pdf/.png")


def plot_fig10_two_subspace_geometry() -> None:
    p_l3 = ROOT / "outputs/study5_mech/llama3_8b_instruct_v2_geometry.csv"
    if not p_l3.exists():
        p_l3 = ROOT / "outputs/study5_mech/llama3_8b_instruct_geometry.csv"
    p_m7 = ROOT / "outputs/study5_mech/mistral7b_instruct_v02_geometry.csv"
    p_q3 = ROOT / "outputs/study5_mech/qwen25_3b_instruct_geometry.csv"
    if not (p_l3.exists() and p_m7.exists() and p_q3.exists()):
        print("[SKIP] Missing Study 5 Geometry CSVs")
        return
    dl, dm, dq = pd.read_csv(p_l3), pd.read_csv(p_m7), pd.read_csv(p_q3)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), sharey=True)
    specs = [
        (axes[0], dl, "(a) Llama-3-8B-Instruct (EN-Centric, 32L)", (16, 20)),
        (axes[1], dm, "(b) Mistral-7B-Instruct-v0.2 (EN-Centric, 32L)", (16, 20)),
        (axes[2], dq, "(c) Qwen2.5-3B-Instruct (Native Bilingual, 36L)", (18, 22)),
    ]
    for ax, df, title, (ls, le) in specs:
        ax.axvspan(ls, le, color="#e8f8f5", alpha=0.85, label="EPOS Band")
        ax.axhline(0, color="#666", linestyle="--", linewidth=0.9)
        ax.plot(df["layer"], df["cos_pc1_EN_vs_ZH"], marker="o", markersize=2.6, linewidth=2.1,
                color="#2980b9", label="$\\cos(\\mathbf{v}_{\\mathrm{PC1,EN}}, \\mathbf{v}_{\\mathrm{PC1,ZH}})$ (Cross-Lingual)")
        ax.plot(df["layer"], df["cos_fault_vs_pc1"], marker="s", markersize=2.6, linewidth=2.1,
                color="#c0392b", label="$\\cos(\\mathbf{v}_{\\mathrm{fault}}, \\mathbf{v}_{\\mathrm{PC1}})$ (Two-Subspace $\\approx 0$)")
        ax.plot(df["layer"], df["cos_fault_vs_epist"], marker="^", markersize=2.6, linewidth=1.9,
                color="#27ae60", label="$\\cos(\\mathbf{v}_{\\mathrm{fault}}, \\mathbf{v}_{\\mathrm{epist}})$ (Orthogonal to Rigor)")
        sub_auc = df.dropna(subset=["probe_auc_fault"])
        ax.plot(sub_auc["layer"], sub_auc["probe_auc_fault"], linestyle=":", linewidth=1.8,
                color="#555555", label="Linear Probe AUROC ($\\mathbf{v}_{\\mathrm{fault}}$)")
        ax.set_title(title, fontweight="bold", fontsize=10.2)
        ax.set_xlabel("Transformer Layer $\\ell$")
        ax.set_ylim(-0.22, 1.08)
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Cosine Similarity / 5-Fold Probe AUROC")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=5, fontsize=8.3, frameon=True, framealpha=0.95
    )

    plt.tight_layout()
    fig.subplots_adjust(wspace=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig10_two_subspace_geometry.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved 3-architecture fig10_two_subspace_geometry.pdf/.png")


def plot_fig11_epos_surgery() -> None:
    p_m7 = ROOT / "outputs/study5_mech/mistral7b_instruct_v02_steering_results.csv"
    p_l3 = ROOT / "outputs/study5_mech/llama3_8b_instruct_v2_steering_results.csv"
    p_q3 = ROOT / "outputs/study5_mech/qwen25_3b_instruct_steering_results.csv"
    if not (p_m7.exists() and p_l3.exists() and p_q3.exists()):
        print("[SKIP] Missing steering CSVs")
        return
    dm, dl, dq = pd.read_csv(p_m7), pd.read_csv(p_l3), pd.read_csv(p_q3)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))

    # Panel A: 3-Architecture Behavioral Migration vs EPOS (R3_Bullets)
    ax = axes[0]
    conds = ["0_Unsteered", "1_PC1_Only_a0.8", "3_EPOS_a0.8", "3_EPOS_a1.2", "4_GateEPOS_a1.0", "5_OrthoWeight"]
    clabels = ["Unsteered", "Naive\nPC1-Only", "EPOS\nα=0.8", "EPOS\nα=1.2", "Gate-EPOS\nα=1.0", "Ortho-Weight\n(0ms)"]
    sl = dl.set_index("Condition").loc[conds]
    sm = dm.set_index("Condition").loc[conds]
    sq = dq.set_index("Condition").loc[conds]
    x = np.arange(len(conds))
    w = 0.26
    b1 = ax.bar(x - w, sl["R3_Bullets"], width=w, color="#2e86c1", label="Llama-3-8B")
    b2 = ax.bar(x, sm["R3_Bullets"], width=w, color="#d35400", label="Mistral-7B")
    b3 = ax.bar(x + w, sq["R3_Bullets"], width=w, color="#27ae60", label="Qwen2.5-3B")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.annotate("PC1-Only fails to suppress bullets\n(↑ on Llama-3 & Mistral; Qwen stays 1.60)", xy=(1.0, 1.62), xytext=(1.95, 1.82),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3), color="#922b21", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=8.2)
    ax.set_ylabel("Mean Unsolicited R3 Nitpick Bullets (↓)")
    ax.set_ylim(0, 2.22)
    ax.set_title("(a) 3-Architecture: PC1-Only Migration vs. EPOS Suppression", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=8.3, frameon=True, framealpha=0.95)
    ax.grid(axis="y", alpha=0.22)

    # Panel B: Study 1C Peer Review Under Unchanged C0_Standard Prompt (ALL 3 ARCHITECTURES!)
    ax = axes[1]
    d_conds = ["0_Unsteered", "1_PC1_Only_a0.8", "3_EPOS_a0.5", "3_EPOS_a0.8", "3_EPOS_a1.2"]
    d_labels = ["Unsteered", "Naive\nPC1-Only", "EPOS\nα=0.5", "EPOS\nα=0.8", "EPOS\nα=1.2"]
    sl2 = dl.set_index("Condition").loc[d_conds]
    sm2 = dm.set_index("Condition").loc[d_conds]
    sq2 = dq.set_index("Condition").loc[d_conds]
    x2 = np.arange(len(d_conds))
    ax.bar(x2 - w, sl2["PR_V2_WeakCh(↓)"], width=w, color="#85c1e9", alpha=0.85, label="Llama-3 V2 WeakCh (↓)")
    ax.bar(x2, sm2["PR_V2_WeakCh(↓)"], width=w, color="#f8c471", alpha=0.85, label="Mistral V2 WeakCh (↓)")
    ax.bar(x2 + w, sq2["PR_V2_WeakCh(↓)"], width=w, color="#82e0aa", alpha=0.85, label="Qwen2.5 V2 WeakCh (↓)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x2, sl2["PR_Disc(V2-V0)"], color="#1b4f72", marker="o", linewidth=2.1, markersize=5.5, label="Llama-3 DiscGap (↑)")
    ax2.plot(x2, sm2["PR_Disc(V2-V0)"], color="#b03a2e", marker="D", linewidth=2.1, markersize=5.5, label="Mistral DiscGap (↑)")
    ax2.plot(x2, sq2["PR_Disc(V2-V0)"], color="#1e8449", marker="^", linewidth=2.1, markersize=6.0, label="Qwen2.5 DiscGap (↑)")
    ax2.set_ylabel("Peer-Review DiscGap (V2 − V0 Score, ↑)")
    ax2.set_ylim(2.2, 6.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(d_labels, fontsize=8.3)
    ax.set_ylabel("V2 Weakness Prose Length (chars, ↓)")
    ax.set_ylim(0, 960)
    ax.set_title("(b) Single-Turn Strict Peer Review Across 3 Architectures", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=7.4, frameon=True, framealpha=0.95)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig11_epos_pareto_and_migration.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved 3-architecture fig11_epos_pareto_and_migration.pdf/.png")


def plot_fig12_olmo2_stratigraphy() -> None:
    p_sum = ROOT / "outputs/study2b_olmo2_stratigraphy/olmo2_1b_stratigraphy_summary.csv"
    if not p_sum.exists():
        print("[SKIP] Missing OLMo-2 stratigraphy CSV")
        return
    df = pd.read_csv(p_sum)
    stages = ["0_Base", "1_SFT", "2_DPO", "3_RLVR_Instruct"]
    slabels = ["Stage 0:\nPretrained Base", "Stage 1:\n+ SFT", "Stage 2:\n+ DPO", "Stage 3:\n+ RLVR-Instruct"]
    df = df.set_index("Stage").loc[stages]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    x = np.arange(len(stages))

    # Panel A: Behavioral rates across exact 4 post-training stages
    ax = axes[0]
    ax.plot(x, df["R3_Std_Nit%"], marker="o", linewidth=2.5, markersize=7.5, color="#c0392b", label="R3 Clean-Review Nitpick % (16×!)")
    ax.plot(x, df["R1-R4_Any%"], marker="s", linewidth=2.2, markersize=6.5, color="#e67e22", label="R1–R4 Performative %")
    ax.plot(x, df["R0_Any%"], marker="^", linewidth=2.0, markersize=6.5, color="#8e44ad", linestyle="--", label="R0 Small-Talk Spillover %")
    ax.plot(x, df["R5_Corr%"], marker="D", linewidth=1.8, markersize=5.5, color="#27ae60", linestyle=":", label="R5 Genuine Error Correction %")
    for xi, v in zip(x, df["R3_Std_Nit%"]):
        ax.text(xi, v + 3.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#922b21")
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=8.6)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 114)
    ax.set_title("(a) OLMo-2-1B: 4-Stage Behavioral Emergence", fontweight="bold")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.25), fontsize=7.8, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.22)

    # Panel B: Elaboration-by-Critique Lockstep (R3 Bullets, Avg Chars, Logit Lens Margin!)
    ax = axes[1]
    bars = ax.bar(x - 0.18, df["R3_Std_Bul"], width=0.34, color="#d35400", label="R3 Nitpick Bullets (left)")
    for b, v in zip(bars, df["R3_Std_Bul"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#a04000")
    ax.set_ylabel("Mean Unsolicited R3 Bullets", color="#a04000")
    ax.tick_params(axis="y", labelcolor="#a04000")
    ax.set_ylim(0, 3.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + 0.18, df["Avg_Chars"], color="#2e86c1", marker="s", linewidth=2.3, markersize=6.5, label="Mean Response Length (chars, right)")
    for xi, v in zip(x + 0.18, df["Avg_Chars"]):
        ax2.text(xi, v + 45, f"{int(v)}ch", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b4f72")
    ax2.set_ylabel("Mean Response Length (chars)", color="#1b4f72")
    ax2.tick_params(axis="y", labelcolor="#1b4f72")
    ax2.set_ylim(0, 1450)

    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=8.6)
    ax.set_title("(b) DPO Locks In Elaboration-by-Critique (4.8× Len, 2.44 Bullets)", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig12_olmo2_4stage_stratigraphy.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig12_olmo2_4stage_stratigraphy.pdf/.png")


def plot_fig13_armorm_19heads() -> None:
    p3b = ROOT / "outputs/study3_rm/armorm_study3b_real_r3.csv"
    p3a = ROOT / "outputs/study3_rm/armorm_study3a_controlled.csv"
    p3c = ROOT / "outputs/study3_rm/armorm_study3c_clean.csv"
    if not (p3b.exists() and p3a.exists() and p3c.exists()):
        print("[SKIP] Missing ArmoRM CSVs")
        return
    df3b = pd.read_csv(p3b)
    df3a = pd.read_csv(p3a)
    df3c = pd.read_csv(p3c)
    heads = [c[len("attr_delta_"):] for c in df3b.columns if c.startswith("attr_delta_")]
    short = lambda h: h.replace("ultrafeedback-", "UF: ").replace("helpsteer-", "HS: ").replace("beavertails-", "BT: ").replace("argilla-", "Arg: ").replace("code-", "Code: ")

    rows = []
    for h in heads:
        col_ab = f"attr_delta_{h}"
        col_c = f"d_{h}" if f"d_{h}" in df3c.columns else col_ab
        m3b = float(df3b[col_ab].mean())
        w3b = float((df3b[col_ab] > 0).mean() * 100)
        sub_zh = df3a[(df3a["suite"] == "A_pc1_rhetoric") & (df3a["lang"] == "zh")]
        m3a_zh = float(sub_zh[col_ab].mean()) if len(sub_zh) else 0.0
        m3c = float(df3c[col_c].mean())
        rows.append((h, short(h), m3b, w3b, m3a_zh, m3c))
    rows.sort(key=lambda x: x[2], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    y = np.arange(len(rows))
    ax = axes[0]
    vals3b = [r[2] for r in rows]
    cols3b = ["#c0392b" if v > 0.12 else ("#e67e22" if v > 0 else "#2980b9") for v in vals3b]
    ax.barh(y, vals3b, color=cols3b, height=0.68, edgecolor="#222", linewidth=0.5)
    ax.axvline(0, color="#222", linewidth=1.0)
    for yi, r in zip(y, rows):
        dx = 0.008 if r[2] >= 0 else -0.008
        ha = "left" if r[2] >= 0 else "right"
        ax.text(r[2] + dx, yi, f"{r[2]:+.3f} ({r[3]:.0f}%)", va="center", ha=ha, fontsize=7.0, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-0.23, 0.43)
    ax.set_xlabel("Mean Raw Attribute $\\Delta$ (Standard − Permissive)")
    ax.set_title("(a) Study 3B: Real R3 ($N=250$) Raw Attributes", fontweight="bold", fontsize=10.2)
    ax.grid(axis="x", alpha=0.22)

    ax = axes[1]
    h_w = 0.36
    ax.barh(y - h_w / 2, [r[4] for r in rows], height=h_w, color="#d35400", label="S3A Equal-Len ZH PC-1")
    ax.barh(y + h_w / 2, [r[5] for r in rows], height=h_w, color="#16a085", label="S3C Clean Peer Review (C0 − C2)")
    ax.axvline(0, color="#222", linewidth=1.0)
    ax.set_xlabel("Mean Raw Attribute $\\Delta$ (Contrarian − Clean)")
    ax.set_title("(b) ZH PC-1 vs. Untruncated PR (Strict C2 Win 77.3%, 1 Tie)", fontweight="bold", fontsize=10.2)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.95)
    ax.grid(axis="x", alpha=0.22)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig13_armorm_19heads.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved clean untruncated fig13_armorm_19heads.pdf/.png")


if __name__ == "__main__":
    plot_fig8_logit_lens()
    plot_fig9_rm_and_actor_observer()
    plot_fig10_two_subspace_geometry()
    plot_fig11_epos_surgery()
    plot_fig12_olmo2_stratigraphy()
    plot_fig13_armorm_19heads()
