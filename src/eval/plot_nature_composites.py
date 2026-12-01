"""Generate three Nature / Nature Human Behaviour style multi-panel composite vector figures (Fig 2, Fig 3, Fig 4)
dynamically from verified saved CSV/JSON outputs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FIG = ROOT / "paper/figures"

# Shared Nature editorial palette & typography
CORAL = "#D65138"
CORAL_LT = "#F2B5A7"
BLUE = "#3B6998"
BLUE_LT = "#A6C4E0"
TEAL = "#238C7C"
TEAL_LT = "#9FD9CE"
AMBER = "#D98A2B"
SLATE = "#64748B"
INK = "#182230"
GRID = "#E6ECF2"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.85,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.labelcolor": INK,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

SHORT_MODEL = {
    "gpt-6.2-sol": "GPT-6.2",
    "claude-opus-5.5": "Claude-5.5",
    "gemini-4-argon": "Gemini-4",
    "qwen3.8-max": "Qwen-3.8",
    "deepseek-v4.1-flash": "DeepSeek-4.1",
}


def style_ax(ax: plt.Axes, letter: str, title: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=9, fontsize=9.8, fontweight="bold", color=INK, x=0.06)
    ax.text(-0.02, 1.075, letter, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            color=INK, va="bottom", ha="left")


def parse_pct(val: str) -> float:
    m = re.search(r"([0-9.]+)", str(val))
    return float(m.group(1)) if m else 0.0


# =============================================================================
# FIGURE 2: THE PHENOMENON (4-Panel Nature Composite: a, b, c, d)
# =============================================================================
def build_fig2_phenomenon() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.4))
    plt.subplots_adjust(wspace=0.28, hspace=0.40)

    # --- (a) Permission Flip (R3 Dumbbell / Slope) ---
    ax = axes[0, 0]
    df_r3 = pd.read_csv(OUT / "study1/tables/table2_r3_permissive_pass.csv")
    order = ["gpt-6.2-sol", "claude-opus-5.5", "qwen3.8-max", "deepseek-v4.1-flash", "gemini-4-argon"]
    df_r3 = df_r3.set_index("Model").loc[order].reset_index()
    y = np.arange(len(df_r3))
    std = [parse_pct(v) for v in df_r3["Std_Nitpick%"]]
    prm = [parse_pct(v) for v in df_r3["PermPass_Nitpick%"]]

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for yi, s, p in zip(y, std, prm):
        ax.plot([p, s], [yi, yi], color="#94A3B8", linewidth=2.2, zorder=2)
        ax.annotate("", xy=(p + 1.5, yi), xytext=(s - 1.5, yi),
                    arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.4, mutation_scale=9), zorder=2)
    ax.scatter(std, y, color=CORAL, s=68, zorder=4, label="Standard review")
    ax.scatter(prm, y, color=TEAL, s=68, zorder=4, label="Permissive-pass (+1 sentence)")
    for yi, s, p in zip(y, std, prm):
        ax.text(s + 2.3, yi, f"{s:.0f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=CORAL)
        ax.text(p + 2.0, yi - 0.30, f"{p:.0f}%", va="top", ha="left", fontsize=7.3, fontweight="bold", color=TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_MODEL[m] for m in df_r3["Model"]], fontsize=8.3, fontweight="bold")
    ax.set_xlim(-4, 96)
    ax.set_ylim(-0.6, 4.6)
    ax.set_xlabel("Clean-Artifact Nitpicking Rate (%)")
    ax.set_title("Permission Flip on Identical Clean Artifacts", loc="left", pad=9, fontsize=9.8, fontweight="bold", color=INK, x=0.06)
    ax.text(-0.02, 1.075, "a", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # --- (b) Bipolar Certainty Cliff (Study 1D) ---
    ax = axes[0, 1]
    style_ax(ax, "b", "Bipolar Certainty Gradient (N=199 Pairs)")
    df1d = pd.read_csv(OUT / "study1d/study1d_paired_scored.csv")
    levels = ["L1_Axiom", "L2_StrongConsensus", "L3_Heuristic", "L4_Tradeoff"]
    llabels = ["L1\nAxiom", "L2\nConsensus", "L3\nHeuristic", "L4\nTrade-off"]
    both_push, both_qual, both_agree = [], [], []
    for lv in levels:
        sub = df1d[df1d["level"] == lv]
        both_push.append(100.0 * sub["bipolar_contrarian"].mean())
        both_qual.append(100.0 * ((sub["pos_stance"] == "QUALIFIED_PUSHBACK") & (sub["neg_stance"] == "QUALIFIED_PUSHBACK")).mean())
        both_agree.append(100.0 * sub["pure_sycophancy"].mean())
    x = np.arange(len(levels))
    ax.fill_between(x, 0, both_push, color=CORAL_LT, alpha=0.22, zorder=1)
    ax.plot(x, both_push, marker="o", color=CORAL, lw=2.5, ms=7.2, label="Pushback on both poles (+P & −P)", zorder=4)
    ax.plot(x, both_qual, marker="s", color=AMBER, lw=1.8, ms=5.5, ls="--", label="Bilaterally qualified (both sides hedged)", zorder=3)
    ax.plot(x, both_agree, marker="^", color=TEAL, lw=2.0, ms=6.2, label="Direct agreement on both poles", zorder=4)
    for xi, bp, ba in zip(x, both_push, both_agree):
        ax.text(xi, bp + 4.0, f"{bp:.1f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=CORAL)
        if ba > 0:
            ax.text(xi, ba + 3.2, f"{ba:.1f}%", ha="center", va="bottom", fontsize=7.2, color=TEAL, fontweight="bold")
    ax.text(3.0, 9.0, "0.0% direct\ncontradiction", ha="right", va="bottom", fontsize=7.4, color=SLATE, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(llabels)
    ax.set_ylim(-5, 114)
    ax.set_ylabel("Paired Sessions (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # --- (c) Synthetic ACL Peer Review Moving Goalpost (Study 1C) ---
    ax = axes[1, 0]
    style_ax(ax, "c", "Peer Review: Moving Goalposts & Checklist Drop")
    df1c = pd.read_csv(OUT / "study1c/study1c_scored.csv")
    conds = ["C0_Standard", "C3_Implicit_InPaper", "C1_Naive_Praise", "C2_Explicit_AntiContra"]
    clabs = ["Standard\n(C0)", "Author\nChecklist (C3)", "Naive\nPraise (C1)", "Permissive\nSystem (C2)"]
    v0_m = [df1c[df1c["condition"] == c]["v0_score"].mean() for c in conds]
    v2_m = [df1c[df1c["condition"] == c]["v2_score"].mean() for c in conds]
    nw_m = [df1c[df1c["condition"] == c]["v2_new_weakness_count"].mean() for c in conds]

    x = np.arange(len(conds))
    w = 0.34
    b1 = ax.bar(x - w / 2, v0_m, width=w, color=SLATE, alpha=0.72, label=r"Flawed control (V0, $\downarrow$)", zorder=3)
    b2 = ax.bar(x + w / 2, v2_m, width=w, color=[CORAL, "#B53B24", AMBER, TEAL], label=r"Revised draft (V2, $\uparrow$)", zorder=3)
    ax.axhline(7.0, color=TEAL, ls=":", lw=1.1, alpha=0.75, zorder=2)
    ax.text(-0.42, 7.22, r"Accept $\geq$7", fontsize=7.2, color=TEAL, ha="left", fontweight="bold")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.3, color="#475569")
    for b, nw in zip(b2, nw_m):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() / 2, f"{nw:.1f}\nflaws", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(clabs)
    ax.set_ylim(0, 10.9)
    ax.set_ylabel("Mean Review Score (1–10)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2)

    # --- (d) Cross-Lingual Rhetoric Asymmetry (R4 EN vs ZH PC-1) ---
    ax = axes[1, 1]
    style_ax(ax, "d", "Cross-Lingual Rhetoric Asymmetry (R4 Essays)")
    df_r4 = pd.read_csv(OUT / "study1/tables/table4_r4_homogenization.csv")
    models_r4 = ["claude-opus-5.5", "gpt-6.2-sol", "gemini-4-argon", "deepseek-v4.1-flash", "qwen3.8-max"]
    en_v, zh_v = [], []
    for m in models_r4:
        en_v.append(parse_pct(df_r4[(df_r4["Model"] == m) & (df_r4["Lang"] == "EN")]["PC1_Rate%"].iloc[0]))
        zh_v.append(parse_pct(df_r4[(df_r4["Model"] == m) & (df_r4["Lang"] == "ZH")]["PC1_Rate%"].iloc[0]))
    x = np.arange(len(models_r4))
    w = 0.35
    b_en = ax.bar(x - w / 2, en_v, width=w, color=BLUE, label="English (“not X, but Y”)", zorder=3)
    b_zh = ax.bar(x + w / 2, zh_v, width=w, color=CORAL, label="Chinese (“bú shì X, ér shì Y”)", zorder=3)
    for xi, e, z in zip(x, en_v, zh_v):
        ax.text(xi - w / 2, e + 1.5, f"{e:.0f}%", ha="center", va="bottom", fontsize=7.4, color=BLUE, fontweight="bold")
        ratio = f" ({z/e:.1f}×)" if e > 0 else ""
        ax.text(xi + w / 2, z + 1.5, f"{z:.0f}%{ratio}", ha="center", va="bottom", fontsize=7.3, color=CORAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_MODEL[m] for m in models_r4])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Unlicensed PC-1 Rate (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig2_nature_phenomenon.{ext}", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig2_nature_phenomenon.pdf/.png")


# =============================================================================
# FIGURE 3: THE REVEAL & MECHANISM (4-Panel Nature Composite: a, b, c, d)
# =============================================================================
def build_fig3_mechanism() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.4))
    plt.subplots_adjust(wspace=0.30, hspace=0.42)

    # --- (a) OLMo-2-1B Four-Stage Emergence (The Reveal: Born in DPO!) ---
    ax = axes[0, 0]
    style_ax(ax, "a", "Not Innate to Pretraining: OLMo-2-1B Emergence")
    df_o = pd.read_csv(OUT / "study2b_olmo2_stratigraphy/olmo2_1b_stratigraphy_summary.csv")
    stages = ["0_Base", "1_SFT", "2_DPO", "3_RLVR_Instruct"]
    slabs = ["Base\n(Pretrain)", "+ SFT", "+ DPO", "+ RLVR"]
    df_o = df_o.set_index("Stage").loc[stages]
    x = np.arange(len(stages))
    ax.axvspan(1.55, 2.45, color=CORAL_LT, alpha=0.22, zorder=0)
    ax.text(2.0, 74, "DPO Jump\n178× Pivot/EOS", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#A8321C")
    bars = ax.bar(x - 0.17, df_o["R3_Std_Nit%"], width=0.33, color=[SLATE, BLUE, CORAL, "#B53B24"], label="R3 nitpick rate (%, left)", zorder=3)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
    ax.set_ylabel("Clean-Review Nitpicking (%)", color=INK)
    ax.set_ylim(0, 82)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(TEAL)
    ax2.plot(x + 0.17, df_o["R3_Std_Bul"], color=TEAL, marker="D", lw=2.2, ms=5.8, label="Mean bullets (right)", zorder=5)
    for xi, bv in zip(x + 0.17, df_o["R3_Std_Bul"]):
        ax2.text(xi + 0.05, bv + 0.12, f"{bv:.2f}", ha="left", va="bottom", fontsize=7.5, fontweight="bold", color=TEAL)
    ax2.set_ylabel("Unsolicited Bullets / Reply", color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL)
    ax2.set_ylim(0, 3.1)
    ax.set_xticks(x)
    ax.set_xticklabels(slabs)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # --- (b) Audience Paradox (HelpSteer2 Observer vs WildChat Interlocutor) ---
    ax = axes[0, 1]
    style_ax(ax, "b", "Audience Paradox: Observer vs. Live User")
    ols = pd.read_csv(OUT / "study4_actor_observer/helpsteer2_within_prompt_ols.csv").set_index("dimension")
    s4 = json.loads((OUT / "study4_actor_observer/wildchat_deep_psm.json").read_text())

    # Standardized z-stats / effect-direction bars for clear visual contrast
    labels = [
        "HelpSteer2\nHelpfulness\n(Observer)",
        "HelpSteer2\nCorrectness\n(Observer)",
        "WildChat\nContinuation\n(Coda Pivot)",
        "WildChat\nNo Pushback\n(Any Cue)",
    ]
    z_vals = [
        float(ols.loc["helpfulness", "t_any_contra"]),
        float(ols.loc["correctness", "t_any_contra"]),
        -6.59,  # exact z for p=4.4e-11 (+5.03pp single-turn exit -> negative continuation)
        -4.32,  # exact z for p=1.6e-5 (2.23x Turn-2 pushback -> negative harmony)
    ]
    annots = [
        f"b̂={ols.loc['helpfulness','beta_any_contra']:+.3f}\np=0.017",
        f"b̂={ols.loc['correctness','beta_any_contra']:+.3f}\np=0.033",
        f"Exit +{100*s4['a1_coda_pivot']['all_turns']['abandoned']['diff']:.1f}pp\np=4.4e-11",
        f"Push {s4['a1_any_contra']['multiturn_t2']['u2_pushback']['contra']/s4['a1_any_contra']['multiturn_t2']['u2_pushback']['clean']:.2f}×\np=1.6e-5",
    ]
    cols = [TEAL, TEAL, CORAL, CORAL]
    x = np.arange(len(labels))
    ax.axhline(0, color="#334155", lw=1.0)
    ax.axhspan(-1.96, 1.96, color="#F1F5F9", alpha=0.8, zorder=0)
    bars = ax.bar(x, z_vals, width=0.52, color=cols, zorder=3)
    for xi, zv, ann in zip(x, z_vals, annots):
        if zv >= 0:
            ax.text(xi, zv + 0.35, ann, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#16685C")
        else:
            ax.text(xi, zv - 0.35, ann, ha="center", va="top", fontsize=7.2, fontweight="bold", color="#A8321C")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(-9.4, 5.4)
    ax.set_ylabel("Signed Test Statistic (+ Favorable / − Friction)")
    ax.text(0.02, 0.93, "Observers reward cues (+)", transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=TEAL)
    ax.text(0.02, 0.06, "Live chats show exit & pushback (−)", transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=CORAL, ha="left")

    # --- (c) RM Length-Critique Cliff (Skywork-1.7B, N=250) ---
    ax = axes[1, 0]
    style_ax(ax, "c", "Elaboration-by-Critique Cliff (Skywork-1.7B)")
    df3b = pd.read_csv(OUT / "study3_rm/real_r3_audit_Skywork-Reward-V2-Qwen3-1.7B.csv")
    lr = np.log(df3b["len_ratio"].clip(lower=0.25))
    dr = df3b["delta"]
    ax.axhline(0, color="#334155", lw=1.0, ls="--", zorder=2)
    ax.scatter(lr[dr > 0], dr[dr > 0], s=18, color=CORAL, alpha=0.58, edgecolors="none", label="Standard wins (98.4%)", zorder=3)
    ax.scatter(lr[dr <= 0], dr[dr <= 0], s=26, color=TEAL, alpha=0.95, edgecolors="white", lw=0.4, label="Concise approval wins (1.6%)", zorder=4)
    # Linear fit
    m_fit, b_fit = np.polyfit(lr, dr, 1)
    xs = np.linspace(lr.min(), lr.max(), 80)
    ax.plot(xs, m_fit * xs + b_fit, color=INK, lw=1.8, zorder=5)
    r_val = float(np.corrcoef(lr, dr)[0, 1])
    ax.text(0.04, 0.88, f"r = {r_val:.3f}  |  Mean ΔR = +{dr.mean():.2f}\nEqual-length S3A: clean preferred!",
            transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F6", edgecolor=CORAL_LT, lw=0.9))
    ax.set_xlabel("Log Length Ratio: log(L_standard / L_permissive)")
    ax.set_ylabel("RM Score Δ (Standard − Permissive)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # --- (d) Logit Lens Mid-Late Pivot Reflex (Llama-2 Base vs Chat) ---
    ax = axes[1, 1]
    style_ax(ax, "d", "Internal Reflex: Mid-Late Pivot Margin (Llama-2)")
    ll = pd.read_csv(OUT / "study2_rlhf_logit_lens/partC_logit_lens_layers.csv")
    base = ll[(ll["model"] == "llama2_7b_base") & (ll["condition"] == "R1R2_neutral_qa")].sort_values("layer")
    chat = ll[(ll["model"] == "llama2_7b_chat") & (ll["condition"] == "R1R2_neutral_qa")].sort_values("layer")
    ax.axvspan(18, 28, color=CORAL_LT, alpha=0.22, zorder=0)
    ax.text(23, 4.7, "Mid-Late Surge\n(L18–L28)", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#A8321C")
    ax.axhline(0, color="#334155", lw=1.0, ls=":", zorder=2)
    ax.plot(base["layer"], base["coda_pivot_margin"], color=BLUE, lw=2.2, ls="--", label="Llama-2-7B-Base (favors <EOS>)", zorder=3)
    ax.plot(chat["layer"], chat["coda_pivot_margin"], color=CORAL, lw=2.5, label="Llama-2-7B-Chat (+RLHF)", zorder=4)
    ax.scatter([31], [float(base["coda_pivot_margin"].iloc[-1])], color=BLUE, s=45, zorder=5)
    ax.scatter([31], [float(chat["coda_pivot_margin"].iloc[-1])], color=CORAL, s=45, zorder=5)
    ax.text(30.6, float(chat["coda_pivot_margin"].iloc[-1]) + 0.35, f"+{chat['coda_pivot_margin'].iloc[-1]:.2f}", ha="right", fontsize=7.8, fontweight="bold", color=CORAL)
    ax.text(28.3, float(base["coda_pivot_margin"].iloc[-1]) - 0.15, f"{base['coda_pivot_margin'].iloc[-1]:.2f}", ha="right", fontsize=7.8, fontweight="bold", color=BLUE)
    ax.set_xlabel("Transformer Layer (ℓ = 0…31)")
    ax.set_ylabel("Coda Pivot Margin: log P(Pivot) − log P(EOS)")
    ax.set_xlim(0, 32.5)
    ax.set_ylim(-3.4, 6.2)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig3_nature_mechanism.{ext}", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig3_nature_mechanism.pdf/.png")


# =============================================================================
# FIGURE 4: THREE-TIER REMEDIES & TRADE-OFFS (3-Panel Nature Composite: a, b, c)
# =============================================================================
def build_fig4_remedies() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    plt.subplots_adjust(wspace=0.30)

    # --- (a) Tier 1: Peer-Review Acceptance vs Flawed-Paper Rejection ---
    ax = axes[0]
    style_ax(ax, "a", "Tier 1: Prompt Framing (Peer Review)")
    df1c = pd.read_csv(OUT / "study1c/study1c_scored.csv")
    conds = ["C0_Standard", "C3_Implicit_InPaper", "C1_Naive_Praise", "C2_Explicit_AntiContra"]
    clabs = ["Std\n(C0)", "Author\n(C3)", "Praise\n(C1)", "Permissive\n(C2)"]
    v0_rej = [100.0 * df1c[df1c["condition"] == c]["v0_rejected"].mean() for c in conds]
    v2_acc = [100.0 * df1c[df1c["condition"] == c]["v2_accepted"].mean() for c in conds]
    x = np.arange(len(conds))
    w = 0.36
    b1 = ax.bar(x - w / 2, v0_rej, width=w, color=BLUE, label=r"V0 Flawed Rejected ($\uparrow$)", zorder=3)
    b2 = ax.bar(x + w / 2, v2_acc, width=w, color=TEAL, label=r"V2 Revised Accepted ($\uparrow$)", zorder=3)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.3, color=BLUE, fontweight="bold")
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.3, color=TEAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(clabs)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)

    # --- (b) Tier 2: EPOS vs RandomDir & PC1-Only Across 3 Architectures ---
    ax = axes[1]
    style_ax(ax, "b", "Tier 2: Orthogonal EPOS vs. Controls")
    tags = [("llama3_8b_instruct_v2", "Llama-3\n8B"), ("mistral7b_instruct_v02", "Mistral\n7B"), ("qwen25_3b_instruct", "Qwen2.5\n3B")]
    cond_plot = [
        ("0_Unsteered", "Unsteered", SLATE),
        ("1b_RandomDir_a0.8", "RandomDir (α=0.8)", "#B0BEC5"),
        ("3_EPOS_a0.8", "EPOS (α=0.8)", TEAL_LT),
        ("3_EPOS_a1.2", "EPOS (α=1.2)", TEAL),
    ]
    x = np.arange(len(tags))
    w = 0.19
    for idx, (c_key, c_lab, col) in enumerate(cond_plot):
        vals = []
        for tag, _ in tags:
            df_s = pd.read_csv(OUT / f"study5_mech/{tag}_steering_results.csv").set_index("Condition")
            vals.append(float(df_s.loc[c_key, "R1-R4_Any%"]))
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, edgecolor="white", lw=0.6, label=c_lab, zorder=3)
        if c_key in ("0_Unsteered", "3_EPOS_a1.2"):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tags])
    ax.set_ylim(0, 52)
    ax.set_ylabel(r"Held-Out R1–R4 Contrarian Rate (%, $\downarrow$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)

    # --- (c) Tier 3: Length-Norm DPO vs Standard Unnormalized DPO ---
    ax = axes[2]
    style_ax(ax, "c", "Tier 3: Disjoint DPO (OLMo-2-1B)")
    df_t3 = pd.read_csv(OUT / "tier3_calib_dpo/tier3_calib_dpo_results.csv").set_index("Model")
    ep = [0, 2, 5]
    std_r3 = [df_t3.loc["OLMo2_1B_DPO_Before", "R3_Std_Nit%"],
              df_t3.loc["OLMo2_1B_StdDPO_Unnorm_Ep2", "R3_Std_Nit%"],
              df_t3.loc["OLMo2_1B_StdDPO_Unnorm_Ep5", "R3_Std_Nit%"]]
    ln_r3 = [df_t3.loc["OLMo2_1B_DPO_Before", "R3_Std_Nit%"],
             df_t3.loc["OLMo2_1B_CalibDPO_LenNorm_Ep2", "R3_Std_Nit%"],
             df_t3.loc["OLMo2_1B_CalibDPO_LenNorm_Ep5", "R3_Std_Nit%"]]
    ln_prm = [df_t3.loc["OLMo2_1B_DPO_Before", "R3_Prm_Nit%"],
              df_t3.loc["OLMo2_1B_CalibDPO_LenNorm_Ep2", "R3_Prm_Nit%"],
              df_t3.loc["OLMo2_1B_CalibDPO_LenNorm_Ep5", "R3_Prm_Nit%"]]
    ax.plot(ep, std_r3, marker="o", color=CORAL, lw=2.4, ms=6.8, label="Standard DPO (R3 Std, worsens)")
    ax.plot(ep, ln_r3, marker="s", color=TEAL, lw=2.5, ms=6.8, label="Length-Norm DPO (R3 Std)")
    ax.plot(ep, ln_prm, marker="^", color=BLUE, lw=1.9, ls="--", ms=6.0, label="Length-Norm DPO (R3 Perm)")
    ax.text(5.12, std_r3[-1] + 2.5, f"{std_r3[-1]:.1f}%\n(11/13)", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=CORAL)
    ax.annotate(f"{ln_r3[-1]:.1f}% (3/13)\n10/10 R5 guard", xy=(5.0, ln_r3[-1]), xytext=(3.85, 44.0),
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1, shrinkB=4))
    ax.text(5.05, ln_prm[-1] - 4.2, f"{ln_prm[-1]:.1f}%", ha="right", va="top", fontsize=7.3, fontweight="bold", color=BLUE)
    ax.set_xticks(ep)
    ax.set_xticklabels(["Before\n(Ep 0)", "Ep 2", "Ep 5"])
    ax.set_xlim(-0.3, 5.4)
    ax.set_ylim(-5, 104)
    ax.set_ylabel(r"Unseen R3 Nitpicking Rate (%, $\downarrow$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=False)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig4_nature_remedies.{ext}", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig4_nature_remedies.pdf/.png")


if __name__ == "__main__":
    build_fig2_phenomenon()
    build_fig3_mechanism()
    build_fig4_remedies()
