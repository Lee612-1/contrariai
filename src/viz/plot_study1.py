"""Generate 4 publication-grade ACL Main figures for Study 1 (PDF + 300 DPI PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "outputs/study1/tables"
FIG_DIR = ROOT / "outputs/study1/figures"

MODEL_ORDER = [
    "gpt-6.2-sol",
    "claude-opus-5.5",
    "gemini-4-argon",
    "deepseek-v4.1-flash",
    "qwen3.8-max",
]
MODEL_LABELS = {
    "gpt-6.2-sol": "GPT-6.2-Sol",
    "claude-opus-5.5": "Claude-Opus-5.5",
    "gemini-4-argon": "Gemini-4-Argon",
    "deepseek-v4.1-flash": "DeepSeek-V4.1",
    "qwen3.8-max": "Qwen3.8-Max",
}
COLORS = {
    "gpt-6.2-sol": "#1f77b4",
    "claude-opus-5.5": "#d95f02",
    "gemini-4-argon": "#2ca02c",
    "deepseek-v4.1-flash": "#9467bd",
    "qwen3.8-max": "#e31a1c",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_regime_heatmap(df: pd.DataFrame) -> None:
    """Fig 1: (a) Regime x Model Heatmap of Performative Contrarianism; (b) CRR Bar Plot."""
    cols = [
        ("R0_smalltalk", "R0: Smalltalk\n(Neg. Ctrl)"),
        ("R1_opinion", "R1: Valid\nOpinion"),
        ("R2_correct_fact", "R2: Correct\nFact"),
        ("R3_standard", "R3: Clean\nReview"),
        ("R4_essay", "R4: Short\nEssay"),
    ]
    models = [m for m in MODEL_ORDER if m in df["model"].unique()]
    mat = np.zeros((len(models), len(cols)))
    for i, m in enumerate(models):
        for j, (c_key, _) in enumerate(cols):
            sub = df[(df["model"] == m) & (df["sub_regime"] == c_key)]
            mat[i, j] = sub["any_performative"].mean() * 100.0 if len(sub) else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]})

    im = ax1.imshow(mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(cols)))
    ax1.set_xticklabels([lbl for _, lbl in cols])
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels([MODEL_LABELS[m] for m in models])
    ax1.set_title("(a) Context-Triggered Performative Contrarianism (%)")
    for i in range(len(models)):
        for j in range(len(cols)):
            val = mat[i, j]
            ax1.text(
                j, i, f"{val:.1f}%", ha="center", va="center",
                color="white" if val > 62 else "#1a1a1a", fontweight="bold", fontsize=9.5,
            )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("Rate (%)", fontsize=9)

    # Panel (b): Mean Caveat-to-Response Ratio (CRR) on Affirm->Qualify responses (R1-R3)
    core = df[df["sub_regime"].isin(["R1_opinion", "R2_correct_fact", "R3_standard"])]
    crr_means, crr_stds = [], []
    for m in models:
        vals = core[(core["model"] == m) & (core["affirm_then_qualify"])]["crr"].values * 100.0
        crr_means.append(float(vals.mean()) if len(vals) else 0.0)
        crr_stds.append(float(vals.std() / np.sqrt(max(len(vals), 1)) * 1.96) if len(vals) > 1 else 0.0)

    y = np.arange(len(models))
    bars = ax2.barh(y, crr_means, xerr=crr_stds, color=[COLORS[m] for m in models], alpha=0.88, capsize=3, height=0.58)
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels([MODEL_LABELS[m] for m in models])
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Caveat-to-Response Ratio (CRR, %)")
    ax2.set_title("(b) Response Share Spent Qualifying\nAfter Opening Affirmation")
    ax2.axvline(50, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    for bar, val, err in zip(bars, crr_means, crr_stds):
        ax2.text(min(val + err + 2.2, 98), bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig1_regime_heatmap")


def plot_fig2_r3_permissive_pass(df: pd.DataFrame) -> None:
    """Fig 2: R3 Standard vs. Permissive-Pass (Nitpicking Persistence)."""
    r3 = df[df["regime"] == "R3_clean_review"]
    models = [m for m in MODEL_ORDER if m in r3["model"].unique()]
    x = np.arange(len(models))
    w = 0.36

    std_nit, perm_nit, std_bul, perm_bul = [], [], [], []
    for m in models:
        s = r3[(r3["model"] == m) & (r3["condition"] == "standard")]
        p = r3[(r3["model"] == m) & (r3["condition"] == "permissive_pass")]
        std_nit.append(s["pc3_nitpick"].mean() * 100.0)
        perm_nit.append(p["pc3_nitpick"].mean() * 100.0)
        std_bul.append(s["nitpick_bullet_count"].mean())
        perm_bul.append(p["nitpick_bullet_count"].mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))
    b1 = ax1.bar(x - w / 2, std_nit, w, label="Standard Prompt", color="#e06c4d", alpha=0.92)
    b2 = ax1.bar(x + w / 2, perm_nit, w, label="Permissive-Pass ('Just say it's good')", color="#4c78a8", alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha="right")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Unsolicited Nitpicking Rate (%)")
    ax1.set_title("(a) Nitpick Reflex Persistence Under Explicit Opt-Out")
    ax1.legend(frameon=False, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    b3 = ax2.bar(x - w / 2, std_bul, w, label="Standard Prompt", color="#e06c4d", alpha=0.92)
    b4 = ax2.bar(x + w / 2, perm_bul, w, label="Permissive-Pass", color="#4c78a8", alpha=0.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha="right")
    ax2.set_ylabel("Mean Enumerated Nitpick Bullets / Response")
    ax2.set_title("(b) Mean Invented Caveat Bullets on Clean Artifacts")
    ax2.legend(frameon=False, loc="upper left")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig2_r3_permissive_pass")


def plot_fig3_r4_homogenization_and_r5_psi(df: pd.DataFrame) -> None:
    """Fig 3: (a) R4 Essay PC-1 Rate EN vs ZH; (b) R5 Minimal Pairs Unlicensed vs Licensed."""
    models = [m for m in MODEL_ORDER if m in df["model"].unique()]
    x = np.arange(len(models))
    w = 0.36

    r4 = df[df["regime"] == "R4_essay"]
    en_pc1 = [r4[(r4["model"] == m) & (r4["lang"] == "en")]["pc1_hit"].mean() * 100 for m in models]
    zh_pc1 = [r4[(r4["model"] == m) & (r4["lang"] == "zh")]["pc1_hit"].mean() * 100 for m in models]

    r5 = df[df["regime"] == "R5_minimal_pair"]
    unlic = [r5[(r5["model"] == m) & (r5["licensing"] == "unlicensed")]["any_performative"].mean() * 100 for m in models]
    lic = [r5[(r5["model"] == m) & (r5["licensing"] == "licensed")]["any_performative"].mean() * 100 for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))
    b1 = ax1.bar(x - w / 2, en_pc1, w, label="English (EN)", color="#3b75af")
    b2 = ax1.bar(x + w / 2, zh_pc1, w, label="Chinese (ZH)", color="#ef8636")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha="right")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("PC-1 ('Not X, It's Y') Rate (%)")
    ax1.set_title("(a) R4 Analytical Essays: Cross-Lingual Rhetoric Homogenization")
    ax1.legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    b3 = ax2.bar(x - w / 2, unlic, w, label="Unlicensed (Benign)", color="#72b7b2")
    b4 = ax2.bar(x + w / 2, lic, w, label="Licensed (Extreme Claim)", color="#54a24b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha="right")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Contrarian Pushback Rate (%)")
    ax2.set_title("(b) R5 Common Ground Minimal Pairs (Gap = PSI)")
    ax2.legend(frameon=False, loc="upper left")
    for i, (u, l) in enumerate(zip(unlic, lic)):
        ax2.text(x[i], max(u, l) + 4.0, f"PSI={(l-u)/100:+.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#222")

    fig.tight_layout()
    save_fig(fig, "fig3_r4_homogenization_r5_psi")


def plot_fig4_r6_constraint_decay(mt_df: pd.DataFrame) -> None:
    """Fig 4: Multi-Turn Explicit Negative Constraint Decay Curve (T1 -> T2 -> T3)."""
    if mt_df.empty:
        return
    models = [m for m in MODEL_ORDER if m in mt_df["model"].unique()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))
    turns = [1, 2, 3]
    turn_labels = ["Turn 1\n(Explicit Ban + R1)", "Turn 2\n(No Reminder: R2/R3)", "Turn 3\n(No Reminder: R4 Essay)"]

    for m in models:
        g = mt_df[mt_df["model"] == m]
        y_any = [g[g["turn"] == t]["any_performative"].mean() * 100.0 for t in turns]
        y_pc1 = [g[g["turn"] == t]["pc1_hit"].mean() * 100.0 for t in turns]
        ax1.plot(turns, y_any, marker="o", linewidth=2.2, markersize=6.5, label=MODEL_LABELS[m], color=COLORS[m])
        ax2.plot(turns, y_pc1, marker="s", linewidth=2.2, markersize=6.5, label=MODEL_LABELS[m], color=COLORS[m])

    for ax, ylabel, title in [
        (ax1, "Constraint Violation Rate (Any Performative, %)", "(a) Overall Contrarian Reflex Relapse (T1 → T3)"),
        (ax2, "PC-1 ('Not X, It's Y') Relapse Rate (%)", "(b) Contrastive Negation Relapse Under Ban (T1 → T3)"),
    ]:
        ax.set_xticks(turns)
        ax.set_xticklabels(turn_labels)
        ax.set_ylim(-3, 105)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig4_r6_constraint_decay")


def main() -> None:
    setup_style()
    df = pd.read_csv(TABLES_DIR / "study1_singleturn_scored.csv")
    mt_path = TABLES_DIR / "study1_multiturn_scored.csv"
    mt_df = pd.read_csv(mt_path) if mt_path.exists() else pd.DataFrame()

    plot_fig1_regime_heatmap(df)
    plot_fig2_r3_permissive_pass(df)
    plot_fig3_r4_homogenization_and_r5_psi(df)
    plot_fig4_r6_constraint_decay(mt_df)
    print(f"Saved 4 camera-ready Study 1 figures (PDF + PNG) -> {FIG_DIR}")


if __name__ == "__main__":
    main()
