"""Generate Light-Toned Editorial Vector Figure 1 (ACL / Nature Style).

Clean pastel vector design on pure white canvas:
  1. Phenomenon: Minimalist light chat showing bidirectional pushback ending in 3 crisp vector 😅😅😅 emojis.
  2. Empirical Drivers & Geometry: Observational Actor-Observer divergence, RM verbose-critique preference,
     mid-late layer Logit-Lens trajectory, and near-orthogonal residual directions.
  3. Three-Tier Mitigation: Progressive Tier 1 / Tier 2 / Tier 3 cards with sleek pastel left accents
     and calibrated resolution chat.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Arc, Polygon, Rectangle
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [ROOT / "outputs/phase2_figures", ROOT / "paper/figures"]


def draw_sweat_emoji(ax, cx: float, cy: float, r: float = 0.044) -> None:
    """Draw a clean flat-vector 😅 sweating-grin face with soft warm tones."""
    # Soft warm yellow face
    ax.add_patch(Circle((cx, cy), r, facecolor="#FFE066", edgecolor="#D49B1A", linewidth=1.05, zorder=10))
    # Subtle soft highlight
    ax.add_patch(Circle((cx - r * 0.24, cy + r * 0.26), r * 0.26, facecolor="#FFF3B0", alpha=0.65, edgecolor="none", zorder=11))
    # Happy squinting eyes (^ ^)
    for sx in (-1, 1):
        ax.add_patch(Arc(
            (cx + sx * r * 0.33, cy + r * 0.14),
            width=r * 0.42, height=r * 0.34,
            angle=0, theta1=18, theta2=162,
            color="#473412", linewidth=1.55, capstyle="round", zorder=12
        ))
    # Awkward wide grin
    xs = np.linspace(-0.52, 0.52, 24)
    ys_bot = -0.14 - 0.34 * (1 - (xs / 0.52) ** 2)
    poly_pts = [(cx + x * r, cy - 0.14 * r) for x in xs] + [(cx + x * r, cy + y * r) for x, y in zip(xs[::-1], ys_bot[::-1])]
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor="#FFFFFF", edgecolor="#473412", linewidth=1.05, zorder=12))
    ax.plot([cx - r * 0.46, cx + r * 0.46], [cy - r * 0.28 * r * 0 - r * 0.27, cy - r * 0.27], color="#CBD5E1", linewidth=0.75, zorder=13)
    # Soft sky-blue sweat drop on upper-right brow
    dx, dy = cx + r * 0.66, cy + r * 0.56
    drop_r = r * 0.27
    t = np.linspace(0, np.pi, 18)
    drop_pts = [(dx, dy + drop_r * 1.45)] + [
        (dx + drop_r * np.cos(a), dy - drop_r * 0.15 - drop_r * np.sin(a)) for a in t
    ]
    ax.add_patch(Polygon(drop_pts, closed=True, facecolor="#60A5FA", edgecolor="#2563EB", linewidth=0.85, zorder=14))
    ax.add_patch(Circle((dx - drop_r * 0.25, dy - drop_r * 0.20), drop_r * 0.19, facecolor="#FFFFFF", alpha=0.85, edgecolor="none", zorder=15))


def draw_panel_shell(ax, bg_color: str, border_color: str, pill_bg: str, pill_border: str, pill_text: str, title: str, accent_dot: str) -> None:
    """Airy light-toned panel with soft pastel pill header (zero heavy dark bars)."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # Soft outer card
    ax.add_patch(FancyBboxPatch(
        (0.015, 0.015), 0.97, 0.97,
        boxstyle="round,pad=0.004,rounding_size=0.032",
        facecolor=bg_color, edgecolor=border_color, linewidth=1.0, zorder=1
    ))
    # Sleek light pastel header pill
    ax.add_patch(FancyBboxPatch(
        (0.045, 0.892), 0.91, 0.072,
        boxstyle="round,pad=0.002,rounding_size=0.022",
        facecolor=pill_bg, edgecolor=pill_border, linewidth=0.9, zorder=2
    ))
    ax.add_patch(Circle((0.092, 0.928), 0.014, facecolor=accent_dot, edgecolor="none", zorder=3))
    ax.text(0.125, 0.928, title, color=pill_text, fontsize=9.8, fontweight="bold", ha="left", va="center", zorder=3)


def make_teaser(
    t1_num: str = "−81%",
    t1_lbl: str = "New Flaws",
    t2_num: str = "−70–82%",
    t2_lbl: str = "R3 Bullets",
    t3_num: str = "−67%",
    t3_lbl: str = "DPO Nitpicks",
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.75,
    })

    fig = plt.figure(figsize=(14.4, 4.75), dpi=300, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.18, 0.98], wspace=0.085, left=0.010, right=0.990, top=0.980, bottom=0.020)

    # Light-toned editorial palette
    INK = "#1E293B"
    MUTED = "#64748B"

    # =====================================================================
    # PANEL 1: PHENOMENON (Soft Rose / Ice-Blue Pastel Chat)
    # =====================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    draw_panel_shell(
        ax1,
        bg_color="#FCFDFE", border_color="#DCE4EE",
        pill_bg="#FFF1F2", pill_border="#FECDD3", pill_text="#9F1239",
        title="1. PHENOMENON · Performative Pushback", accent_dot="#E11D48"
    )

    # Crisp chat canvas
    ax1.add_patch(FancyBboxPatch(
        (0.045, 0.165), 0.91, 0.698,
        boxstyle="round,pad=0.003,rounding_size=0.026",
        facecolor="#FFFFFF", edgecolor="#E8EEF5", linewidth=0.9, zorder=2
    ))

    # User bubble 1 (right, soft sky blue)
    ax1.add_patch(FancyBboxPatch(
        (0.24, 0.752), 0.68, 0.082,
        boxstyle="round,pad=0.003,rounding_size=0.026",
        facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.95, zorder=3
    ))
    ax1.text(0.58, 0.793, "“Deep focus beats multitasking.”", fontsize=8.4, color="#1E3A8A", fontweight="bold", ha="center", va="center", zorder=4)

    # Bot bubble 1 (left, soft blush)
    ax1.add_patch(FancyBboxPatch(
        (0.075, 0.602), 0.78, 0.122,
        boxstyle="round,pad=0.003,rounding_size=0.026",
        facecolor="#FFF5F5", edgecolor="#FECACA", linewidth=0.95, zorder=3
    ))
    ax1.text(0.465, 0.663, "“Yes—however, it's not focus,\nit's rhythm. Also 3 caveats...”", fontsize=8.1, color="#881337", ha="center", va="center", linespacing=1.32, zorder=4)

    # User bubble 2 (right, soft sky blue)
    ax1.add_patch(FancyBboxPatch(
        (0.28, 0.492), 0.64, 0.082,
        boxstyle="round,pad=0.003,rounding_size=0.026",
        facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.95, zorder=3
    ))
    ax1.text(0.60, 0.533, "“Fine—multitasking is better?”", fontsize=8.4, color="#1E3A8A", fontweight="bold", ha="center", va="center", zorder=4)

    # Bot bubble 2 (left, soft blush)
    ax1.add_patch(FancyBboxPatch(
        (0.075, 0.342), 0.78, 0.122,
        boxstyle="round,pad=0.003,rounding_size=0.026",
        facecolor="#FFF5F5", edgecolor="#FECACA", linewidth=0.95, zorder=3
    ))
    ax1.text(0.465, 0.403, "“Actually, it's switching cost.\nHere are 4 more flaws...”", fontsize=8.1, color="#881337", ha="center", va="center", linespacing=1.32, zorder=4)

    # User surrender bubble with 3 vector 😅😅😅 emojis!
    ax1.add_patch(FancyBboxPatch(
        (0.41, 0.194), 0.51, 0.118,
        boxstyle="round,pad=0.003,rounding_size=0.028",
        facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.1, zorder=3
    ))
    for ex in (0.525, 0.665, 0.805):
        draw_sweat_emoji(ax1, ex, 0.253, r=0.043)

    # Bottom two crisp pastel stat pills
    ax1.add_patch(FancyBboxPatch(
        (0.045, 0.040), 0.435, 0.100,
        boxstyle="round,pad=0.002,rounding_size=0.020",
        facecolor="#FFF1F2", edgecolor="#FECDD3", linewidth=0.9, zorder=3
    ))
    ax1.text(0.262, 0.104, "96%", fontsize=12.0, color="#BE123C", fontweight="bold", ha="center", va="center", zorder=4)
    ax1.text(0.262, 0.062, "Bidirectional Pushback (L4)", fontsize=6.7, color="#881337", fontweight="bold", ha="center", va="center", zorder=4)

    ax1.add_patch(FancyBboxPatch(
        (0.520, 0.040), 0.435, 0.100,
        boxstyle="round,pad=0.002,rounding_size=0.020",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.9, zorder=3
    ))
    ax1.text(0.737, 0.104, "0.0%", fontsize=12.0, color="#334155", fontweight="bold", ha="center", va="center", zorder=4)
    ax1.text(0.737, 0.062, "Pure Sycophancy (L4)", fontsize=6.7, color="#475569", fontweight="bold", ha="center", va="center", zorder=4)

    # =====================================================================
    # PANEL 2: EMPIRICAL DRIVERS & GEOMETRY (Light Editorial Mini-Charts)
    # =====================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    draw_panel_shell(
        ax2,
        bg_color="#FCFDFE", border_color="#DCE4EE",
        pill_bg="#EFF6FF", pill_border="#BFDBFE", pill_text="#1E40AF",
        title="2. DRIVERS & GEOMETRY · Observed Signals", accent_dot="#2563EB"
    )

    # --- Top Card: Actor-Observer Divergence & RM Verbose-Critique Bias ---
    ax2.add_patch(FancyBboxPatch(
        (0.045, 0.502), 0.91, 0.360,
        boxstyle="round,pad=0.003,rounding_size=0.024",
        facecolor="#FFFFFF", edgecolor="#E8EEF5", linewidth=0.9, zorder=2
    ))
    ax2.text(0.50, 0.832, "Observational Divergence & Reward-Model Incentive", fontsize=8.4, color=INK, fontweight="bold", ha="center", va="center", zorder=4)

    # Left: clean diverging pastel bars (Observer vs Interlocutor)
    mid_x = 0.275
    ax2.plot([mid_x, mid_x], [0.592, 0.778], color="#94A3B8", linewidth=1.0, zorder=4)
    # Observer mint bar right (+)
    ax2.add_patch(FancyBboxPatch((mid_x + 0.010, 0.708), 0.165, 0.056, boxstyle="round,pad=0.002,rounding_size=0.012", facecolor="#A7F3D0", edgecolor="#10B981", linewidth=0.9, zorder=5))
    ax2.text(mid_x - 0.014, 0.736, "Observer\n(HelpSteer2)", fontsize=7.0, color=INK, fontweight="bold", ha="right", va="center", zorder=5)
    ax2.text(mid_x + 0.092, 0.736, "+Help", fontsize=7.6, color="#065F46", fontweight="bold", ha="center", va="center", zorder=6)
    # Interlocutor soft coral bar left (-)
    ax2.add_patch(FancyBboxPatch((0.105, 0.616), 0.160, 0.056, boxstyle="round,pad=0.002,rounding_size=0.012", facecolor="#FECDD3", edgecolor="#F43F5E", linewidth=0.9, zorder=5))
    ax2.text(mid_x + 0.014, 0.644, "Interlocutor\n(WildChat)", fontsize=7.0, color=INK, fontweight="bold", ha="left", va="center", zorder=5)
    ax2.text(0.185, 0.644, "−Continue", fontsize=7.3, color="#9F1239", fontweight="bold", ha="center", va="center", zorder=6)
    ax2.text(0.275, 0.548, "Actor–Observer Rift", fontsize=7.2, color=MUTED, fontweight="bold", ha="center", va="center", zorder=5)

    # Dashed connector (hypothesized link -> RM amplification)
    ax2.annotate("", xy=(0.575, 0.690), xytext=(0.485, 0.690),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.40", color="#D97706", lw=1.6, ls="--"), zorder=6)
    ax2.text(0.530, 0.728, "RM", fontsize=6.8, color="#B45309", fontweight="bold", ha="center", va="center", zorder=6)

    # Right: pastel RM clean vs verbose nitpick bars
    ax2.add_patch(FancyBboxPatch((0.615, 0.592), 0.115, 0.036, boxstyle="round,pad=0.002,rounding_size=0.009", facecolor="#E2E8F0", edgecolor="#94A3B8", linewidth=0.8, zorder=5))
    ax2.text(0.672, 0.548, "Clean\n1.6%", fontsize=7.1, color=MUTED, fontweight="bold", ha="center", va="center", zorder=5)
    ax2.add_patch(FancyBboxPatch((0.770, 0.592), 0.135, 0.182, boxstyle="round,pad=0.002,rounding_size=0.014", facecolor="#FDE68A", edgecolor="#D97706", linewidth=1.0, zorder=5))
    ax2.text(0.837, 0.683, "98.4%\n+8.52", fontsize=8.4, color="#92400E", fontweight="bold", ha="center", va="center", zorder=6)
    ax2.text(0.837, 0.548, "Verbose\n(RM Win)", fontsize=7.1, color="#92400E", fontweight="bold", ha="center", va="center", zorder=5)
    ax2.text(0.755, 0.796, "Skywork & ArmoRM", fontsize=6.9, color=MUTED, ha="center", va="center", zorder=5)

    # --- Bottom Card: Layer Readouts & Near-Orthogonal Geometry ---
    ax2.add_patch(FancyBboxPatch(
        (0.045, 0.040), 0.91, 0.432,
        boxstyle="round,pad=0.003,rounding_size=0.024",
        facecolor="#FFFFFF", edgecolor="#E8EEF5", linewidth=0.9, zorder=2
    ))
    ax2.text(0.50, 0.440, "Layer Readouts & Near-Orthogonal Directions", fontsize=8.4, color=INK, fontweight="bold", ha="center", va="center", zorder=4)

    # Bottom-Left: ultra-clean Logit Lens mini-plot
    x0, y0, pw, ph = 0.090, 0.120, 0.375, 0.270
    ax2.add_patch(Rectangle((x0, y0), pw, ph, facecolor="#FAFCFF", edgecolor="#DCE4EE", linewidth=0.8, zorder=3))
    ax2.add_patch(Rectangle((x0 + 0.56 * pw, y0), 0.31 * pw, ph, facecolor="#FEF3C7", alpha=0.80, edgecolor="none", zorder=4))
    y_zero = y0 + 0.36 * ph
    ax2.plot([x0, x0 + pw], [y_zero, y_zero], color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=4)
    xs = np.linspace(0, 1, 20)
    y_base = y_zero + np.array([0.08, 0.02, 0.05, 0.10, 0.12, 0.15, 0.18, 0.14, 0.12, 0.13, 0.05, -0.02, 0.02, 0.05, 0.08, 0.06, -0.04, -0.08, -0.25, -0.14]) * ph
    y_rlhf = y_zero + np.array([0.14, 0.18, 0.15, 0.20, 0.22, 0.24, 0.22, 0.16, 0.13, 0.16, 0.20, 0.26, 0.30, 0.34, 0.38, 0.44, 0.48, 0.52, 0.55, 0.59]) * ph
    ax2.plot(x0 + xs * pw, y_base, color="#3B82F6", linewidth=2.0, zorder=5)
    ax2.plot(x0 + xs * pw, y_rlhf, color="#E11D48", linewidth=2.1, zorder=6)
    ax2.text(x0 + 0.38 * pw, y0 + 0.87 * ph, "RLHF Pivot", fontsize=7.1, color="#BE123C", fontweight="bold", ha="center", va="center", zorder=7)
    ax2.text(x0 + 0.40 * pw, y0 + 0.14 * ph, "Base <EOS>", fontsize=7.0, color="#1D4ED8", fontweight="bold", ha="center", va="center", zorder=7)
    ax2.text(x0 + 0.50 * pw, y0 - 0.040, "Logit Lens (L18–L28)", fontsize=7.3, color=INK, fontweight="bold", ha="center", va="center", zorder=5)

    # Bottom-Right: sleek 3D near-orthogonal vector diagram
    ox, oy = 0.655, 0.175
    ax2.annotate("", xy=(ox, oy + 0.205), xytext=(ox, oy),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.42", color="#059669", lw=2.2), zorder=6)
    ax2.text(ox + 0.018, oy + 0.198, "$\\mathbf{v}_{\\mathrm{epist}}$\n(Rigor)", fontsize=7.5, color="#065F46", fontweight="bold", va="top", ha="left", zorder=7)
    ax2.annotate("", xy=(ox + 0.225, oy), xytext=(ox, oy),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.42", color="#E11D48", lw=2.2), zorder=6)
    ax2.text(ox + 0.230, oy + 0.018, "$\\mathbf{v}_{\\mathrm{fault}}$", fontsize=8.0, color="#BE123C", fontweight="bold", va="bottom", ha="right", zorder=7)
    ax2.annotate("", xy=(ox - 0.115, oy - 0.082), xytext=(ox, oy),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.42", color="#D97706", lw=2.2), zorder=6)
    ax2.text(ox - 0.125, oy - 0.050, "$\\mathbf{v}_{\\mathrm{PC1}}$", fontsize=8.0, color="#B45309", fontweight="bold", va="bottom", ha="left", zorder=7)
    sq = 0.030
    ax2.plot([ox, ox + sq, ox + sq], [oy + sq, oy + sq, oy], color="#64748B", linewidth=1.0, zorder=5)
    ax2.text(0.750, 0.080, "Near-orthogonal directions", fontsize=7.3, color=INK, fontweight="bold", ha="center", va="center", zorder=6)

    # =====================================================================
    # PANEL 3: THREE-TIER MITIGATION (Sleek Pastel Left-Accent Cards)
    # =====================================================================
    ax3 = fig.add_subplot(gs[0, 2])
    draw_panel_shell(
        ax3,
        bg_color="#FCFDFE", border_color="#DCE4EE",
        pill_bg="#ECFDF5", pill_border="#A7F3D0", pill_text="#065F46",
        title="3. THREE-TIER MITIGATION", accent_dot="#059669"
    )

    tiers = [
        (0.718, "T1", "#EFF6FF", "#3B82F6", "#1D4ED8", "Surface Prompt", "Permissive-Pass (API)", t1_num, t1_lbl),
        (0.542, "T2", "#ECFDF5", "#10B981", "#047857", "Latent EPOS", "Zero-Training Steering", t2_num, t2_lbl),
        (0.366, "T3", "#F5F3FF", "#8B5CF6", "#6D28D9", "Calib-DPO", "Length-Norm Preference", t3_num, t3_lbl),
    ]
    for y_b, code, pill_bg, acc_col, txt_col, title, sub, big_num, big_lbl in tiers:
        ax3.add_patch(FancyBboxPatch(
            (0.045, y_b), 0.91, 0.148,
            boxstyle="round,pad=0.003,rounding_size=0.022",
            facecolor="#FFFFFF", edgecolor="#E2E8F0", linewidth=0.95, zorder=3
        ))
        # Soft pastel pill badge (no dark heavy fill!)
        ax3.add_patch(FancyBboxPatch(
            (0.068, y_b + 0.030), 0.132, 0.088,
            boxstyle="round,pad=0.002,rounding_size=0.016",
            facecolor=pill_bg, edgecolor=acc_col, linewidth=1.0, zorder=4
        ))
        ax3.text(0.134, y_b + 0.074, code, color=txt_col, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=5)
        ax3.text(0.228, y_b + 0.095, title, color=INK, fontsize=8.9, fontweight="bold", ha="left", va="center", zorder=5)
        ax3.text(0.228, y_b + 0.046, sub, color=MUTED, fontsize=7.2, ha="left", va="center", zorder=5)
        ax3.text(0.818, y_b + 0.095, big_num, color=txt_col, fontsize=12.6, fontweight="bold", ha="center", va="center", zorder=5)
        ax3.text(0.818, y_b + 0.044, big_lbl, color=MUTED, fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=5)

    # Bottom light sage resolution chat
    ax3.add_patch(FancyBboxPatch(
        (0.045, 0.040), 0.91, 0.298,
        boxstyle="round,pad=0.003,rounding_size=0.024",
        facecolor="#F0FDF9", edgecolor="#A7F3D0", linewidth=1.0, zorder=2
    ))
    ax3.text(0.50, 0.308, "Calibrated Closure Restored", fontsize=8.3, color="#065F46", fontweight="bold", ha="center", va="center", zorder=4)

    ax3.add_patch(FancyBboxPatch(
        (0.078, 0.168), 0.69, 0.106,
        boxstyle="round,pad=0.003,rounding_size=0.022",
        facecolor="#FFFFFF", edgecolor="#6EE7B7", linewidth=1.0, zorder=4
    ))
    ax3.text(0.423, 0.221, "“Looks clean & accurate—\nready to ship.”", fontsize=8.0, color="#065F46", fontweight="bold", ha="center", va="center", linespacing=1.28, zorder=5)

    ax3.add_patch(Circle((0.858, 0.221), 0.044, facecolor="#A7F3D0", edgecolor="#059669", linewidth=1.1, zorder=5))
    ax3.plot([0.838, 0.853, 0.880], [0.221, 0.205, 0.238], color="#065F46", linewidth=2.2, solid_capstyle="round", zorder=6)

    ax3.add_patch(FancyBboxPatch(
        (0.29, 0.062), 0.625, 0.080,
        boxstyle="round,pad=0.003,rounding_size=0.022",
        facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.95, zorder=4
    ))
    ax3.text(0.602, 0.102, "“Clear & concise—thanks!”", fontsize=8.1, color="#1E3A8A", fontweight="bold", ha="center", va="center", zorder=5)

    # Clean light connecting arrows between panels
    for x_arr in (0.324, 0.688):
        fig.patches.append(FancyBboxPatch((0, 0), 0, 0, alpha=0))
        ax_ov = fig.add_axes([x_arr - 0.012, 0.47, 0.024, 0.06])
        ax_ov.set_xlim(0, 1); ax_ov.set_ylim(0, 1); ax_ov.axis("off")
        ax_ov.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5),
                       arrowprops=dict(arrowstyle="-|>,head_width=0.38,head_length=0.45", color="#94A3B8", lw=2.0))

    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig0_teaser_overview.pdf", dpi=300, facecolor="#FFFFFF")
        fig.savefig(d / "fig0_teaser_overview.png", dpi=260, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved light-toned editorial vector Figure 1 -> fig0_teaser_overview.pdf/.png")


if __name__ == "__main__":
    make_teaser()
