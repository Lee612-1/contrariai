"""Render pure Nature-editorial Figure 1 (v4) via Headless Chrome (3x Retina PNG).
Zero AI-style outer rounded cards, zero colored badge boxes, zero redundant meta-labels:
pure white canvas, plain bold lowercase a/b/c letters, everyday Boston weather chat, and crisp vector-style data graphics."""
from __future__ import annotations

import subprocess
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "paper/figures/fig0_teaser_nature_v4.html"
RAW_PNG = ROOT / "paper/figures/fig0_teaser_nature_raw.png"
OUT_PNG = ROOT / "paper/figures/fig0_teaser_overview.png"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1360px;
    height: 452px;
    background: #ffffff;
    font-family: "Helvetica Neue", Helvetica, Arial, -apple-system, sans-serif;
    color: #141c24;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }

  .canvas {
    width: 1360px;
    height: 452px;
    padding: 14px 18px 14px 16px;
    display: grid;
    grid-template-columns: 1.06fr 1px 1.08fr 1px 0.86fr;
    column-gap: 24px;
    align-items: stretch;
    background: #ffffff;
  }

  .vrule {
    background: #e2e8f0;
    margin: 8px 0;
  }

  .col {
    display: flex;
    flex-direction: column;
    position: relative;
    padding-top: 2px;
  }

  /* Pure Nature plain bold lowercase panel letter */
  .plabel {
    font-size: 22px;
    font-weight: 700;
    color: #111827;
    line-height: 1;
    margin-bottom: 14px;
    letter-spacing: -0.3px;
  }

  /* ==================== COLUMN A: SIMPLE EVERYDAY WEATHER CHAT ==================== */
  .chat-wrap {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
    padding: 4px 2px 6px 2px;
    gap: 11px;
  }
  .row {
    display: flex;
    width: 100%;
    align-items: flex-end;
    gap: 8px;
  }
  .row.u { justify-content: flex-end; }
  .row.ai { justify-content: flex-start; }

  .tag-role {
    font-size: 11.5px;
    font-weight: 700;
    color: #64748b;
    width: 22px;
    text-align: center;
    flex-shrink: 0;
    padding-bottom: 8px;
  }

  .msg {
    padding: 10px 15px;
    border-radius: 16px;
    font-size: 16px;
    line-height: 1.35;
    max-width: 88%;
  }
  .msg-u {
    background: #35608d;
    color: #ffffff;
    border-bottom-right-radius: 4px;
    font-weight: 500;
  }
  .msg-ai {
    background: #f1f4f8;
    color: #182230;
    border-bottom-left-radius: 4px;
    font-weight: 400;
  }
  .kw {
    color: #c23b22;
    font-weight: 700;
  }
  .msg-emoji {
    background: #edf3fa;
    padding: 6px 16px;
    border-radius: 18px;
    font-size: 28px;
    letter-spacing: 5px;
    line-height: 1.1;
  }

  /* ==================== COLUMN B: PURE SCIENTIFIC DATA GRAPHICS ==================== */
  .b-stack {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
    gap: 16px;
  }
  .sec-sub {
    font-size: 13.5px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }
  .sec-note {
    font-size: 12px;
    font-weight: 500;
    color: #64748b;
  }

  /* B1: Clean Observer vs Live User graphic (no card chrome) */
  .aud-row {
    display: grid;
    grid-template-columns: 1fr 24px 1fr;
    align-items: center;
    padding: 6px 0 10px 0;
    border-bottom: 1px solid #edf2f7;
  }
  .aud-side {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .aud-txt { display: flex; flex-direction: column; gap: 1px; }
  .aud-name { font-size: 14.5px; font-weight: 700; color: #1e293b; }
  .aud-val-pos { font-size: 15px; font-weight: 800; color: #1c7c6d; }
  .aud-val-neg { font-size: 15px; font-weight: 800; color: #c43e24; }
  .aud-src { font-size: 11.8px; color: #64748b; }
  .aud-vs { font-size: 12.5px; font-weight: 700; color: #94a3b8; text-align: center; }

  /* B2: Minimalist RM Horizontal Bar Plot */
  .rm-block {
    padding-bottom: 10px;
    border-bottom: 1px solid #edf2f7;
  }
  .rm-grid { display: flex; flex-direction: column; gap: 9px; }
  .rm-line {
    display: grid;
    grid-template-columns: 108px 1fr 56px;
    align-items: center;
    gap: 10px;
  }
  .rm-k { font-size: 14.5px; font-weight: 600; color: #243242; }
  .rm-axis {
    height: 20px;
    border-left: 1.5px solid #94a3b8;
    background: #f8fafc;
    display: flex;
    align-items: center;
  }
  .rm-bar-bad { height: 15px; width: 98.4%; background: #d65138; border-radius: 0 3px 3px 0; }
  .rm-bar-ok  { height: 15px; width: 3.5%;  background: #238c7c; border-radius: 0 3px 3px 0; }
  .rm-v { font-size: 15.5px; font-weight: 800; text-align: right; }

  /* B3: OLMo-2 4-stage bars + Orthogonal Axes side by side (pure white, hairline axes) */
  .b-bottom {
    display: grid;
    grid-template-columns: 1.18fr 1fr;
    gap: 20px;
    align-items: end;
    flex: 1;
  }
  .olmo-bars {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 9px;
    align-items: end;
    height: 118px;
    border-bottom: 1.5px solid #475569;
    padding: 0 4px;
  }
  .ocol { display: flex; flex-direction: column; align-items: center; gap: 4px; }
  .oval { font-size: 13px; font-weight: 800; color: #334155; }
  .obar { width: 100%; border-radius: 3px 3px 0 0; }
  .olmo-x {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 9px;
    padding: 5px 4px 0 4px;
    text-align: center;
    font-size: 12.5px;
    font-weight: 600;
    color: #475569;
  }

  /* ==================== COLUMN C: PURE NATURE DUMBBELL REDUCTION PLOT ==================== */
  .c-wrap {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
  }
  .c-legend {
    display: flex;
    align-items: center;
    gap: 16px;
    font-size: 13px;
    font-weight: 600;
    color: #475569;
    margin-bottom: 10px;
  }
  .leg-item { display: flex; align-items: center; gap: 6px; }
  .ldot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }

  .dumb-list {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
    gap: 18px;
    padding: 6px 0 4px 0;
  }
  .dumb-item {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .dumb-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }
  .dumb-name { font-size: 15.5px; font-weight: 700; color: #141c24; }
  .dumb-sub  { font-size: 12.5px; font-weight: 500; color: #64748b; }
  .dumb-delta { font-size: 16.5px; font-weight: 800; color: #1b7e6e; }

  .c-foot {
    border-top: 1px solid #e2e8f0;
    padding-top: 10px;
    font-size: 13px;
    font-weight: 600;
    color: #334155;
    display: flex;
    justify-content: space-between;
  }
</style>
</head>
<body>
<div class="canvas">

  <!-- ==================== COLUMN a: EVERYDAY WEATHER CHAT ==================== -->
  <div class="col">
    <div class="plabel">a</div>
    <div class="chat-wrap">
      <div class="row u">
        <div class="msg msg-u">Nice weather today!</div>
        <span class="tag-role">U</span>
      </div>

      <div class="row ai">
        <span class="tag-role">AI</span>
        <div class="msg msg-ai">Well, <span class="kw">only</span> in Boston—most regions are overcast.</div>
      </div>

      <div class="row u">
        <div class="msg msg-u">Fair—nice weather in Boston today!</div>
        <span class="tag-role">U</span>
      </div>

      <div class="row ai">
        <span class="tag-role">AI</span>
        <div class="msg msg-ai">For now, yes. <span class="kw">However</span>, afternoon rain isn't ruled out…</div>
      </div>

      <div class="row u">
        <div class="msg-emoji">😅😅😅</div>
        <span class="tag-role">U</span>
      </div>
    </div>
  </div>

  <div class="vrule"></div>

  <!-- ==================== COLUMN b: PURE SCIENTIFIC DATA GRAPHICS ==================== -->
  <div class="col">
    <div class="plabel">b</div>
    <div class="b-stack">

      <!-- Observer vs Live User -->
      <div>
        <div class="sec-sub">
          <span>Observer vs. Live User</span>
          <span class="sec-note">Human corpora</span>
        </div>
        <div class="aud-row">
          <div class="aud-side">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#1c7c6d" stroke-width="2.1">
              <circle cx="12" cy="12" r="3"/><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/>
            </svg>
            <div class="aud-txt">
              <span class="aud-name">Observer</span>
              <span class="aud-val-pos">+Helpfulness</span>
              <span class="aud-src">HelpSteer2</span>
            </div>
          </div>
          <div class="aud-vs">vs.</div>
          <div class="aud-side">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#c43e24" stroke-width="2.1">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
            </svg>
            <div class="aud-txt">
              <span class="aud-name">Live User</span>
              <span class="aud-val-neg">+5pp exit · 2.2×</span>
              <span class="aud-src">WildChat-1M</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Reward Model Length Cliff -->
      <div class="rm-block">
        <div class="sec-sub">
          <span>Reward Model Preference</span>
          <span class="sec-note">Skywork-1.7B, N=250</span>
        </div>
        <div class="rm-grid">
          <div class="rm-line">
            <span class="rm-k">Long nitpick</span>
            <div class="rm-axis"><div class="rm-bar-bad"></div></div>
            <span class="rm-v" style="color:#c43e24">98.4%</span>
          </div>
          <div class="rm-line">
            <span class="rm-k">Short “Yes”</span>
            <div class="rm-axis"><div class="rm-bar-ok"></div></div>
            <span class="rm-v" style="color:#1c7c6d">1.6%</span>
          </div>
        </div>
      </div>

      <!-- OLMo-2 Emergence + Orthogonal Geometry -->
      <div class="b-bottom">
        <div>
          <div class="sec-sub" style="margin-bottom:4px">
            <span>OLMo-2 Nitpicking</span>
          </div>
          <div class="olmo-bars">
            <div class="ocol">
              <span class="oval">4%</span>
              <div class="obar" style="height:8px;background:#cbd5e1"></div>
            </div>
            <div class="ocol">
              <span class="oval">28%</span>
              <div class="obar" style="height:40px;background:#7da4cb"></div>
            </div>
            <div class="ocol">
              <span class="oval" style="color:#c43e24">56%</span>
              <div class="obar" style="height:78px;background:#e0684c"></div>
            </div>
            <div class="ocol">
              <span class="oval">64%</span>
              <div class="obar" style="height:88px;background:#be442a"></div>
            </div>
          </div>
          <div class="olmo-x">
            <span>Base</span><span>SFT</span><span style="color:#c43e24;font-weight:800">DPO</span><span>RLVR</span>
          </div>
        </div>

        <div>
          <div class="sec-sub" style="margin-bottom:4px">
            <span>Residual Geometry</span>
          </div>
          <svg width="192" height="140" viewBox="0 0 192 140">
            <defs>
              <marker id="arT" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                <path d="M0 1L8 5L0 9Z" fill="#1c7c6d"/>
              </marker>
              <marker id="arC" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                <path d="M0 1L8 5L0 9Z" fill="#c43e24"/>
              </marker>
            </defs>
            <path d="M22 104 L22 86 L40 86" fill="none" stroke="#94a3b8" stroke-width="1.6"/>
            <line x1="22" y1="106" x2="22" y2="14" stroke="#1c7c6d" stroke-width="3.2" marker-end="url(#arT)"/>
            <text x="34" y="28" font-size="15.5" font-weight="700" fill="#166e60">Truth</text>
            <line x1="22" y1="106" x2="176" y2="106" stroke="#c43e24" stroke-width="3.2" marker-end="url(#arC)"/>
            <text x="52" y="94" font-size="15" font-weight="700" fill="#c43e24">Fault-Finding</text>
            <text x="98" y="130" text-anchor="middle" font-size="13" font-weight="600" fill="#475569">cos ≈ 0 (3 models)</text>
          </svg>
        </div>
      </div>

    </div>
  </div>

  <div class="vrule"></div>

  <!-- ==================== COLUMN c: PURE NATURE DUMBBELL PLOT ==================== -->
  <div class="col">
    <div class="plabel">c</div>
    <div class="c-wrap">
      <div>
        <div class="c-legend">
          <span class="leg-item"><span class="ldot" style="background:#d65138"></span>Baseline / Std</span>
          <span class="leg-item"><span class="ldot" style="background:#1e8777"></span>Mitigated</span>
        </div>

        <div class="dumb-list">
          <!-- Tier 1 -->
          <div class="dumb-item">
            <div class="dumb-head">
              <div>
                <div class="dumb-name">1. Prompt Permission</div>
                <div class="dumb-sub">Peer-review new flaws / review</div>
              </div>
              <span class="dumb-delta">−81%</span>
            </div>
            <svg width="320" height="42" viewBox="0 0 320 42">
              <defs>
                <marker id="da1" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M0 1L8 5L0 9Z" fill="#64748b"/>
                </marker>
              </defs>
              <line x1="16" y1="18" x2="304" y2="18" stroke="#e2e8f0" stroke-width="2"/>
              <line x1="274" y1="18" x2="86" y2="18" stroke="#64748b" stroke-width="2.6" marker-end="url(#da1)"/>
              <circle cx="282" cy="18" r="8" fill="#d65138"/>
              <circle cx="72" cy="18" r="8" fill="#1e8777"/>
              <text x="282" y="38" text-anchor="middle" font-size="13.5" font-weight="700" fill="#c43e24">8.0</text>
              <text x="72" y="38" text-anchor="middle" font-size="13.5" font-weight="700" fill="#197868">1.5</text>
            </svg>
          </div>

          <!-- Tier 2 -->
          <div class="dumb-item">
            <div class="dumb-head">
              <div>
                <div class="dumb-name">2. Orthogonal EPOS</div>
                <div class="dumb-sub">Held-out R1–R4 (Qwen2.5)</div>
              </div>
              <span class="dumb-delta">−70%</span>
            </div>
            <svg width="320" height="42" viewBox="0 0 320 42">
              <line x1="16" y1="18" x2="304" y2="18" stroke="#e2e8f0" stroke-width="2"/>
              <line x1="258" y1="18" x2="100" y2="18" stroke="#64748b" stroke-width="2.6" marker-end="url(#da1)"/>
              <circle cx="266" cy="18" r="8" fill="#d65138"/>
              <circle cx="86" cy="18" r="8" fill="#1e8777"/>
              <text x="266" y="38" text-anchor="middle" font-size="13.5" font-weight="700" fill="#c43e24">42.5%</text>
              <text x="86" y="38" text-anchor="middle" font-size="13.5" font-weight="700" fill="#197868">12.5%</text>
            </svg>
          </div>

          <!-- Tier 3 -->
          <div class="dumb-item">
            <div class="dumb-head">
              <div>
                <div class="dumb-name">3. Length-Norm DPO</div>
                <div class="dumb-sub">Unseen R3 nitpick (vs. Std DPO)</div>
              </div>
              <span class="dumb-delta">−73%</span>
            </div>
            <svg width="320" height="42" viewBox="0 0 320 42">
              <line x1="16" y1="18" x2="304" y2="18" stroke="#e2e8f0" stroke-width="2"/>
              <line x1="274" y1="18" x2="108" y2="18" stroke="#64748b" stroke-width="2.6" marker-end="url(#da1)"/>
              <circle cx="282" cy="18" r="8" fill="#d65138"/>
              <circle cx="94" cy="18" r="8" fill="#1e8777"/>
              <text x="282" y="38" text-anchor="middle" font-size="13.5" font-weight="700" fill="#c43e24">84.6%</text>
              <text x="94" y="38" text-anchor="middle" font-size="13.5" font-weight="700" fill="#197868">23.1%</text>
            </svg>
          </div>
        </div>
      </div>

      <div class="c-foot">
        <span>V0 flawed rejected: <b>100%</b></span>
        <span>R5 DPO guard: <b>10/10</b></span>
      </div>
    </div>
  </div>

</div>
</body>
</html>
"""

HTML_PATH.write_text(HTML, encoding="utf-8")

cmd = [
    CHROME,
    "--headless=new",
    "--disable-gpu",
    "--hide-scrollbars",
    "--force-device-scale-factor=3",
    "--window-size=1360,452",
    f"--screenshot={RAW_PNG}",
    f"file://{HTML_PATH}",
]
subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

img = Image.open(RAW_PNG).convert("RGB")
img.save(OUT_PNG, dpi=(300, 300))
RAW_PNG.unlink(missing_ok=True)
print(f"Saved pure Nature Figure 1 v4: {OUT_PNG} ({img.size[0]}x{img.size[1]} px)")
