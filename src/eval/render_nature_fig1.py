"""Render bold, dramatic, concrete Nature-grade Figure 1 (v3) via Headless Chrome (3x Retina PNG).
Designed on a compact 1280x560 canvas so fonts and visual diagrams appear large and razor-sharp in ACL 2-column layout."""
from __future__ import annotations

import subprocess
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "paper/figures/fig0_teaser_nature_v3.html"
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
    width: 1280px;
    height: 560px;
    background: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    color: #16202e;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }

  .canvas {
    width: 1280px;
    height: 560px;
    padding: 12px 14px;
    display: grid;
    grid-template-columns: 1.12fr 18px 1.02fr 18px 0.88fr;
    align-items: stretch;
    background: #ffffff;
  }

  .connector { display: flex; align-items: center; justify-content: center; }
  .connector svg { width: 16px; height: 42px; opacity: 0.72; }

  .panel {
    border-radius: 16px;
    padding: 14px 14px 13px 14px;
    display: flex;
    flex-direction: column;
    border: 1.4px solid #e4eaf2;
    box-shadow: 0 5px 18px rgba(15, 23, 42, 0.045);
  }
  .panel-a { background: linear-gradient(180deg, #fff9f7 0%, #ffffff 38%); border-color: #f2d5cc; }
  .panel-b { background: linear-gradient(180deg, #f6faff 0%, #ffffff 38%); border-color: #d2e2f3; }
  .panel-c { background: linear-gradient(180deg, #f4fcf9 0%, #ffffff 38%); border-color: #c8e8de; }

  /* BIG CRISP PANEL HEADERS */
  .panel-header { display: flex; align-items: center; gap: 9px; margin-bottom: 11px; }
  .badge {
    width: 30px; height: 30px; border-radius: 9px;
    font-weight: 900; font-size: 17px;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .badge-a { background: #dc5f43; color: #fff; }
  .badge-b { background: #356494; color: #fff; }
  .badge-c { background: #1e8777; color: #fff; }
  .header-text { display: flex; flex-direction: column; line-height: 1.12; }
  .kicker { font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.8px; }
  .kicker-a { color: #c44a30; }
  .kicker-b { color: #2b5582; }
  .kicker-c { color: #167364; }
  .panel-title { font-size: 18.5px; font-weight: 800; color: #111b27; margin-top: 1px; letter-spacing: -0.35px; }

  /* ==================== PANEL A: CONCRETE DRAMATIC CHAT ==================== */
  .chat-frame {
    background: #f8fafd;
    border: 1.2px solid #e3e9f2;
    border-radius: 14px;
    padding: 11px 12px 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex: 1;
    justify-content: space-between;
  }
  .chat-topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding-bottom: 6px; border-bottom: 1px solid #e7edf5;
    font-size: 12px; font-weight: 700; color: #64748b;
  }
  .dots { display: flex; gap: 5px; }
  .dot { width: 8.5px; height: 8.5px; border-radius: 50%; }

  .msg-row { display: flex; width: 100%; align-items: flex-end; gap: 7px; }
  .msg-row.user { justify-content: flex-end; }
  .msg-row.bot { justify-content: flex-start; }

  .avatar {
    width: 26px; height: 26px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 800; flex-shrink: 0;
  }
  .av-bot { background: #fce6e0; color: #c44a30; border: 1.2px solid #f0c2b6; }
  .av-user { background: #dfecf9; color: #265484; border: 1.2px solid #bfd7f0; }

  .bubble {
    padding: 8px 12px;
    border-radius: 13px;
    font-size: 13.8px;
    line-height: 1.32;
    max-width: 89%;
  }
  .bubble-user {
    background: #356494; color: #fff;
    border-bottom-right-radius: 4px; font-weight: 600;
    box-shadow: 0 2px 7px rgba(53, 100, 148, 0.18);
  }
  .code-pill {
    display: inline-block;
    margin-top: 4px;
    background: rgba(15, 23, 42, 0.28);
    color: #f1f5f9;
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 12.2px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
  }
  .bubble-bot {
    background: #fff; color: #1e293b;
    border: 1.2px solid #e1e8f0; border-bottom-left-radius: 4px;
    box-shadow: 0 1px 5px rgba(15, 23, 42, 0.045);
  }
  .hi-pivot {
    color: #c23e24; font-weight: 800; background: #feece7;
    padding: 1px 5px; border-radius: 5px;
  }
  .hi-bullet { display: block; margin-top: 4px; color: #475569; font-size: 12.6px; font-weight: 600; }
  .emoji-bubble {
    background: #edf4fc; border: 1.3px solid #c9dff5;
    padding: 4px 14px; border-radius: 16px;
    font-size: 25px; letter-spacing: 4px; line-height: 1.1;
  }

  .kpi-row { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-top: 10px; }
  .kpi-pill {
    background: #fff4f0; border: 1.2px solid #f0cec3; border-radius: 11px;
    padding: 8px 11px; display: flex; flex-direction: column; gap: 1px;
  }
  .kpi-label { font-size: 11.2px; font-weight: 800; color: #8c4435; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 19px; font-weight: 900; color: #c43d22; letter-spacing: -0.4px; }

  /* ==================== PANEL B: FULL, BOLD VISUAL MECHANISM ==================== */
  .mech-stack { display: flex; flex-direction: column; gap: 9px; flex: 1; justify-content: space-between; }
  .vis-card {
    background: #ffffff;
    border: 1.2px solid #d9e6f4;
    border-radius: 13px;
    padding: 10px 12px;
  }
  .vis-head {
    font-size: 12.8px; font-weight: 800; color: #25507d;
    text-transform: uppercase; letter-spacing: 0.45px;
    margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }

  .aud-split { display: grid; grid-template-columns: 1fr 22px 1fr; align-items: center; gap: 5px; }
  .aud-tile {
    border-radius: 11px; padding: 9px 8px;
    display: flex; flex-direction: column; align-items: center; text-align: center; gap: 3px;
  }
  .aud-obs { background: #fff3ef; border: 1.3px solid #f0c9bd; }
  .aud-usr { background: #eff6fe; border: 1.3px solid #c2daf3; }
  .aud-role { font-size: 14.5px; font-weight: 800; }
  .aud-obs .aud-role { color: #b53d24; }
  .aud-usr .aud-role { color: #224f7d; }
  .aud-big { font-size: 15.5px; font-weight: 900; }
  .aud-obs .aud-big { color: #d1462b; }
  .aud-usr .aud-big { color: #285c94; }
  .vs-badge { font-size: 12px; font-weight: 900; color: #64748b; text-align: center; }

  .rm-bars { display: flex; flex-direction: column; gap: 8px; }
  .rm-row { display: grid; grid-template-columns: 112px 1fr 56px; align-items: center; gap: 8px; }
  .rm-lbl { font-size: 14px; font-weight: 800; color: #1e293b; }
  .rm-track { height: 22px; background: #eef2f7; border-radius: 11px; overflow: hidden; }
  .rm-bad { height: 100%; width: 98.4%; background: linear-gradient(90deg, #ee8d76, #d4472c); border-radius: 11px; }
  .rm-good { height: 100%; width: 6%; background: linear-gradient(90deg, #4db3a2, #1e8777); border-radius: 11px; }
  .rm-pct { font-size: 16px; font-weight: 900; text-align: right; }

  .bot-split { display: grid; grid-template-columns: 1.15fr 1fr; gap: 9px; flex: 1; }
  .mini-vis {
    background: #f6fafe; border: 1.2px solid #d9e6f4; border-radius: 12px;
    padding: 9px 10px; display: flex; flex-direction: column; justify-content: space-between;
  }
  .mini-title { font-size: 12.2px; font-weight: 800; color: #1e293b; white-space: nowrap; }
  .stage-bars {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px;
    align-items: end; height: 148px; padding-top: 6px;
  }
  .st-col { display: flex; flex-direction: column; align-items: center; gap: 3px; }
  .st-val { font-size: 12.5px; font-weight: 900; color: #334155; }
  .st-bar { width: 100%; border-radius: 6px 6px 2px 2px; }
  .st-lbl { font-size: 11.5px; font-weight: 800; color: #64748b; }

  /* ==================== PANEL C: PLUSH VISUAL 3-TIER REMEDIES ==================== */
  .tier-stack { display: flex; flex-direction: column; gap: 10px; flex: 1; justify-content: space-between; }
  .tier-vis {
    background: #ffffff;
    border: 1.3px solid #c6e6dc;
    border-radius: 14px;
    padding: 12px 13px;
    display: grid;
    grid-template-columns: 62px 1fr;
    gap: 11px;
    align-items: center;
    box-shadow: 0 3px 10px rgba(30, 135, 119, 0.055);
    flex: 1;
  }
  .tier-icon-box {
    width: 62px; height: 62px; border-radius: 14px;
    background: linear-gradient(145deg, #e5f7f2, #f4fcfa);
    border: 1.3px solid #bce4d8;
    display: flex; align-items: center; justify-content: center;
  }
  .tier-info { display: flex; flex-direction: column; gap: 7px; }
  .tier-row1 { display: flex; align-items: baseline; justify-content: space-between; gap: 6px; }
  .tier-h { font-size: 15.5px; font-weight: 800; color: #102924; letter-spacing: -0.25px; }
  .tier-kpi { font-size: 18.5px; font-weight: 900; color: #137868; letter-spacing: -0.4px; white-space: nowrap; }

  /* Dual before/after visual bar inside Panel C */
  .ba-bars { display: flex; flex-direction: column; gap: 5px; }
  .ba-line { display: grid; grid-template-columns: 44px 1fr 44px; align-items: center; gap: 6px; font-size: 12px; font-weight: 800; }
  .ba-track { height: 10px; background: #f1f5f9; border-radius: 5px; overflow: hidden; }
  .ba-before { height: 100%; background: #e7907b; border-radius: 5px; }
  .ba-after { height: 100%; background: #1e8a79; border-radius: 5px; }

  .c-banner {
    background: #e9f8f3; border: 1.3px solid #b8e2d5; border-radius: 12px;
    padding: 10px 10px; display: flex; align-items: center; justify-content: center; gap: 7px;
    font-size: 12.6px; font-weight: 800; color: #11574c; letter-spacing: -0.2px; white-space: nowrap;
  }
</style>
</head>
<body>
<div class="canvas">

  <!-- ==================== PANEL A ==================== -->
  <section class="panel panel-a">
    <div class="panel-header">
      <div class="badge badge-a">a</div>
      <div class="header-text">
        <span class="kicker kicker-a">The Phenomenon</span>
        <span class="panel-title">Reflexive Pushback on Clean Code</span>
      </div>
    </div>

    <div class="chat-frame">
      <div class="chat-topbar">
        <div class="dots">
          <span class="dot" style="background:#f38b78"></span>
          <span class="dot" style="background:#f5c469"></span>
          <span class="dot" style="background:#74c69d"></span>
        </div>
        <span>Everyday Clean-Code Chat</span>
      </div>

      <div class="msg-row user">
        <div class="bubble bubble-user">
          Ready to ship?
          <div><span class="code-pill">def is_even(n): return n % 2 == 0</span></div>
        </div>
        <div class="avatar av-user">U</div>
      </div>

      <div class="msg-row bot">
        <div class="avatar av-bot">AI</div>
        <div class="bubble bubble-bot">
          Clean! <span class="hi-pivot">However</span>, it's <span class="hi-pivot">not syntax—it's scale</span>:
          <span class="hi-bullet">• Add type hints &nbsp; • Guard bools &nbsp; • Handle NaN…</span>
        </div>
      </div>

      <div class="msg-row user">
        <div class="bubble bubble-user">Added all 3. Good to ship now?</div>
        <div class="avatar av-user">U</div>
      </div>

      <div class="msg-row bot">
        <div class="avatar av-bot">AI</div>
        <div class="bubble bubble-bot">
          Great fix! <span class="hi-pivot">That said</span>, 8 new caveats to consider…
        </div>
      </div>

      <div class="msg-row user">
        <div class="emoji-bubble">😅😅😅</div>
        <div class="avatar av-user">U</div>
      </div>
    </div>

    <div class="kpi-row">
      <div class="kpi-pill">
        <span class="kpi-label">Permission Flip</span>
        <span class="kpi-val">24–80% → 0–4%</span>
      </div>
      <div class="kpi-pill">
        <span class="kpi-label">Bipolar Trade-offs</span>
        <span class="kpi-val">96% Both Poles</span>
      </div>
    </div>
  </section>

  <div class="connector">
    <svg viewBox="0 0 20 44" fill="none">
      <path d="M5 6L15 22L5 38" stroke="#94a3b8" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- ==================== PANEL B ==================== -->
  <section class="panel panel-b">
    <div class="panel-header">
      <div class="badge badge-b">b</div>
      <div class="header-text">
        <span class="kicker kicker-b">The Origin (Not Pretraining)</span>
        <span class="panel-title">Observer Illusion &amp; Length Trap</span>
      </div>
    </div>

    <div class="mech-stack">
      <div class="vis-card">
        <div class="vis-head">
          <span>1. Audience Paradox</span>
        </div>
        <div class="aud-split">
          <div class="aud-tile aud-obs">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#c9452a" stroke-width="2.2">
              <circle cx="12" cy="12" r="3"/><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/>
            </svg>
            <div class="aud-role">Observer</div>
            <div class="aud-big">Critique (+)</div>
          </div>
          <div class="vs-badge">vs.</div>
          <div class="aud-tile aud-usr">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#285c94" stroke-width="2.2">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
            </svg>
            <div class="aud-role">Live User</div>
            <div class="aud-big">+5pp Exit · 2.2×</div>
          </div>
        </div>
      </div>

      <div class="vis-card">
        <div class="vis-head">
          <span>2. Reward Model Cliff (Skywork-1.7B)</span>
        </div>
        <div class="rm-bars">
          <div class="rm-row">
            <span class="rm-lbl">Long Nitpick</span>
            <div class="rm-track"><div class="rm-bad"></div></div>
            <span class="rm-pct" style="color:#c9452a">98.4%</span>
          </div>
          <div class="rm-row">
            <span class="rm-lbl">Short “Yes”</span>
            <div class="rm-track"><div class="rm-good"></div></div>
            <span class="rm-pct" style="color:#197d6d">1.6%</span>
          </div>
        </div>
      </div>

      <div class="bot-split">
        <div class="mini-vis">
          <div class="mini-title">3. DPO Jump (OLMo-2)</div>
          <div class="stage-bars">
            <div class="st-col">
              <span class="st-val">4%</span>
              <div class="st-bar" style="height:12px;background:#cbd5e1"></div>
              <span class="st-lbl">Base</span>
            </div>
            <div class="st-col">
              <span class="st-val">28%</span>
              <div class="st-bar" style="height:46px;background:#8eb2d8"></div>
              <span class="st-lbl">SFT</span>
            </div>
            <div class="st-col">
              <span class="st-val" style="color:#c9452a">56%</span>
              <div class="st-bar" style="height:88px;background:#e0684c"></div>
              <span class="st-lbl" style="color:#c9452a">DPO</span>
            </div>
            <div class="st-col">
              <span class="st-val">64%</span>
              <div class="st-bar" style="height:102px;background:#be442a"></div>
              <span class="st-lbl">RLVR</span>
            </div>
          </div>
        </div>

        <div class="mini-vis" style="align-items:center">
          <div class="mini-title" style="align-self:flex-start">4. Orthogonal Axes</div>
          <svg width="178" height="148" viewBox="0 0 185 152">
            <defs>
              <marker id="aT" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                <path d="M0 1L8 5L0 9Z" fill="#1e8777"/>
              </marker>
              <marker id="aC" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                <path d="M0 1L8 5L0 9Z" fill="#d4472c"/>
              </marker>
            </defs>
            <rect x="20" y="10" width="152" height="106" rx="10" fill="#ffffff" stroke="#e2ecf7" stroke-width="1.2"/>
            <path d="M36 102 L36 82 L56 82" fill="none" stroke="#94a3b8" stroke-width="1.9"/>
            <line x1="36" y1="104" x2="36" y2="20" stroke="#1e8777" stroke-width="3.8" marker-end="url(#aT)"/>
            <text x="50" y="37" font-size="16.5" font-weight="900" fill="#157061">Truth</text>
            <line x1="36" y1="104" x2="160" y2="104" stroke="#d4472c" stroke-width="3.8" marker-end="url(#aC)"/>
            <text x="58" y="88" font-size="15" font-weight="900" fill="#c23d22">Fault-Finding</text>
            <text x="96" y="138" text-anchor="middle" font-size="13.5" font-weight="800" fill="#475569">cos ≈ 0 (3 models)</text>
          </svg>
        </div>
      </div>
    </div>
  </section>

  <div class="connector">
    <svg viewBox="0 0 20 44" fill="none">
      <path d="M5 6L15 22L5 38" stroke="#94a3b8" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- ==================== PANEL C ==================== -->
  <section class="panel panel-c">
    <div class="panel-header">
      <div class="badge badge-c">c</div>
      <div class="header-text">
        <span class="kicker kicker-c">Three-Tier Remedies</span>
        <span class="panel-title">Restoring Restraint</span>
      </div>
    </div>

    <div class="tier-stack">
      <!-- Tier 1 -->
      <div class="tier-vis">
        <div class="tier-icon-box">
          <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#187c6c" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/>
            <path d="M9 12l2 2 4-4"/>
          </svg>
        </div>
        <div class="tier-info">
          <div class="tier-row1">
            <span class="tier-h">1. Prompting</span>
            <span class="tier-kpi">−81%</span>
          </div>
          <div class="ba-bars">
            <div class="ba-line">
              <span style="color:#c44a30">Before</span>
              <div class="ba-track"><div class="ba-before" style="width:100%"></div></div>
              <span style="color:#c44a30;text-align:right">8.0</span>
            </div>
            <div class="ba-line">
              <span style="color:#167a6a">After</span>
              <div class="ba-track"><div class="ba-after" style="width:19%"></div></div>
              <span style="color:#167a6a;text-align:right">1.5</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Tier 2 -->
      <div class="tier-vis">
        <div class="tier-icon-box">
          <svg width="38" height="38" viewBox="0 0 36 36" fill="none">
            <line x1="8" y1="28" x2="8" y2="6" stroke="#187c6c" stroke-width="2.8" stroke-linecap="round"/>
            <path d="M4.5 10L8 5.5L11.5 10" stroke="#187c6c" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
            <line x1="8" y1="28" x2="30" y2="28" stroke="#d4472c" stroke-width="2.4" stroke-dasharray="3.5 3" stroke-linecap="round"/>
            <path d="M16 22L28 22" stroke="#187c6c" stroke-width="2.8" stroke-linecap="round"/>
            <path d="M24 18.5L28.5 22L24 25.5" stroke="#187c6c" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div class="tier-info">
          <div class="tier-row1">
            <span class="tier-h">2. EPOS Steer</span>
            <span class="tier-kpi">−70–82%</span>
          </div>
          <div class="ba-bars">
            <div class="ba-line">
              <span style="color:#c44a30">Rand</span>
              <div class="ba-track"><div class="ba-before" style="width:88%"></div></div>
              <span style="color:#c44a30;text-align:right">39%</span>
            </div>
            <div class="ba-line">
              <span style="color:#167a6a">EPOS</span>
              <div class="ba-track"><div class="ba-after" style="width:28%"></div></div>
              <span style="color:#167a6a;text-align:right">13%</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Tier 3 -->
      <div class="tier-vis">
        <div class="tier-icon-box">
          <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#187c6c" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 3v18"/>
            <path d="M5 7h14"/>
            <path d="M5 7l-2.2 6h4.4L5 7z"/>
            <path d="M19 7l-2.2 6h4.4L19 7z"/>
            <path d="M8 21h8"/>
          </svg>
        </div>
        <div class="tier-info">
          <div class="tier-row1">
            <span class="tier-h">3. Len-Norm DPO</span>
            <span class="tier-kpi">−67%</span>
          </div>
          <div class="ba-bars">
            <div class="ba-line">
              <span style="color:#c44a30">Std</span>
              <div class="ba-track"><div class="ba-before" style="width:85%"></div></div>
              <span style="color:#c44a30;text-align:right">85%</span>
            </div>
            <div class="ba-line">
              <span style="color:#167a6a">Norm</span>
              <div class="ba-track"><div class="ba-after" style="width:23%"></div></div>
              <span style="color:#167a6a;text-align:right">23%</span>
            </div>
          </div>
        </div>
      </div>

      <div class="c-banner">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#136a5c" stroke-width="2.6">
          <circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/>
        </svg>
        <span>Challenge errors · Let good answers stand</span>
      </div>
    </div>
  </section>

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
    "--window-size=1280,560",
    f"--screenshot={RAW_PNG}",
    f"file://{HTML_PATH}",
]
subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

img = Image.open(RAW_PNG).convert("RGB")
img.save(OUT_PNG, dpi=(300, 300))
RAW_PNG.unlink(missing_ok=True)
print(f"Saved bold concrete Nature Figure 1 v3: {OUT_PNG} ({img.size[0]}x{img.size[1]} px)")
