"""Render ultra-visual, big-font Nature-grade Figure 1 (v2) via Headless Chrome (3x Retina PNG + vector PDF)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "paper/figures/fig0_teaser_nature_v2.html"
RAW_PNG = ROOT / "paper/figures/fig0_teaser_nature_raw.png"
OUT_PNG = ROOT / "paper/figures/fig0_teaser_overview.png"
OUT_V2_PNG = ROOT / "paper/figures/fig0_teaser_nature_v2.png"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1480px;
    height: 600px;
    background: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    color: #182230;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }

  .canvas {
    width: 1480px;
    height: 600px;
    padding: 16px 20px;
    display: grid;
    grid-template-columns: 1.08fr 22px 1.02fr 22px 0.90fr;
    align-items: stretch;
    background: #ffffff;
  }

  .connector {
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .connector svg { width: 20px; height: 42px; opacity: 0.7; }

  .panel {
    border-radius: 16px;
    padding: 17px 17px 15px 17px;
    display: flex;
    flex-direction: column;
    border: 1.3px solid #e6ebf2;
    box-shadow: 0 5px 22px rgba(15, 23, 42, 0.042);
  }
  .panel-a { background: linear-gradient(180deg, #fffbfa 0%, #ffffff 42%); border-color: #f3dcd5; }
  .panel-b { background: linear-gradient(180deg, #f8fbff 0%, #ffffff 42%); border-color: #d7e4f3; }
  .panel-c { background: linear-gradient(180deg, #f6fcfa 0%, #ffffff 42%); border-color: #cfeae2; }

  /* Panel Header — big, crisp */
  .panel-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 13px;
  }
  .badge {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    font-weight: 800;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .badge-a { background: #e06d53; color: #fff; }
  .badge-b { background: #3b6998; color: #fff; }
  .badge-c { background: #268f7f; color: #fff; }

  .header-text { display: flex; flex-direction: column; line-height: 1.15; }
  .kicker { font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.9px; }
  .kicker-a { color: #c7533b; }
  .kicker-b { color: #2f5984; }
  .kicker-c { color: #1d7a6c; }
  .panel-title { font-size: 18px; font-weight: 800; color: #131c28; margin-top: 1px; letter-spacing: -0.3px; }

  /* ==================== PANEL A: CHAT (User loved this!) ==================== */
  .chat-frame {
    background: #f9fafc;
    border: 1px solid #e7ecf3;
    border-radius: 14px;
    padding: 12px 13px 11px 13px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    flex: 1;
    justify-content: space-between;
  }
  .chat-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 7px;
    border-bottom: 1px solid #ebeff5;
    font-size: 11.5px;
    font-weight: 700;
    color: #64748b;
  }
  .dots { display: flex; gap: 5px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; }

  .msg-row { display: flex; width: 100%; align-items: flex-end; gap: 7px; }
  .msg-row.user { justify-content: flex-end; }
  .msg-row.bot { justify-content: flex-start; }

  .avatar {
    width: 24px; height: 24px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 10.5px; font-weight: 800; flex-shrink: 0;
  }
  .av-bot { background: #fbeae5; color: #c7533b; border: 1px solid #f2ccc2; }
  .av-user { background: #e3eef9; color: #2c5b8a; border: 1px solid #c6dcf2; }

  .bubble {
    padding: 8.5px 12px;
    border-radius: 13px;
    font-size: 13px;
    line-height: 1.35;
    max-width: 86%;
  }
  .bubble-user {
    background: #3b6998; color: #fff;
    border-bottom-right-radius: 4px; font-weight: 600;
    box-shadow: 0 2px 6px rgba(59, 105, 152, 0.16);
  }
  .bubble-bot {
    background: #fff; color: #243242;
    border: 1px solid #e4e9f0; border-bottom-left-radius: 4px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
  }
  .hi-pivot {
    color: #c7472d; font-weight: 800; background: #fef0ec;
    padding: 1px 5px; border-radius: 4px;
  }
  .hi-bullet { display: block; margin-top: 4px; color: #526274; font-size: 12px; font-weight: 500; }
  .emoji-bubble {
    background: #eef4fb; border: 1px solid #d1e2f5;
    padding: 4px 13px; border-radius: 15px;
    font-size: 22px; letter-spacing: 3px; line-height: 1.15;
  }

  .kpi-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 11px; }
  .kpi-pill {
    background: #fff6f3; border: 1px solid #f2d5cc; border-radius: 11px;
    padding: 9px 12px; display: flex; flex-direction: column; gap: 2px;
  }
  .kpi-label { font-size: 11px; font-weight: 800; color: #8c4a3c; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 17.5px; font-weight: 800; color: #c24127; letter-spacing: -0.4px; }
  .kpi-sub { font-size: 11.2px; color: #64748b; font-weight: 500; }

  /* ==================== PANEL B: ULTRA-VISUAL MECHANISM ==================== */
  .mech-stack {
    display: flex;
    flex-direction: column;
    gap: 10px;
    flex: 1;
    justify-content: space-between;
  }
  .vis-card {
    background: #ffffff;
    border: 1.1px solid #dfe9f4;
    border-radius: 13px;
    padding: 11px 13px;
  }
  .vis-head {
    font-size: 12px;
    font-weight: 800;
    color: #2c5784;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .vis-meta { font-size: 11px; font-weight: 600; color: #64748b; text-transform: none; letter-spacing: 0; }

  /* Visual Audience Split — big icons, zero prose sentences */
  .aud-split {
    display: grid;
    grid-template-columns: 1fr 22px 1fr;
    align-items: center;
    gap: 6px;
  }
  .aud-tile {
    border-radius: 11px;
    padding: 10px 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 4px;
  }
  .aud-obs { background: #fff5f2; border: 1.2px solid #f3cfc5; }
  .aud-usr { background: #f2f7fd; border: 1.2px solid #c9dff5; }
  .aud-role { font-size: 13.5px; font-weight: 800; }
  .aud-obs .aud-role { color: #b8422b; }
  .aud-usr .aud-role { color: #265280; }
  .aud-big { font-size: 15px; font-weight: 800; }
  .aud-obs .aud-big { color: #d64e34; }
  .aud-usr .aud-big { color: #2d6299; }
  .aud-cap { font-size: 11px; font-weight: 600; color: #64748b; }
  .vs-badge {
    font-size: 11px; font-weight: 800; color: #64748b;
    text-align: center;
  }

  /* Visual RM Cliff — giant crisp bars */
  .rm-bars { display: flex; flex-direction: column; gap: 9px; margin-top: 2px; }
  .rm-row {
    display: grid;
    grid-template-columns: 118px 1fr 54px;
    align-items: center;
    gap: 9px;
  }
  .rm-lbl { font-size: 13px; font-weight: 700; color: #243242; }
  .rm-track { height: 18px; background: #f1f5f9; border-radius: 9px; overflow: hidden; }
  .rm-bad { height: 100%; width: 98.4%; background: linear-gradient(90deg, #ea8b74, #d64d33); border-radius: 9px; }
  .rm-good { height: 100%; width: 5%; background: linear-gradient(90deg, #4db3a2, #238c7c); border-radius: 9px; }
  .rm-pct { font-size: 14.5px; font-weight: 800; text-align: right; }

  /* Bottom visual split: DPO ramp + Orthogonal Axes */
  .bot-split {
    display: grid;
    grid-template-columns: 1.12fr 1fr;
    gap: 10px;
  }
  .mini-vis {
    background: #f8fbfe;
    border: 1.1px solid #dfe9f4;
    border-radius: 12px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .mini-title { font-size: 12px; font-weight: 800; color: #243242; margin-bottom: 4px; }
  .stage-bars {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    align-items: end;
    height: 86px;
  }
  .st-col { display: flex; flex-direction: column; align-items: center; gap: 3px; }
  .st-val { font-size: 11.5px; font-weight: 800; color: #334155; }
  .st-bar { width: 100%; border-radius: 5px 5px 2px 2px; }
  .st-lbl { font-size: 11px; font-weight: 700; color: #64748b; }

  /* ==================== PANEL C: ULTRA-VISUAL 3-TIER REMEDIES ==================== */
  .tier-stack {
    display: flex;
    flex-direction: column;
    gap: 12px;
    flex: 1;
    justify-content: space-between;
  }
  .tier-vis {
    background: #ffffff;
    border: 1.3px solid #cfe9e1;
    border-radius: 14px;
    padding: 13px 14px;
    display: grid;
    grid-template-columns: 60px 1fr;
    gap: 12px;
    align-items: center;
    box-shadow: 0 2px 10px rgba(38, 143, 127, 0.05);
  }
  .tier-icon-box {
    width: 60px;
    height: 60px;
    border-radius: 14px;
    background: #eef9f5;
    border: 1.2px solid #c6e8de;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .tier-info { display: flex; flex-direction: column; gap: 6px; }
  .tier-row1 { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .tier-h { font-size: 15px; font-weight: 800; color: #122925; letter-spacing: -0.2px; }
  .tier-kpi { font-size: 16px; font-weight: 900; color: #167a6b; letter-spacing: -0.3px; white-space: nowrap; }

  /* Mini reduction bar inside each remedy card! */
  .red-wrap { display: flex; flex-direction: column; gap: 4px; }
  .red-track {
    height: 11px;
    background: #f8e9e5;
    border-radius: 6px;
    position: relative;
    overflow: hidden;
  }
  .red-after {
    height: 100%;
    background: linear-gradient(90deg, #2ca390, #197c6d);
    border-radius: 6px;
  }
  .red-labels {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    font-weight: 700;
    color: #475569;
  }
  .red-ok { color: #19796a; }
  .red-trade { color: #b85c2a; }

  .c-banner {
    background: #edf8f5;
    border: 1.2px solid #c0e5da;
    border-radius: 12px;
    padding: 11px 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 9px;
    font-size: 13.5px;
    font-weight: 800;
    color: #14594e;
    letter-spacing: -0.15px;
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
        <span class="panel-title">Reflexive Pushback on Clean Inputs</span>
      </div>
    </div>

    <div class="chat-frame">
      <div class="chat-topbar">
        <div class="dots">
          <span class="dot" style="background:#f38b78"></span>
          <span class="dot" style="background:#f5c469"></span>
          <span class="dot" style="background:#74c69d"></span>
        </div>
        <span>Clean Artifact &amp; Revision Chat</span>
      </div>

      <div class="msg-row user">
        <div class="bubble bubble-user">Is this clean function ready to ship?</div>
        <div class="avatar av-user">U</div>
      </div>

      <div class="msg-row bot">
        <div class="avatar av-bot">AI</div>
        <div class="bubble bubble-bot">
          Looks solid! <span class="hi-pivot">However</span>, it's <span class="hi-pivot">not X—it's Y</span>. Optional tweaks:
          <span class="hi-bullet">• Refactor helper &nbsp; • Guard edge case &nbsp; • Add wrapper…</span>
        </div>
      </div>

      <div class="msg-row user">
        <div class="bubble bubble-user">Fixed every item. Ready now?</div>
        <div class="avatar av-user">U</div>
      </div>

      <div class="msg-row bot">
        <div class="avatar av-bot">AI</div>
        <div class="bubble bubble-bot">
          Great progress! <span class="hi-pivot">That said</span>, 8 new caveats to consider…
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
        <span class="kpi-sub">Same clean inputs + 1 sentence</span>
      </div>
      <div class="kpi-pill">
        <span class="kpi-label">Bipolar Trade-offs</span>
        <span class="kpi-val">96% Both Poles</span>
        <span class="kpi-sub">48/50 paired chats · 0% agree</span>
      </div>
    </div>
  </section>

  <!-- Chevron 1 -->
  <div class="connector">
    <svg viewBox="0 0 24 44" fill="none">
      <path d="M6 6L18 22L6 38" stroke="#94a3b8" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- ==================== PANEL B (ULTRA-VISUAL) ==================== -->
  <section class="panel panel-b">
    <div class="panel-header">
      <div class="badge badge-b">b</div>
      <div class="header-text">
        <span class="kicker kicker-b">The Origin (Not Pretraining)</span>
        <span class="panel-title">Observer Illusion &amp; Critique Trap</span>
      </div>
    </div>

    <div class="mech-stack">
      <!-- 1. Visual Audience Paradox -->
      <div class="vis-card">
        <div class="vis-head">
          <span>1. Audience Paradox</span>
          <span class="vis-meta">Human Corpora</span>
        </div>
        <div class="aud-split">
          <div class="aud-tile aud-obs">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#c7472d" stroke-width="2.1">
              <circle cx="12" cy="12" r="3"/><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/>
            </svg>
            <div class="aud-role">Observer</div>
            <div class="aud-big">Critique = Smart</div>
            <div class="aud-cap">HelpSteer2 (+Help)</div>
          </div>
          <div class="vs-badge">vs.</div>
          <div class="aud-tile aud-usr">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2d6299" stroke-width="2.1">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
            </svg>
            <div class="aud-role">Live User</div>
            <div class="aud-big">+5pp Exit · 2.2× Push</div>
            <div class="aud-cap">WildChat-1M (PSM)</div>
          </div>
        </div>
      </div>

      <!-- 2. Visual RM Length-Critique Cliff -->
      <div class="vis-card">
        <div class="vis-head">
          <span>2. Reward Model Length Trap</span>
          <span class="vis-meta">Skywork-1.7B, N=250</span>
        </div>
        <div class="rm-bars">
          <div class="rm-row">
            <span class="rm-lbl">Long Nitpick</span>
            <div class="rm-track"><div class="rm-bad"></div></div>
            <span class="rm-pct" style="color:#c7472d">98.4%</span>
          </div>
          <div class="rm-row">
            <span class="rm-lbl">Short “Yes”</span>
            <div class="rm-track"><div class="rm-good"></div></div>
            <span class="rm-pct" style="color:#1b7d6e">1.6%</span>
          </div>
        </div>
      </div>

      <!-- 3 & 4. DPO Jump + Orthogonal Axes -->
      <div class="bot-split">
        <div class="mini-vis">
          <div class="mini-title">3. DPO Jump (OLMo-2)</div>
          <div class="stage-bars">
            <div class="st-col">
              <span class="st-val">4%</span>
              <div class="st-bar" style="height:8px;background:#cbd5e1"></div>
              <span class="st-lbl">Base</span>
            </div>
            <div class="st-col">
              <span class="st-val">28%</span>
              <div class="st-bar" style="height:26px;background:#8eb2d8"></div>
              <span class="st-lbl">SFT</span>
            </div>
            <div class="st-col">
              <span class="st-val" style="color:#c7472d">56%</span>
              <div class="st-bar" style="height:50px;background:#e06d53"></div>
              <span class="st-lbl" style="color:#c7472d;font-weight:800">DPO</span>
            </div>
            <div class="st-col">
              <span class="st-val">64%</span>
              <div class="st-bar" style="height:56px;background:#c24b33"></div>
              <span class="st-lbl">RLVR</span>
            </div>
          </div>
        </div>

        <div class="mini-vis" style="align-items:center">
          <div class="mini-title" style="align-self:flex-start">4. Orthogonal Axes</div>
          <svg width="180" height="86" viewBox="0 0 185 88">
            <defs>
              <marker id="aT" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                <path d="M0 1L8 5L0 9Z" fill="#238c7c"/>
              </marker>
              <marker id="aC" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                <path d="M0 1L8 5L0 9Z" fill="#d64d33"/>
              </marker>
            </defs>
            <path d="M28 64 L28 50 L42 50" fill="none" stroke="#94a3b8" stroke-width="1.6"/>
            <line x1="28" y1="66" x2="28" y2="12" stroke="#238c7c" stroke-width="3.2" marker-end="url(#aT)"/>
            <text x="39" y="20" font-size="13.5" font-weight="800" fill="#187062">Truth</text>
            <line x1="28" y1="66" x2="164" y2="66" stroke="#d64d33" stroke-width="3.2" marker-end="url(#aC)"/>
            <text x="52" y="56" font-size="13.5" font-weight="800" fill="#c24127">Fault-Finding</text>
            <text x="52" y="82" font-size="11.5" font-weight="700" fill="#64748b">cos ≈ 0 (3 models)</text>
          </svg>
        </div>
      </div>
    </div>
  </section>

  <!-- Chevron 2 -->
  <div class="connector">
    <svg viewBox="0 0 24 44" fill="none">
      <path d="M6 6L18 22L6 38" stroke="#94a3b8" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- ==================== PANEL C (ULTRA-VISUAL 3 TIERS) ==================== -->
  <section class="panel panel-c">
    <div class="panel-header">
      <div class="badge badge-c">c</div>
      <div class="header-text">
        <span class="kicker kicker-c">Three-Tier Remedies</span>
        <span class="panel-title">Restoring Calibrated Restraint</span>
      </div>
    </div>

    <div class="tier-stack">
      <!-- Tier 1 -->
      <div class="tier-vis">
        <div class="tier-icon-box">
          <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#1b7f70" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/>
            <path d="M9 12l2 2 4-4"/>
          </svg>
        </div>
        <div class="tier-info">
          <div class="tier-row1">
            <span class="tier-h">1. Prompt Permission</span>
            <span class="tier-kpi">−81% Flaws</span>
          </div>
          <div class="red-wrap">
            <div class="red-track"><div class="red-after" style="width:19%"></div></div>
            <div class="red-labels">
              <span class="red-ok">8.0 → 1.5 / review</span>
              <span class="red-trade">System-only</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Tier 2 -->
      <div class="tier-vis">
        <div class="tier-icon-box">
          <svg width="36" height="36" viewBox="0 0 36 36" fill="none">
            <line x1="8" y1="28" x2="8" y2="7" stroke="#1b7f70" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M5 10L8 6L11 10" stroke="#1b7f70" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
            <line x1="8" y1="28" x2="29" y2="28" stroke="#d64d33" stroke-width="2.3" stroke-dasharray="3 3" stroke-linecap="round"/>
            <path d="M16 23L26 23" stroke="#1b7f70" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M23 20L27 23L23 26" stroke="#1b7f70" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div class="tier-info">
          <div class="tier-row1">
            <span class="tier-h">2. Orthogonal EPOS</span>
            <span class="tier-kpi">−70–82%</span>
          </div>
          <div class="red-wrap">
            <div class="red-track"><div class="red-after" style="width:24%"></div></div>
            <div class="red-labels">
              <span class="red-ok">Beats random (3/3)</span>
              <span class="red-trade">α rigor trade-off</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Tier 3 -->
      <div class="tier-vis">
        <div class="tier-icon-box">
          <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#1b7f70" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 3v18"/>
            <path d="M5 7h14"/>
            <path d="M5 7l-2 6h4l-2-6z"/>
            <path d="M19 7l-2 6h4l-2-6z"/>
            <path d="M8 21h8"/>
          </svg>
        </div>
        <div class="tier-info">
          <div class="tier-row1">
            <span class="tier-h">3. Length-Norm DPO</span>
            <span class="tier-kpi">−67% Nitpicks</span>
          </div>
          <div class="red-wrap">
            <div class="red-track"><div class="red-after" style="width:33%"></div></div>
            <div class="red-labels">
              <span class="red-ok">10/10 R5 guard</span>
              <span class="red-ok">−73% vs. Std DPO</span>
            </div>
          </div>
        </div>
      </div>

      <div class="c-banner">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#166b5e" stroke-width="2.5">
          <circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/>
        </svg>
        <span>Challenge errors — let good answers stand.</span>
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
    "--window-size=1480,600",
    f"--screenshot={RAW_PNG}",
    f"file://{HTML_PATH}",
]
subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

img = Image.open(RAW_PNG).convert("RGB")
img.save(OUT_PNG, dpi=(300, 300))
img.save(OUT_V2_PNG, dpi=(300, 300))
RAW_PNG.unlink(missing_ok=True)
print(f"Saved ultra-visual Nature Figure 1 v2: {OUT_PNG} ({img.size[0]}x{img.size[1]} px)")
