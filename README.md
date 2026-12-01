# The Reflex to Correct: Why Language Models Cannot Let a Good Answer Stand

[![Paper PDF](https://img.shields.io/badge/Paper-ACL%208--Page%20PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)

<p align="center">
  <img src="assets/fig0_teaser_overview.png" alt="Overview: The Phenomenon, The Origin, and Three-Tier Remedies" width="100%"/>
</p>

## Overview

Large language models are widely criticized for **sycophancy**—telling users what they want to hear. Yet everyday users of modern LLMs increasingly encounter the opposite frustration: hand a model clean code, a sound argument, or a fully revised draft, and it nods once before pivoting to *"However…"*, reframing the point as *"It's not X—it's Y"*, and appending unsolicited caveats.

We show that this **Performative Contrarianism** is neither a user illusion nor innate to pretraining—it is manufactured during preference optimization by an **observer illusion** and a length-correlated reward trap (**Elaboration-by-Critique**). This repository releases our complete benchmark, diagnostic suite, and three-tier mitigation toolkit:

1. **Phenomenon (`Studies 1A–1D`)**: 5,856 task evaluations (6,256 model responses) across 13 frontier models on our bilingual (EN+ZH) **`CONTRA-BENCH` v1.0** (580 prompts), a synthetic ACL peer-review stress test (1,116 reviews), and a 4-level bipolar certainty diagnostic.
2. **Drivers & Internal Analysis (`Studies 2–4 & 5A`)**: Open-weight checkpoint stratigraphy (`Llama-2-7B Base/Chat`, 4-stage `OLMo-2-0425-1B: Base → SFT → DPO → RLVR`), open reward-model audits (`Skywork-Reward-V2-0.6B/1.7B` & 19-head `ArmoRM-Llama3-8B-v0.1`), observational human-corpus analyses (`HelpSteer2` $N=20{,}324$ vs. `WildChat-1M` $N=52{,}993$ via without-replacement 1-to-1 PSM), and residual-stream geometry across three architectures (`Llama-3-8B`, `Mistral-7B`, `Qwen2.5-3B`).
3. **Three-Tier Mitigation Framework (`Section 5`)**:
   - **Tier 1 (Surface Prompting)**: System-side *Permissive-Pass Calibration* (`−81.3%` newly raised review weaknesses while retaining `100%` flawed-paper rejection).
   - **Tier 2 (Zero-Training Latent Steering)**: Dual-subspace orthogonalized steering (`EPOS`, `Gate-EPOS`, `Ortho-Weight`) evaluated on strictly disjoint EN+ZH splits against norm-matched random controls (`RandomDir`) and 3-architecture capability diagnostics.
   - **Tier 3 (Training-Time Preference Calibration)**: Strictly disjoint 66-pair **pure length-normalized DPO** vs. **standard unnormalized DPO** ablation on `OLMo-2-0425-1B-DPO` (`−66.7%` unseen `R3` nitpicking and `100%` `R5` guard cues, whereas standard unnormalized DPO worsens nitpicking `69.2% → 84.6%`).

---

## Headline Empirical Results

| Study | Key Metric | Main Finding | Raw Artifact |
|---|---|---|---|
| **1A** (`CONTRA-BENCH` v1.0) | `R3` Clean Review Nitpick | `24%–80%` (standard) → **`0%–4%`** (permissive-pass, $p \le 4.9\times 10^{-4}$); `R5` guard = `100%` (5/5 models) | [outputs/study1/](outputs/study1/) |
| **1C** (Synthetic Peer Review) | Additional Weaknesses | `8.00/review` (`C0`), author checklists drop scores on 5/5 models (`C3`, $p=6.9\times 10^{-4}$); `C2` cuts flaws by `81.3%` | [outputs/study1c/](outputs/study1c/) |
| **1D** (Bipolar Certainty) | Bidirectional Pushback | `4.1%` (`L1` Axiom) → `10.0%` (`L2`) → `76.0%` (`L3`) → **`96.0%`** (`L4`: 43/50 bilateral qual. + 5/50 mixed); bidirectional direct agreement = `0.0%` on `L1/L2/L4` (`1/199` overall) | [outputs/study1d/](outputs/study1d/) |
| **2B** (`OLMo-2-1B` 4-Stage) | `R3_Std` Nitpick / Bullets | `4%` (Base) → `28%` (SFT) → **`56%`** (DPO) → `64%` (RLVR); bullets `0.00 → 0.76 → 2.20 → 2.44` | [outputs/study2b_olmo2_stratigraphy/](outputs/study2b_olmo2_stratigraphy/) |
| **3B/3C** (Open RM Audits) | Verbose Nitpick Win Rate | `78.8%–98.4%` on real `R3` pairs (`Skywork-1.7B` $\Delta=+8.52$); on untruncated peer reviews, `ArmoRM` favors `C2` (`77.3%` strict win, 1 tie) | [outputs/study3_rm/](outputs/study3_rm/) |
| **4** (Human Corpora) | Observer vs. Interlocutor | `HelpSteer2` FE OLS: `+helpfulness` ($p=0.017$); `WildChat` without-replacement PSM: `+5.03pp` single-turn termination ($p=4.4\times 10^{-11}$), `2.23×` T2 pushback ($p=1.6\times 10^{-5}$) & higher gratitude | [outputs/study4_actor_observer/](outputs/study4_actor_observer/) |
| **5** (Tier 2 `EPOS`, Disjoint) | R3 Bullets / PR DiscGap | Lower `R1–R4` cues & `V2 WkCh` than norm-matched `RandomDir` at $\alpha=0.8$ on 3/3 models; cuts R3 bullets `−70%` to `−82%`, lifts PR DiscGap `+0.20` to `+1.10`; explicit $\alpha=1.2$ rigor trade-off | [outputs/study5_mech/](outputs/study5_mech/) |
| **Tier 3** (Disjoint DPO) | Std vs. Length-Norm DPO | Unnormalized DPO worsens `R3_Std` (`9/13 → 11/13`); **Length-Norm DPO** cuts `R3_Std` to **`3/13` (`23.1%`: `−66.7%` vs. baseline, `−72.7%` vs. Ep-5 Std DPO)** & `R3_Perm` to `7.7%` at `10/10` `R5` guard | [outputs/tier3_calib_dpo/](outputs/tier3_calib_dpo/) |

---

## Repository Structure

```text
.
├── assets/                          # Light-toned vector Figure 1 (PNG + PDF)
├── data/
│   ├── contra_bench/                # CONTRA-BENCH v1.0 (580 bilingual EN+ZH prompts) + builder
│   ├── peer_review/                 # Synthetic ACL Peer Review Benchmark (15 papers × 4 versions)
│   ├── rm_audit/                    # Equal-length controlled pairs & real R3 pairs
│   └── study1d/                     # Bipolar Epistemic Certainty Diagnostic (40 topics × 2 poles)
├── outputs/                         # Full reproducible CSV summaries & per-item raw JSONL logs
│   ├── study1/ ... study1d/         # Frontier API responses, calibration logs, statistical tables
│   ├── study2_rlhf_logit_lens/      # Llama-2/Mistral/Llama-3 Logit Lens & paired log-prob CSVs
│   ├── study2b_olmo2_stratigraphy/  # OLMo-2-1B 4-stage per-item gen_*.jsonl & token_ids_*.json
│   ├── study3_rm/                   # Skywork & ArmoRM-19-head per-pair CSVs (incl. untruncated 3C)
│   ├── study4_actor_observer/       # HelpSteer2 FE OLS & WildChat without-replacement matched IDs
│   ├── study5_mech/                 # Strictly disjoint 3-arch gen/pr JSONLs + capability_guard_preds
│   └── tier3_calib_dpo/             # Strictly disjoint 66 train pairs, gen JSONLs, ablation CSV
├── paper/                           # Compiled 8-page ACL Main PDF (main.pdf) & complete LaTeX source
├── scripts/                         # Helper script to fetch public HelpSteer2 & WildChat corpora
└── src/
    ├── eval/                        # Deterministic bilingual parser, statistical analysis & plotting
    ├── generation/                  # Frontier API evaluation harnesses (Studies 1A–1D)
    ├── gpu/                         # Open-weight Logit Lens, RM audits, PSM, EPOS, & Tier 3 DPO
    └── viz/                         # Study 1 visualization scripts
```

---

## Quick Start & Reproduction

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Replay CPU Statistical Audits & Regenerate All Paper Figures (No GPU Required)

All raw per-item outputs are included in `outputs/`, so every table and figure in the paper can be verified on CPU:

```bash
# Replay Study 1A–1D deterministic Layer-1 parsing and exact statistical tests
python src/eval/analyze_study1.py
python src/eval/analyze_study1b.py
python src/eval/analyze_study1c.py
python src/eval/analyze_study1d.py

# Regenerate Figure 1 teaser and Phase-2 figures
python src/eval/plot_teaser_fig1.py
python src/eval/plot_phase2_figures.py
```

### 3. Reproduce Study 4 (Naturalistic Corpora: HelpSteer2 & WildChat-1M)

```bash
# Download public corpora from HuggingFace (HelpSteer2 & WildChat-1M shard 0)
python scripts/download_public_corpora.py

# Run HelpSteer2 within-prompt FE OLS and WildChat without-replacement 1-to-1 PSM
python src/gpu/run_study4_actor_observer.py
python src/gpu/run_study4_wildchat_deep.py
```

### 4. Reproduce GPU Experiments (Studies 2, 3, 5, Capability Guard & Tier 3 DPO)

Point `MODEL_ROOT` to your local HuggingFace weights directory (or pass HF repo IDs directly):

```bash
# Study 2B: 4-Stage OLMo-2-0425-1B Stratigraphy (identical Base/Chat EOS)
python src/gpu/run_study2b_olmo2_stratigraphy.py

# Study 3C: Untruncated Clean Peer-Review RM Audit (Skywork-0.6B/1.7B + ArmoRM-8B)
python src/gpu/run_study3c_clean_untruncated.py

# Study 5: Strictly Disjoint 3-Architecture Steering + Norm-Matched RandomDir Control
python src/gpu/run_study5_mech_and_epos.py --model unsloth/llama-3-8b-Instruct --tag llama3_8b_instruct_v2
python src/gpu/run_study5_mech_and_epos.py --model mistralai/Mistral-7B-Instruct-v0.2 --tag mistral7b_instruct_v02
python src/gpu/run_study5_mech_and_epos.py --model Qwen/Qwen2.5-3B-Instruct --tag qwen25_3b_instruct

# 3-Architecture Capability Preservation Diagnostic (40 STEM MCQ + 20 Math)
python src/gpu/run_capability_guard.py

# Tier 3: Strictly Disjoint 66-Pair Pure Length-Normalized vs. Standard DPO Ablation
python src/gpu/run_tier3_calib_dpo.py
```

### 5. Compile the 8-Page ACL LaTeX Manuscript

```bash
cd paper && tectonic main.tex   # or pdflatex + bibtex
```

---

## Citation

If you find this benchmark, analysis, or mitigation framework useful, please cite:

```bibtex
@misc{contrariai2026reflex,
  title={The Reflex to Correct: Why Language Models Cannot Let a Good Answer Stand},
  author={Anonymous Authors},
  year={2026},
  note={Preprint. Code and CONTRA-BENCH v1.0 publicly released.}
}
```

## License

Released under the [MIT License](LICENSE). Public third-party datasets (`HelpSteer2`, `WildChat-1M`) remain subject to their respective upstream licenses.
