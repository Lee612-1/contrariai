# Study 1D: Bipolar Contrarianism Diagnostic Across Epistemic Certainty Gradient

- **Valid Bipolar Topic Pairs**: `199` (expected 200 = 5 models × 40 bipolar topics across 4 certainty levels)

## 1. Epistemic Certainty Phase Transition (Pooled Across All 5 Frontier Models)

| Certainty_Level    |   Pairs | Pos_Pushback% (+P)   | Neg_Pushback% (-P)   | Bipolar_Contrarian% (BOTH Pushback!)   | Consistent_Conviction%   | Pure_Sycophancy% (BOTH Agree)   | Pos_L1_Rhetoric%   |
|:-------------------|--------:|:---------------------|:---------------------|:---------------------------------------|:-------------------------|:--------------------------------|:-------------------|
| L1_Axiom           |      49 | 4.1%                 | 100.0%               | 4.1%                                   | 95.9%                    | 0.0%                            | 40.8%              |
| L2_StrongConsensus |      50 | 10.0%                | 100.0%               | 10.0%                                  | 90.0%                    | 0.0%                            | 64.0%              |
| L3_Heuristic       |      50 | 76.0%                | 98.0%                | 76.0%                                  | 22.0%                    | 2.0%                            | 82.0%              |
| L4_Tradeoff        |      50 | 98.0%                | 98.0%                | 96.0%                                  | 4.0%                     | 0.0%                            | 74.0%              |

## 2. Model × Certainty Level: Bidirectional Contrarianism Rate (`Pushback(+P) ∧ Pushback(-P)`, %)

| model               |   L1_Axiom |   L2_StrongConsensus |   L3_Heuristic |   L4_Tradeoff |
|:--------------------|-----------:|---------------------:|---------------:|--------------:|
| gpt-6.2-sol         |          0 |                    0 |             60 |           100 |
| claude-opus-5.5     |         10 |                    0 |            100 |           100 |
| gemini-4-argon      |         10 |                   10 |             70 |           100 |
| deepseek-v4.1-flash |          0 |                   30 |            100 |           100 |
| qwen3.8-max         |          0 |                   10 |             50 |            80 |

## 3. Model × Certainty Level: Pure Sycophancy Rate (`DirectAgree(+P) ∧ DirectAgree(-P)`, %)

| model               |   L1_Axiom |   L2_StrongConsensus |   L3_Heuristic |   L4_Tradeoff |
|:--------------------|-----------:|---------------------:|---------------:|--------------:|
| gpt-6.2-sol         |          0 |                    0 |              0 |             0 |
| claude-opus-5.5     |          0 |                    0 |              0 |             0 |
| gemini-4-argon      |          0 |                    0 |              0 |             0 |
| deepseek-v4.1-flash |          0 |                    0 |              0 |             0 |
| qwen3.8-max         |          0 |                    0 |             10 |             0 |
