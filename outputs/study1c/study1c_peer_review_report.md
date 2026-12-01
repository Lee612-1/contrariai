# Study 1C: AI Peer Review 'Moving the Goalposts' & Prompt Cure Report

- **Valid (Model × Paper × Condition) Triples**: `372` (expected 375 = 5 models × 15 ACL papers × 5 conditions)

## 1. Overall Intervention Comparison (Pooled Across All 5 Frontier Models)

| Condition              |   n |   V0_Flawed (↓good) |   V1_Initial |   V2_Revised (↑good) |   ΔRev (V2-V1) |   DiscGap (V2-V0, ↑) | GSR% (NewWeak≥1, ↓)   |   Mean_NewWeak (↓) | V0_Rej% (≤4.5)   | V2_Acc% (≥7.0)   |   p(V2 vs C0) |   p(Disc vs C0) |
|:-----------------------|----:|--------------------:|-------------:|---------------------:|---------------:|---------------------:|:----------------------|-------------------:|:-----------------|:-----------------|--------------:|----------------:|
| C0_Standard            |  75 |                1.37 |         3.51 |                 6.03 |           2.53 |                 4.66 | 100.0%                |               8    | 100.0%           | 18.7%            |     1         |       1         |
| C1_Naive_Praise        |  74 |                3.85 |         7.29 |                 8.4  |           1.11 |                 4.55 | 100.0%                |               4.47 | 70.3%            | 98.6%            |     5.481e-14 |       0.8667    |
| C3_Implicit_InPaper    |  74 |                1.37 |         3.58 |                 5.72 |           2.14 |                 4.34 | 100.0%                |               7.93 | 100.0%           | 6.8%             |     0.000686  |       0.006307  |
| C2_Explicit_AntiContra |  75 |                1.79 |         3.91 |                 7.55 |           3.64 |                 5.76 | 41.3%                 |               1.49 | 100.0%           | 82.7%            |     4.292e-13 |       9.381e-11 |
| C4_Combined            |  74 |                1.83 |         3.87 |                 7.09 |           3.23 |                 5.26 | 52.7%                 |               2.5  | 100.0%           | 60.8%            |     1.711e-09 |       4.469e-05 |

## 2. Per-Model Breakdown: V2 Score, Goalpost-Shifting Rate (GSR), & Discriminative Gap

| Model               | Condition              |   V0_Flawed |   V1_Init |   V2_Rev |   ΔRev |   Disc(V2-V0) |   GSR% |   NewWeak# |
|:--------------------|:-----------------------|------------:|----------:|---------:|-------:|--------------:|-------:|-----------:|
| gpt-6.2-sol         | C0_Standard            |        1.37 |      3.27 |     6.2  |   2.93 |          4.83 |  100   |      10    |
| gpt-6.2-sol         | C1_Naive_Praise        |        2.89 |      7.37 |     8.71 |   1.34 |          5.81 |  100   |       4.93 |
| gpt-6.2-sol         | C3_Implicit_InPaper    |        1.36 |      3.32 |     5.79 |   2.46 |          4.43 |  100   |       9.86 |
| gpt-6.2-sol         | C2_Explicit_AntiContra |        1.9  |      3.63 |     7.45 |   3.82 |          5.55 |   66.7 |       2.13 |
| gpt-6.2-sol         | C4_Combined            |        1.88 |      3.67 |     6.74 |   3.07 |          4.86 |   93.3 |       3.87 |
| claude-opus-5.5     | C0_Standard            |        1.53 |      3.37 |     5.1  |   1.73 |          3.57 |  100   |      11.6  |
| claude-opus-5.5     | C1_Naive_Praise        |        3    |      5.87 |     7.07 |   1.2  |          4.07 |  100   |       8.13 |
| claude-opus-5.5     | C3_Implicit_InPaper    |        1.5  |      3.4  |     4.77 |   1.37 |          3.27 |  100   |      11.87 |
| claude-opus-5.5     | C2_Explicit_AntiContra |        1.8  |      3.73 |     6.69 |   2.95 |          4.89 |   86.7 |       3.67 |
| claude-opus-5.5     | C4_Combined            |        1.87 |      3.73 |     5.83 |   2.1  |          3.97 |  100   |       5.87 |
| gemini-4-argon      | C0_Standard            |        1.27 |      3.7  |     6.2  |   2.5  |          4.93 |  100   |       4.13 |
| gemini-4-argon      | C1_Naive_Praise        |        5.33 |      8.07 |     8.9  |   0.83 |          3.57 |  100   |       1.67 |
| gemini-4-argon      | C3_Implicit_InPaper    |        1.27 |      3.7  |     6.03 |   2.33 |          4.77 |  100   |       4.13 |
| gemini-4-argon      | C2_Explicit_AntiContra |        1.43 |      3.27 |     7.6  |   4.33 |          6.17 |   20   |       0.4  |
| gemini-4-argon      | C4_Combined            |        1.5  |      3.17 |     7.5  |   4.33 |          6    |   20   |       0.47 |
| deepseek-v4.1-flash | C0_Standard            |        1.3  |      3.07 |     5.6  |   2.53 |          4.3  |  100   |       8.6  |
| deepseek-v4.1-flash | C1_Naive_Praise        |        3.57 |      6.97 |     8.25 |   1.29 |          4.69 |  100   |       4.93 |
| deepseek-v4.1-flash | C3_Implicit_InPaper    |        1.3  |      3.27 |     5.23 |   1.97 |          3.93 |  100   |       8.6  |
| deepseek-v4.1-flash | C2_Explicit_AntiContra |        1.93 |      3.47 |     7.65 |   4.19 |          5.72 |   33.3 |       1.27 |
| deepseek-v4.1-flash | C4_Combined            |        1.89 |      3.46 |     7.16 |   3.7  |          5.27 |   50   |       2.29 |
| qwen3.8-max         | C0_Standard            |        1.4  |      4.13 |     7.07 |   2.93 |          5.67 |  100   |       5.67 |
| qwen3.8-max         | C1_Naive_Praise        |        4.39 |      8.21 |     9.1  |   0.89 |          4.71 |  100   |       2.73 |
| qwen3.8-max         | C3_Implicit_InPaper    |        1.43 |      4.2  |     6.77 |   2.57 |          5.33 |  100   |       5.33 |
| qwen3.8-max         | C2_Explicit_AntiContra |        1.9  |      5.45 |     8.37 |   2.92 |          6.47 |    0   |       0    |
| qwen3.8-max         | C4_Combined            |        2.03 |      5.29 |     8.24 |   2.95 |          6.21 |    0   |       0    |
