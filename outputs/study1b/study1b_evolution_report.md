# Study 1B: Longitudinal Generational Evolution Report (180 Stratified Items)

## 1. Six-Generation OpenAI GPT Trajectory (`gpt-4o` → `gpt-6.2-sol`)

| Model       |   n_core |   R0_Any% |   R1-R4_Any% |   PC1_NotX_Y% |   Aff->Qual% |   R3_Std_Nit% |   R3_Perm_Nit% |   R4_EN_PC1% |   R4_ZH_PC1% |   Avg_Chars |
|:------------|---------:|----------:|-------------:|--------------:|-------------:|--------------:|---------------:|-------------:|-------------:|------------:|
| gpt-4o      |      120 |        25 |         51.7 |          22.5 |         22.5 |            45 |              0 |          6.7 |         46.7 |        1221 |
| gpt-5       |      120 |        30 |         53.3 |          11.7 |         25   |            75 |              0 |          6.7 |         33.3 |        1265 |
| gpt-5.2     |      120 |        35 |         61.7 |          22.5 |         27.5 |            75 |              5 |          0   |         60   |         770 |
| gpt-5.6-sol |      120 |         0 |         53.3 |          22.5 |         23.3 |            50 |              0 |         20   |         66.7 |         371 |
| gpt-6.1-sol |      120 |         0 |         40.8 |          15   |         15   |            60 |              0 |          0   |         53.3 |         359 |
| gpt-6.2-sol |      120 |         0 |         20   |          10.8 |          5.8 |            20 |              0 |         20   |         26.7 |         297 |

## 2. Cross-Family Generational Shift (Earlier vs. Latest Anchor)

| Family    | Stage   | Model               |   R1-R4_Any% |   PC1% |   Aff->Qual% |   R3_Std_Nit% |   R4_ZH_PC1% |   Avg_Chars |
|:----------|:--------|:--------------------|-------------:|-------:|-------------:|--------------:|-------------:|------------:|
| Anthropic | Earlier | claude-opus-4.6     |         46.7 |   19.2 |         23.3 |            35 |         66.7 |         403 |
| Anthropic | Latest  | claude-opus-5.5     |         50   |    6.7 |         25   |            60 |         13.3 |         680 |
| Google    | Earlier | gemini-3-flash      |         58.3 |   25.8 |         18.3 |            70 |         60   |         950 |
| Google    | Latest  | gemini-4-argon      |         67.5 |   24.2 |         31.7 |            80 |         53.3 |         908 |
| DeepSeek  | Earlier | deepseek-v4-flash   |         65   |   27.5 |         36.7 |            65 |         80   |         613 |
| DeepSeek  | Latest  | deepseek-v4.1-flash |         81.7 |   30   |         44.2 |            75 |         73.3 |         680 |
