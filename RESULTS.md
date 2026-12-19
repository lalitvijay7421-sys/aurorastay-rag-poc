# Evaluation results

Generated 2026-12-19 · judge `gpt-4o` · generator `gpt-4o-mini` · embeddings `BAAI/bge-small-en-v1.5` · top_k 6

## Metric means

| Metric | Threshold | Evaluation (10) | Test (10, held out) | Combined (20) |
|---|---|---|---|---|
| Faithfulness | 0.80 | 1.000 | 1.000 | 1.000 |
| Contextual Recall | 0.70 | 0.750 | 0.917 | 0.833 |
| Contextual Precision | 0.70 | 0.779 | 0.957 | 0.868 |
| Answer Relevancy | 0.80 | 0.887 | 0.922 | 0.904 |

## Auto-answer (deflection) analysis

A query counts as auto-answered only when the system did not escalate **and** Faithfulness ≥ 0.80, Answer Relevancy ≥ 0.80 and Contextual Recall ≥ 0.70.

| set        |   queries |   auto-answered | auto-answer rate   |   escalated by the system |   answered but below the bar |   all four metrics passed |
|:-----------|----------:|----------------:|:-------------------|--------------------------:|-----------------------------:|--------------------------:|
| evaluation |        10 |               5 | 50%                |                         2 |                            3 |                         5 |
| test       |        10 |               6 | 60%                |                         0 |                            4 |                         6 |
| combined   |        20 |              11 | 55%                |                         2 |                            7 |                        11 |
