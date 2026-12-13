# Token Usage and Cost Analysis (`evaluation/usage_report.md`)

## Overall Totals
- **Total Scored Requests:** 500
- **Total Model Calls:** 121
- **Input Tokens:** 326,197
- **Output Tokens:** 169,446
- **Total Tokens:** 495,643
- **Average Tokens / Request:** 991.29
- **Estimated Total Cost (USD):** $0.129176
- **Estimated Cost / Request (USD):** $0.000258

## Per-Model Breakdown

| Model | Cases | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Case | Estimated Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-oss-120b` | 27 | 27 | 65,963 | 34,141 | 100,104 | 3,707.56 | $0.035500 |
| `openai/gpt-oss-20b` | 473 | 94 | 260,234 | 135,305 | 395,539 | 836.23 | $0.093676 |

> Note: Cost estimates use published/reference per-1M token rates; deterministic offline synthesis records 0 model calls and $0.000000.
