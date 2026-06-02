# DocSight Depth Report

| metric | base | base 95% CI | lora | lora 95% CI | paired delta | delta 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| primary | 51.33% | 50.32% to 52.41% | 91.13% | 90.54% to 91.68% | 39.80% | 38.73% to 40.74% |
| exact_match | 43.73% | 42.67% to 44.77% | 84.44% | 83.73% to 85.17% | 40.71% | 39.70% to 41.67% |
| anls | 49.54% | 48.49% to 50.55% | 89.54% | 89.02% to 90.06% | 40.00% | 38.95% to 40.94% |
| chartqa_relaxed | 37.87% | 36.82% to 38.79% | 39.30% | 38.20% to 40.18% | 1.42% | 1.10% to 1.78% |

## Breakdown

| group | value | rows | base primary | lora primary | delta |
| --- | --- | --- | --- | --- | --- |
| dataset | chartqa | 4420 | 83.71% | 86.86% | 3.14% |
| dataset | docvqa | 5349 | 24.58% | 94.66% | 70.08% |
| task | chart_qa | 4420 | 83.71% | 86.86% | 3.14% |
| task | document_qa | 5349 | 24.58% | 94.66% | 70.08% |

## Examples

Saved qualitative cases to `qualitative_examples.jsonl`.

## Read

- LoRA improves the primary task score strongly on the same 9769-row eval set.
- The paired confidence intervals are the main claim support because base and LoRA answer the same rows.
- The remaining manual work is to inspect saved examples and label visual failure modes more finely.
