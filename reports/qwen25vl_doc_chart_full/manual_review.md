# DocSight Manual Review

Manual review source: `qualitative_examples.jsonl`.

## Summary

The saved examples contain `150` full-eval cases:

- `142` LoRA fixes.
- `7` cases where base and LoRA are both wrong.
- `1` LoRA regression.

The dominant improvement is answer style and span extraction. The base model
often gives a sentence that contains the answer, while the fine-tuned adapter
learns to return the concise answer string expected by DocVQA/ChartQA metrics.

## Hand-Labeled Patterns

| pattern | evidence | read |
| --- | --- | --- |
| Concise extraction fix | `49153`, `24580`, `57349` | LoRA returns the exact short span instead of a full sentence. |
| Entity normalization | `24580`, `24581`, `24582` | LoRA removes surrounding prose and keeps the entity/location/person answer. |
| List completeness failure | `57413` | Both models miss or partially return a multi-brand list. |
| Strict metric mismatch | `57417` | The answer is semantically close, but the metric rejects added context. |
| Visual/layout confusion | `57533`, `57540`, `57543` | Remaining errors are tied to locating the correct product/range in a document layout. |
| LoRA span truncation regression | `320` | LoRA shortens `1R4F Reference Results` to `1R4F`, losing required context. |

## Claim Boundary

DocSight strongly supports document/chart VLM fine-tuning and evaluation. The
manual examples show that the adapter mostly improves answer extraction format,
but visually dense list and layout questions still need better grounding or OCR
structure if this is extended.
