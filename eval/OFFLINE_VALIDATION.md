# Offline validation and proposed recording

P01's target passage was indexed. Raw body BM25 ranked it first (27.60). Context-weighted ranking and fusion dropped it outside the returned slots, including at five per bucket. The experimental hybrid_v3 protects the best positive body BM25 hit per paragraph bucket. At four per bucket, the two development tasks recover 2/3 annotated anchors versus 1/3 with hybrid_v2. The earlier four-paper set, now used for regression, remains at 11/18. No retrieval was run on the new independent papers. The new manifest freezes source bytes, with task and rubric freeze still required before evaluation.

Singleton extraction envelopes and named check arrays were supported after observing P02. Their historical replay is regression evidence. During new recording, preserve failures unchanged and stop before changing the frozen code.

## Proposed development recording

Use three cases with one extraction and at most one review each. Stop at six calls, no retries. Report rejected, validated and model-supported candidate counts by case, including zeroes and unreviewed candidates.

- P02: PaLM 540B GSM8K prompting comparison. Re-extract under the current protocol so audit citations and unit requests have matching fingerprints.
- DEV-MIX: a new synthetic table with Accuracy (%) and Latency (ms), comparing Model X standard and adjusted latency. Expected 20 → 14 ms. A conflicting generic percent annotation must not override the latency column.
- DEV-CELL: a new synthetic table comparing Model Y baseline and tuned throughput, 100 → 135 fps, with a neighboring model and dataset as distractors. Require references to the chosen baseline and result cells.

Virginia qwen4-max, thinking disabled, 2,048 output tokens per request. At the existing planning rates of USD 1.50 and 4.50 per million input and output tokens, 65,536 input allowance per call and six total calls imply an estimated reserve of USD 0.64512. Proposed transport cap USD 0.65. Actual provider metering may differ. No call has been made in this stage.
