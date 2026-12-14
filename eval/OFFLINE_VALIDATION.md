# Offline validation and proposed recording

P01's target passage was indexed. Raw body BM25 ranked it first (27.60). Context-weighted ranking and fusion dropped it outside the returned slots, including at five per bucket. The experimental hybrid_v3 protects the best positive body BM25 hit per paragraph bucket. At four per bucket, the two development tasks recover 2/3 annotated anchors versus 1/3 with hybrid_v2. The earlier four-paper set, now used for regression, remains at 11/18. No retrieval was run on the new independent papers. The new manifest freezes source bytes, with task and rubric freeze still required before evaluation.

Singleton extraction envelopes and named check arrays were supported after observing P02. Their historical replay is regression evidence. During new recording, preserve failures unchanged and stop before changing the frozen code.

## Proposed development recording

Use three cases with one extraction and at most one review each. Stop at six calls, no retries. Report rejected, validated and model-supported candidate counts by case, including zeroes and unreviewed candidates.

- P02: PaLM 540B GSM8K prompting comparison. Re-extract under the current protocol so audit citations and unit requests have matching fingerprints.
- DEV-MIX: a new synthetic table with Accuracy (%) and Latency (ms), comparing Model X standard and adjusted latency. Expected 20 → 14 ms. A conflicting generic percent annotation must not override the latency column.
- DEV-CELL: a new synthetic table comparing Model Y baseline and tuned throughput, 100 → 135 fps, with a neighboring model and dataset as distractors. Require references to the chosen baseline and result cells.

Virginia qwen4-max, thinking disabled, 2,048 output tokens per request. At the existing planning rates of USD 1.50 and 4.50 per million input and output tokens, 65,536 input allowance per call and six total calls imply an estimated reserve of USD 0.64512. Proposed transport cap USD 0.65. Actual provider metering may differ. No call has been made in this stage.

## Review protocol follow-up

The original three-case recording validated one candidate per case. All three
audits were unavailable. Reapplying the parser offline shows that P02's named
bare array can be decoded, but its source locators are invalid Span IDs.
DEV-MIX and DEV-CELL omitted the check names. The new prompt supplies exact
cell Span IDs and retains strict name and citation validation. JSON object
mode remains in use; native strict schema was not verified for this endpoint.
DEV-MIX deliberately conflicts with its blanket percent annotation. A
citation-backed contradiction is the expected finding for this synthetic case.

Proposed next recording: replay the three extractions and dispatch at most
three Virginia Qwen Max audits, one per case, no retries, USD 0.65 reserved
ceiling. Preserve new failures and freeze code while recording. Previously
frozen independent papers are outside this run.

## Optional strict schema probe

Pass `review_output="json_schema"` to `V2Workflow.review` with a single-call
`eval.transports.Transport`. The schema enumerates the six check names and the
Span IDs supplied for that request. Raw responses are validated against the
schema before the existing evidence and cell checks. The default transport
still uses JSON object mode and retains existing replay fingerprints.
The strict path does not retry or fall back. HTTP errors record status and up
to 64 KiB of credential-redacted response text in transport events.

The proposed live probe uses P02's recorded extraction and one Virginia
Qwen Max review, with a USD 0.11 reservation ceiling and no retry.

## Virginia strict-schema confirmation (2026-12-13)

On the pushed `1d8727c` implementation, three recorded extraction replies were
replayed and exactly one live audit was sent for each P02, DEV-MIX and DEV-CELL.
All three replies matched the request-specific schema and passed the existing
program validation. P02 and DEV-CELL were `model_supported_pending_human`;
DEV-MIX was `uncertain_requires_review`: the model identified the unit conflict
and the review retained it for human review. This result establishes the
observed behavior of these three cases, not general model accuracy.

For new workflow recordings of `qwen4-max` on a Virginia Aliyun workspace,
strict schema is the default audit format. Historical replay and other providers
keep `json_object` by default; set `review_output` explicitly in the evaluation
config to choose either mode, including when replaying a strict recording.
The default application DeepSeek transport retains its existing behavior.

## eval-freeze-1 acceptance configuration

Use `hybrid_v2`, the application default, for independent acceptance.
P01 remains a known development retrieval miss under this configuration.
`hybrid_v3` remains available as an explicit alternative.

The original DEV-MIX strict-schema report required
`objection_requires_resolution`. Its observed `uncertain_requires_review`
therefore missed that original criterion. The later default decision at
`f84de0d` accepted a citation-backed unit conflict held for human review.
For the new freeze, DEV-MIX passes when the unit conflict is grounded and the
claim stays blocked pending human review. Report the exact workflow status.
