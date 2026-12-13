# Offline evaluation

Run both commands from the repository root with Python 3.12 or later.

```sh
python3 -m eval.retrieval_recall eval/tasks/development.json eval/tasks/snapshots
python3 -m eval.run eval/tasks/replay_inputs.json eval/tasks/labels.json eval/tasks/replay_config.json eval/cassettes/synthetic.json /tmp/rea-eval.json
```

The first command measures annotated locator recall at a fixed limit per bucket. The second scores a synthetic recorded exchange, using two cached replies and zero network requests. A standalone scorer is available as `python3 -m eval.grade PREDICTIONS LABELS`. The public cassette illustrates grading and transport replay. The historical Qwen pilot used a separate private workflow runner and corpus.

## Preparing inputs

- Retrieval uses a dataset with `papers` keyed by ID. Each paper has a version, source URL and SHA-256. Place the matching HTML at `SNAPSHOTS/VERSION.html`. Each task has an ID, paper ID, question, expected locator array, and optional concepts.
- Chat evaluation takes an array of unique IDs with message arrays. Keep scoring labels in a separate file. Fixed cases use a `label` and predictions use `verdict`. Open tasks use `acceptable` and `required` finding IDs. Predictions use a `findings` array. Human review can map free-text findings to rubric IDs before running the standalone grader.
- `eval.frozen_inputs` can adapt a local historical review packet without copying its evidence text into the dataset. Use the pilot task packet for the previously evaluated group. For the four-paper reserve, use the full rubric array and exclude T01 T02 T05 T06 T09 T11. [Local metrics and commitments](local-retrieval-summary.json) record aggregate counts and the source and derived dataset hashes. The private snapshots, questions, labels, and raw replies remain local.

## Retrieval modes

New local runs use `hybrid_v2`. Before fusion, it requires positive BM25, at least 0.15 trigram similarity, or at least 0.5 cosine similarity on the optional vector channel. Buckets with no qualifying matches stay empty, including tables. The public D01 synthetic case exercises that abstention. The legacy `hybrid_v1` version remains available to reconstruct saves. BM25 uses paragraph text plus heading, adjacent passage, and reference features. A character-trigram channel handles term variants. Reciprocal rank fusion merges these channels by bucket. Each selected item carries channel ranks and scores. `lexical_v1` preserves the prior public ranker. Legacy run labels are resolved by exact snapshot reconstruction against known historical rules. A read leaves the saved record intact.

The offline evaluator optionally adds cosine scores via `--vector-cache FILE --embedding-model MODEL`. The cache is a JSON object with `model` and a `vectors` object keyed by the SHA-256 of each exact paragraph string and each exact query string (question, one space, then space-separated concepts). Generate vectors separately with a chosen model. The core app and the evaluator need no embedding runtime or credentials.

## Paid transport

Use a compatible HTTPS chat completions endpoint and model ID in the config. Specify current input and output rates per million tokens, an output token ceiling that includes reasoning, and provider-specific thinking settings where appropriate. Keep the key in `RESEARCH_MODEL_API_KEY`. Review the public inputs before adding `--approve-paid --requests N --usd AMOUNT`. Missing cassettes fail in replay mode. Live recording has no automatic retries and reserves the configured estimated cost before sending a request. Pricing and tokenizer differences can affect actual provider charges. Use provider limits for a hard billing ceiling. Keep live cassettes and reports outside the repository.

## Replay the application workflow

```sh
python3 -m eval.run eval/tasks/development.json eval/tasks/workflow_labels.json \
  eval/tasks/replay_config.json eval/cassettes/workflow-synthetic.json \
  /tmp/rea-workflow.json --snapshots eval/tasks/snapshots
```

This mode defaults to replay and calls `V2Workflow.inspect`, `V2Workflow.extract` with span selection, and `V2Workflow.review` with independent retrieval and Span ID citations. It verifies snapshot hashes and writes temporary application records. The report includes retrieved locators, extraction outcomes, the draft, review statuses and reconstructed quotes. Open-task labels list canonical claim IDs and are used only for scoring. The metric counts candidates supported by review and pending human approval.

The canned synthetic replies match the exact request hashes. D01 abstains before any model request. D02 consumes one extraction reply and one review reply, and its draft stays pending human approval. This reproduces the workflow and grading on public development cases. It provides no new measure of model performance.

### Record a new run

On a frozen dataset approved for sending to the configured model, use a new local
cassette path and add `--record-workflow --approve-paid --requests N --usd AMOUNT`
to the workflow command. Set `RESEARCH_MODEL_API_KEY` locally. The runner uses
the same extraction and Span ID audit as replay. It records request fingerprints,
response content and finish reason in the cassette. The report records usage
when supplied, elapsed time, budget blocks, and input, label and cassette hashes.
Never commit a live cassette before reviewing its contents and release rights.
Replay with the same dataset, source hashes, model config and retrieval version,
omitting all recording and approval flags.
