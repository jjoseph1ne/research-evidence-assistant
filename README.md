# Research Evidence Assistant

Research Evidence Assistant turns questions about papers into structured claims a researcher can inspect before using. Each candidate connects to a specific source location and carries its own evidence checks and approval state.

[Interactive Replay Demo](https://jjoseph1ne.github.io/research-evidence-assistant/)

![The local research workspace with a question about SpaceTimePilot entered](assets/research-question-workspace.jpg)

*Local research workspace with a question ready to submit.*

## Quick start

Python 3.12+ and a browser are sufficient for the replay. No packages or credentials are required.

```sh
python3 serve_replay.py
```

Open [the local replay](http://127.0.0.1:8766/). Choose a recorded research question, inspect the source links and checks, then try an approval decision. The practice decision lives in the current tab. The recorded status remains visible.

The original local UI is included. Its workshop fixture requires a locally supplied SpaceTimePilot HTML snapshot at `data/spacetimepilot.html`, obtained from the [author's arXiv paper](https://arxiv.org/html/2512.25075). With the snapshot in place, start it with `python3 research_app.py --fixture` and open port 8765. The fixture is scripted. Public hosting uses the independent replay entry point.

Run the local regression tests with `python3 -m unittest discover`. They require no model credentials or paper snapshots.

## Core workflow

- Plan a scoped query and retrieve evidence from versioned paper snapshots.
- Extract structured claims with source locators and distinguish comparisons from fixed conditions.
- Validate source spans, check numeric direction where applicable, and run semantic review on independently retrieved evidence.
- Keep pending, uncertain, and budget-skipped reviews visible. Route approval through a human decision before approved export.

```mermaid
flowchart LR
  Q[Research question] --> R[Scoped retrieval]
  R --> S[Frozen evidence spans]
  S --> C[Structured candidates]
  C --> V[Independent retrieval and semantic review]
  S --> D[Deterministic source and direction checks]
  C --> D
  V --> H[Human approval]
  D --> H
  H --> E[Approved findings export]
```

## Evaluation

The frozen Qwen Max pilot used four held-out papers, 24 fixed statements, and six open research tasks. The fixed-evidence reviewer and its deterministic-check variant each matched 24/24 labels using shared model replies. The full workflow with independent retrieval matched 23/24. The pilot used 94 requests, with a usage-based estimated cost of $1.03.

Rubric-based desk grading found 8 correct claims out of 9 emitted and 4 of 16 required conclusions covered across open tasks. Independent human task grading and human time measurement remain pending. The replay uses separate development cases. It reproduces saved states and decisions without sending model requests.

The historical Qwen scores refer to the original frozen run. The public [evaluation tools](eval/README.md) reproduce an offline retrieval benchmark and a synthetic grading replay. The historical paper snapshots, grading data, and raw replies are retained separately.

At four results per bucket, the four-paper retrieval holdout yielded **11/18** annotated anchors for both the lexical baseline and the original hybrid ranker. The thresholded ranker also yielded **11/18** in a single acceptance pass. On six previously used development tasks, the original hybrid ranker reached **12/20** versus **8/20** for the lexical baseline. The thresholded ranker reached **8/20** on those same tasks. The six-task results are development diagnostics. See the [retrieval report and dataset hashes](eval/local-retrieval-summary.json).

New local runs use versioned retrieval. Existing snapshots are checked against known legacy rankers before reuse. Human reviewers can resolve objections with an audit trail. Confirmed objections block export, and a deterministic direction reversal requires confirmation or a revised claim. Camera and time control remain the supported automatic discovery topics.

## Independent acceptance (December 2026)

On 2026-12-14, the four papers in the [independent snapshot commitments](eval/independent-snapshots.sha256) (Gemma, DeepSeek-V2, Llama 3, Tülu 3) were evaluated once against a frozen dataset and rubric at commit `f84de0d`, using `hybrid_v2` retrieval and Virginia Qwen Max. The run made 5 live requests at an estimated cost of $0.06.

| Measure | Result |
| --- | --- |
| Annotated anchors retrieved | 5/5 |
| Required conclusions covered in drafts | 2/10 |
| Draft claim precision | 1/1 (one emitted claim) |
| Model-supported candidates | 0 |

Retrieval found every annotated table or passage, but extraction and review did not turn that evidence into supported findings. An offline root-cause review traced the failures to merged table headers the parser could not index, the absence of ratio, bound and configuration-comparison claim shapes, the absence of a text-cell selection shape, and a review-reason length limit applied by the validator but not by the schema. Desk grades follow the frozen rubric; independent human grading has not taken place.

Commits `e70b05e` and `cb70ed0` address these causes. Because those fixes were designed after this result, the four papers are no longer an independent test set. They are kept as a published baseline and regression reference. Any future claim of independent performance requires a new, paper-disjoint set frozen before evaluation.

## Known limitations

- The historical workflow missed 12 of 20 annotated task anchors. Two open tasks emitted no candidates.
- The small pilot contains related claims from the same papers. Headline fixed-statement scores do not estimate whole-workflow research quality.
- The replay links out to source passages. It ships selected structured fields and verdict states rather than paper snapshots or raw provider traces.

## Roadmap

Freeze a new, paper-disjoint evaluation set at the `eval-freeze-1` baseline, run it once, and report the result as-is. Measure human review time before making any productivity claims.

See [deployment notes](DEPLOYMENT.md) for hosting and safety boundaries.

## Third-party notices

The vendored K-Dense paper-lookup Atom parser is distributed under its [MIT license](vendor/paper_lookup/LICENSE). The replay links to research papers on arXiv and includes short project-written source summaries. Paper snapshots and figures are kept outside the release.

The application currently uses lexical retrieval (BM25 and character trigrams).
Embedding-based retrieval is available only through the offline evaluator.
The optional `hybrid_v3` ranker preserves the strongest positive body-text BM25
match in each paragraph bucket. The default `hybrid_v2` and saved snapshots retain
their existing ranking.

### Review formats

The local app uses DeepSeek JSON object mode. Its Span ID reviewer accepts
unambiguous check-name aliases and source locators that identify exactly one
supplied span, then runs the same citation and semantic-output validation.
The DeepSeek Chat Completions API documents JSON object mode for
`response_format`.
New Virginia Qwen Max recordings use strict JSON Schema for review. Existing
replays use their recorded review format. Other evaluation transports default
to JSON object mode.
