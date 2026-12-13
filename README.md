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

The aggregate figures summarize a separate local evaluation. This repository includes the public replay and research workflow. The Qwen runner, held-out grading data, frozen paper snapshots, and raw evaluation logs are retained separately, so a clone cannot reproduce the reported pilot scores. The figures refer to the original frozen run. The current app uses generic live synthesis and audit prompts and removes example-specific ranking boosts and domain aliases. Its retrieval and review behavior has not been re-evaluated against the held-out set. The context builder recognizes both `html_context_v1` and `html_context_v2` labels. Opening or reviewing a saved run still requires its stored retrieval snapshot to match the current rules. Runs created with older ranking rules may fail this check. Keep the old record and create a new run with the same paper and question to retrieve evidence again. Camera and time control remain the supported automatic discovery topics. The scripted workshop example is separate from live synthesis.

## Known limitations

- Retrieval missed 12 of 20 annotated task anchors. Two open tasks emitted no candidates.
- The small pilot contains related claims from the same papers. Headline fixed-statement scores do not estimate whole-workflow research quality.
- The replay links out to source passages. It ships selected structured fields and verdict states rather than paper snapshots or raw provider traces.

## Roadmap

Use the four reserved papers for a future independent evaluation and measure human review time before making any productivity claims.

See [deployment notes](DEPLOYMENT.md) for hosting and safety boundaries.

## Third-party notices

The vendored K-Dense paper-lookup Atom parser is distributed under its [MIT license](vendor/paper_lookup/LICENSE). The replay links to research papers on arXiv and includes short project-written source summaries. Paper snapshots and figures are kept outside the release.
