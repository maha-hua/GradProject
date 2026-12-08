# GradProject v1.1

Checklist verification with retrieval and multiple agents, on two datasets
(medical: SPIRIT-CONSORT-ELM, legal: ContractNLI). This version follows the structure
agreed in the decisions log ("v1.1 structure").

## Start here

- The final results: `results/step6_final_test/excel/final_summary.xlsx` (Qwen, Glimmer, DeepSeek) and
  `results/analysis/results_all_runs.xlsx` (every run, Claude included).
- Every table and plot is rebuilt for free from the saved raw files, with no model call (rule 1 below); the
  exceptions are listed in `results/README.md`. For the final test the notebook is `step6_results_to_excel`.
- The free tests below check the code without any cost.

## Rules of this code

1. **Running and reporting are separate.** A run (paid) only writes raw files. Reports (free) read the
   raw files and write the Excel files and plots, so a table or plot can be redesigned without re-running.
2. **One settings file controls everything:** `configs/base.yaml` (+ `medical.yaml`, `legal.yaml`).
   No number is written inside the code.
3. **Each experiment is a small file** that combines shared parts (search, agent, arbiter).
4. **A new search method = one change in `retrieval/` and one line in the settings.**
5. **Each prompt is its own text file** in `prompts/`.
6. **Every results folder keeps the settings it ran with.**
7. **Notebooks are run buttons only.** The logic lives in the `.py` files.
8. **v1.0 was moved, not rewritten.** Loaders, agents and metrics are the v1.0 code in a new layout, except the
   computation of sensitivity and specificity (see the note on Step 0 in `results/README.md`).

## Folders

The code has two layers: the **parts** every experiment shares, and the **steps** of the plan, which use them.

```
code/
│   ── the parts (shared by everything) ──
├── data/           dataset loaders: one shape (document, question, task) for both datasets
├── core/           data shapes, config loading, paths, the resumable task runner, decisions file, dev sample
├── retrieval/      the search pipeline; legacy_v10.py is a frozen copy of the v1.0 retriever (used only to compare)
├── agents/         model client (the only place that calls a model), agent, re-search, revision, arbiter
├── prompts/        one text file per prompt
├── experiments/    stage_a + exp1 ... exp5 = the six architectures
│                   step1_reasoning, step2_queries, step3_answer = tasks used only by the development steps
│   ── the steps (the plan) ──
├── configs/        base.yaml, medical.yaml, legal.yaml (settings)
│                   steps/*.yaml = the design of each step, written BEFORE its run
│                   decisions.yaml = the result of each step (written by the notebooks, do not edit)
│                   dev_sample.yaml = the development documents (drawn once, do not edit)
├── evaluation/     stepX.py = the logic of each step; metrics, rules, paired intervals, Excel writers
├── notebooks/      run buttons, one per step (the logic lives in the .py files)
├── demo/           the demo page (Gradio), Step 7
├── tests/          free tests (fake models, synthetic data)
└── run.py          one entry point for a single experiment from the command line
```

Older entry points, kept because `tests/test_smoke.py` uses them: `evaluation/report.py` and `evaluation/stats.py`.
The steps use `evaluation/paired.py` and their own `stepX.py` instead.

## The steps

Every step has the same five pieces. A step refuses to start until the steps before it have passed (`decisions.yaml`).

| Step | Design (`configs/steps/`) | Logic (`evaluation/`) | Notebook (`notebooks/`) | Results (`results/`) |
|---|---|---|---|---|
| 0. Check the basics | `step0_check_basics.yaml` | `step0_check.py` | `step0_check_basics`, `step0_results_to_excel` | `step0_check/` |
| 1. Qwen thinking on or off | `step1_qwen_thinking.yaml` | `step1.py` | `step1_qwen_thinking` | `step1_qwen_thinking/` |
| 2. Which search finds the evidence | `step2_search.yaml` | `step2.py` | `step2_search`, `step2_search_legal_only` | `step2_search/` |
| 2b. The same, measured by meaning | `step2b_semantic.yaml` | `step2b.py` | `step2b_semantic` | `step2b_semantic/` |
| 3. Does the search change the answer | `step3_search_effect.yaml` | `step3.py` | `step3_search_effect_on_answers` | `step3_search_effect/` |
| 6. The final test (test split) | `step6_final_test.yaml` | `step6.py` | `step6a_...`, `step6b_...`, `step6c_...`, `step6_results_to_excel` | `step6_final_test/` |
| 6. The final test: Claude Haiku and Sonnet | (as Step 6) | `claude_runs.py`, `step6.py` | `run_1_haiku_all`, `run_2_sonnet_medical`, `run_3_sonnet_legal_anthropic` | `step6_claude/`, `analysis/` |
| 7. The demo | `demo.yaml` | `demo/` | `step7_demo` | (none) |
| Analysis of the final results (free) | (none) | `diagnostics.py` | `results_analysis/analysis_1_core`, `results_analysis/analysis_2_rest_and_manual` | `analysis/` |
| Report figures (free) | (none) | `step6.py`, `paired.py`, `diagnostics.py` | `report_figures` | `report_figures/` |

Early development, before Step 2: `evaluation/retrieval_tests.py` and `evaluation/retrieval_analysis.py`
(notebooks `dev1_retrieval_tests`, `dev2_retrieval_analysis`, results in `results/development/`).

## Where the data and the results are

The code runs on Google Colab with this layout on Google Drive (`MyDrive/`):

```
GradProject-shared/data/medical/   Dataset.csv, Questions.csv, sentences.csv   (SPIRIT-CONSORT-ELM + SPIRIT-CONSORT-TM)
GradProject-shared/data/legal/     train.json, dev.json, test.json             (ContractNLI, official release)
GradProject-v1.1/code/             this folder
GradProject-v1.1/results/          written by the code
```

The data is read only and is not part of this folder. The paths are the defaults of `run.py` and of each
`evaluation/stepX.py`; outside Colab, pass `--shared` and `--results` (or `out_dir`).

The Claude notebooks (`run_1_haiku_all`, `run_2_sonnet_medical`, `run_3_sonnet_legal_anthropic`), the two
`results_analysis` notebooks and `report_figures` point to a Drive folder named `GradProject-v1.2`; the other
notebooks point to `GradProject-v1.1`. To run a notebook, change that folder name in its first cells to your own
folder.

## Setup

```
pip install -r requirements.txt
```

The paid runs read their API keys from environment variables: `DEEPINFRA_API_KEY` (Qwen, Glimmer, DeepSeek) and
`ANTHROPIC_API_KEY` (Claude).

## Free checks (run these first, anywhere)

```
python tests/test_retrieval.py
python tests/test_smoke.py
python tests/test_step1.py      # and test_step2, test_step3, test_step6, test_demo
```

## Early development: search tests (free, need a GPU for the search models)

These came before Step 2 and are kept for the record. The search used in the final test was chosen by
Steps 2 and 3 (see `configs/decisions.yaml`), not by the rule in this section.

```
# 1. prove that search test 0 equals the v1.0 retriever, on 2 documents
python evaluation/retrieval_tests.py run --dataset medical --split train --tests test0_current --limit_docs 2 --check_v10

# 2. all tests on the train split
python evaluation/retrieval_tests.py run --dataset medical --split train
python evaluation/retrieval_tests.py run --dataset legal   --split train

# 3. rebuild the Excel summary and the plot from the raw files (free, any time)
python evaluation/retrieval_tests.py report --dataset medical --split train
```

Output: `results/development/retrieval_tests/{dataset}/{split}/summary.xlsx`, `recall.png`,
and one folder per test with `rows.jsonl` (raw) and `config_used.yaml`.

Search test 3 with model-written queries costs a little. The estimate is printed first; nothing runs without `--yes`:

```
python evaluation/retrieval_tests.py write-queries --dataset medical --split train --model qwen --limit_docs 20
python evaluation/retrieval_tests.py run --dataset medical --split train --tests test3_model_query --limit_docs 20
```

## Choosing the winner (written before running, decision 7)

The winner is the test with the highest share of expert evidence found **per question**, and it must improve
on both datasets. On a tie, the cheaper one (fewer sentences shown). The best setting is confirmed once on the
validation split, then written into `configs/base.yaml`. The test split is never used for this.

## Step 6: the final test (2026-11-17)

Every experiment on the **test** split, once, with the search chosen by the team (search 6 of Step 2). Nothing is
copied from v0 or v1.0. Design: `configs/steps/step6_final_test.yaml` (written before the run). Logic:
`evaluation/step6.py`. Free test: `python tests/test_step6.py`.

| Notebook | What it runs | Depends on |
|---|---|---|
| `step6a_expert_evidence_and_full_document` | experiment 1 (Qwen, Glimmer, DeepSeek), then experiment 2 with the best of them (a written rule, per dataset) | nothing |
| `step6b_single_agent_search` | experiment 3 and 3b (the three models) | nothing |
| `step6c_two_agents` | experiments 4 and 5 (Qwen + Glimmer, arbiter DeepSeek) | the first answers saved by 6b |
| `step6_results_to_excel` | free: every answer file to Excel, the combined table, the comparisons, the plots | whatever is saved |

6a and 6b can run at the same time in two sessions. Each notebook has its own cost cap and its own run log.

Where the results are (`results/step6_final_test/`):

```
excel/   final_summary.xlsx                          every experiment in one table per dataset + the comparisons
         step6a_summary.xlsx, step6b_..., step6c_... the same, for one notebook
         <dataset>_exp1_expert_evidence_answers.xlsx one file per experiment and dataset (every question, every model)
         ..._exp2_full_document_..., exp3_single_agent, exp3b_single_agent_research, exp4_two_agents, exp5_two_agents_research
plots/   step6a_*, step6b_*, step6c_*, step6_all_*   metrics (four panels) and cost per question, 300 dpi
raw/     stage_a/ and one folder per experiment      the jsonl files the code reads
```

What changed in the shared code for Step 6:

| File | Change | Why |
|---|---|---|
| `agents/agent.py` | the agent's query prompt is a setting (`query_prompt`); without it, the v1.0 prompt | the chosen search writes its query while seeing the answer options |
| `experiments/stage_a.py` | saves which query prompt was used | every result shows how its query was written |
| `run.py` | `--model qwen|glimmer|deepseek` for the single-agent experiments | Glimmer and DeepSeek on experiments 1, 2, 3, 3b |

`configs/base.yaml` is unchanged: Step 6 applies the chosen search to every run through its settings, and each
results folder keeps the settings it ran with.

## The Claude models in the final test (2026-12-01 to 2026-12-03)

Claude Haiku 5.5 and Claude Sonnet 5.5 run on the same test split with the same code, prompts and search as the
other models (`evaluation/step6.py`). As single models they run experiments 1, 3 and 3b. As the arbiter they
replace DeepSeek in experiments 4 and 5: the saved answers of Qwen and Glimmer are reused, so the arbiter is the
only change. Claude 5.5 accepts no temperature setting, so these runs use the API's default sampling.
The three notebooks are independent. Details: `evaluation/claude_runs.py`. Results: `results/step6_claude/` (raw)
and `results/analysis/` (tables and plots).
