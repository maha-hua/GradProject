# results

Written by the code. Do not edit by hand. Every Excel file and plot can be rebuilt for free from the `raw/` files
(the `*_results_to_excel`, `results_analysis` and `report_figures` notebooks), except the labels in
`analysis/manual_sample*.xlsx`, which were written by hand. So the `raw/` folders and their file names must stay
exactly as they are.

```
step0_check/            Step 0: the v1.0 answers re-evaluated with the v1.1 code (excel/, plots/, step0_summary.xlsx)
step1_qwen_thinking/    Step 1: Qwen with thinking off and on, development sample
step2_search/           Step 2: the seven search methods, exact count of the expert's sentences
step2b_semantic/        Step 2b: the same search results, measured by meaning (RAGAS context recall)
step3_search_effect/    Step 3: the effect of the search on the answers, development sample
step6_final_test/       THE FINAL RESULTS: every experiment on the test split
step6_claude/           the final test with Claude Haiku and Sonnet, as single models and as the arbiter (raw/, run logs)
analysis/               the analyses of the final results, the table of every run (Claude included), the manual sample
report_figures/         the figures used in the report and their captions (png/ for Word, pdf/ for Overleaf)
development/            early search tests and their analysis, before Step 2 (not final results)
run_log.csv             one line per run: date, step, model, questions, errors, cost, minutes
```

Inside each step folder:

```
raw/      the files the code reads (predictions.jsonl / rows.jsonl, config_snapshot.yaml, summary.json)
excel/    readable tables: <step>_summary.xlsx and one answers file per experiment and dataset
plots/    figures, 300 dpi
```

Exceptions: `step0_check/` has no `raw/` (it re-evaluates the v1.0 answers, which are not in this folder), and
`step6_claude/` has no `excel/` or `plots/` (its tables and plots are in `analysis/`). In `analysis/`,
`results_all_runs.xlsx` is the complete table of every run (42 runs, written by `run_3_sonnet_legal_anthropic`; Experiment 2, the full document, is not in it: its two runs are in
`step6_final_test/excel/final_summary.xlsx`);
`results_all_runs_medical.xlsx` and `results_all_runs_medical_legal.xlsx` are earlier, partial copies of it
(21 and 37 runs). `manual_sample.xlsx` holds the 60 labelled cases and `manual_sample_second_rater.xlsx` the
12 cases of the second rater (its `guide` sheet is the labelling guide).

The final results start at `step6_final_test/excel/final_summary.xlsx`.

Note on Step 0: `step0_check/step0_summary.xlsx` reports 52 values that differ from v1.0. All of them are
sensitivity or specificity (medical): the v1.1 code keeps an answer option whose score is zero and counts it as 0,
while v1.0 (the reference code of the dataset paper) leaves it out. F1, accuracy and AC1 match v1.0 on every row.
Step 0 was recorded on 2026-11-16 with 0 different values (`code/configs/decisions.yaml`); the computation of
sensitivity and specificity was changed after that date, and this workbook was rebuilt with the current code.
