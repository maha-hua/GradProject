# Report figures

PNG (300 dpi) in `png/`, vector PDF in `pdf/`. Colour = experiment, marker = model; Claude figures (C*) use colour = model family.

## dev1_step1_thinking

Step 1: Qwen with thinking off (filled) and on (open) on the development sample, expert evidence given (main metric with its 95% interval and the cost per question).

Source: results/step1_qwen_thinking/excel/step1_summary.xlsx

## dev2_step2_recall

Step 2: share of the expert's sentences returned by each search method (development sample, mean of the three query writers, 95% interval). Filled: the two methods taken to Step 3; dashed line: the baseline.

Source: results/step2_search/excel/step2_summary.xlsx

## dev3_step2_by_evidence_size

Step 2: share of the expert's sentences returned, by the length of the expert's evidence (development sample, mean of the three query writers).

Source: results/step2_search/excel/step2_summary.xlsx (sheets "by size")

## dev4_step2b_exact_vs_semantic

Step 2b: share of the expert's evidence found, counted word for word (open) and by meaning (filled), for each search method (development sample, mean of the three query writers).

Source: results/step2b_semantic/excel/step2b_summary.xlsx

## dev5_step3_search_effect

Step 3: Qwen's answers on the development sample with each search (main metric with its 95% interval; text: difference against the baseline search with its paired 95% interval).

Source: results/step3_search_effect/excel/step3_summary.xlsx

## fig1_main_metric

Final test: main metric of every system with its 95% interval (medical F1, legal accuracy), for the three open models and Claude Haiku and Sonnet 5.5. Dashed line: the best single agent with search (Experiment 3). Experiment 2 uses the best open model of Experiment 1 in each dataset. In Experiments 4 and 5 the same two agents (Qwen and Glimmer) are judged by different arbiters. Claude used the same pipeline with the API default sampling (Claude 5.5 accepts no temperature 0).

Source: open models: results/step6_final_test/excel/final_summary.xlsx; Claude: results/step6_claude/raw, intervals computed in this notebook with evaluation/paired.py (same draws as Step 6)

## fig2_paired_comparisons

Final test: paired comparisons on the main metric (difference b − a with its 95% paired interval), for the open models and the same comparisons for Claude Haiku and Sonnet. Filled: the interval excludes zero; open: not significant. Colour: the experiment of system b. No correction for multiple comparisons.

Source: open models: results/step6_final_test/excel/final_summary.xlsx (sheet "comparisons"); Claude rows: computed in this notebook with evaluation/paired.py (same draws as Step 6)

## fig3_cost_vs_metric

Final test: main metric against the LLM API cost per question (all model calls of the system, log scale), open models and Claude. In Experiments 4 and 5 the marker is the arbiter (diamond = DeepSeek, triangle down = Claude Haiku, star = Claude Sonnet); the two agents are always Qwen and Glimmer.

Source: open models: final_summary.xlsx (cost_per_question_cents); Claude: diagnostics.results_table (cents per question)

## fig14_cost_performance_frontier

Final test: cost–performance Pareto frontier (Experiment 1 excluded; cost per question on a log scale). Grey: systems for which a cheaper system is at least as good. The line joins the frontier systems, and the ring marks the winner by the rule of Section 3.2.8: among the systems without Claude Sonnet, which is a higher-priced reference, the cheapest on their frontier whose paired difference from the best of them includes zero. Colour = experiment, marker = model (in Experiments 4 and 5, the arbiter).

Source: open models: final_summary.xlsx; Claude: results/step6_claude/raw (cell B0); paired differences with evaluation/paired.py (same draws as Step 6)

## fig4_evidence_returned_vs_correct

Final test, Experiment 3 (questions with expert evidence): share of correct answers when the search returned none, some or all of the expert's sentences (n = questions in each group).

Source: results/step6_final_test/excel/final_summary.xlsx (sheet "found but not counted")

## fig5_two_agents_paths

Final test: how the two agents settled each question (answers before the fixed rules), and how often the arbiter chose the correct answer in its cases.

Source: results/step6_final_test/excel/final_summary.xlsx (sheet "two agents")

## fig6_arbiter_vs_simple_rules

Final test: share of correct answers when exactly one agent was right, for the arbiter and for three simple rules (95% interval by trial or contract; questions decided by a fixed rule left out).

Source: results/analysis/core_analyses_1_3_5.xlsx (sheets "1_arbiter_medical", "1_arbiter_legal")

## fig7_revision_fixed_vs_broken

Final test: answers the revision round fixed (wrong to right) and broke (right to wrong), per agent (questions decided by a fixed rule left out).

Source: results/analysis/core_analyses_1_3_5.xlsx (sheets "3_revision_medical", "3_revision_legal")

## fig8_fixed_rules_medical

Final test, medical: F1 before (open) and after (filled) the two fixed rules, with the number of answers each rule changed. On the legal data the rules changed at most one answer per run.

Source: results/step6_final_test/excel/final_summary.xlsx (sheet "results medical")

## fig9_errors_by_evidence_seen

Final test: share of wrong answers by how much of the expert's evidence the model saw (95% interval by trial or contract).

Source: results/analysis/core_analyses_1_3_5.xlsx (sheets "5_seen_medical", "5_seen_legal")

## fig10_manual_error_analysis

Manual error analysis: causes of 60 wrong answers of the proposed system (Experiment 5), 30 per dataset.

Source: results/analysis/manual_sample.xlsx (sheet "cases", column "category")

## fig11_model_comparisons

Paired differences between Claude and each open model in the same experiment (Experiments 1, 3 and 3b), and between a Claude arbiter and the DeepSeek arbiter (Experiments 4 and 5), with 95% paired cluster-bootstrap intervals; filled = the interval excludes 0. No correction for multiple comparisons.

Source: computed in this notebook (evaluation/paired.py, same draws as Step 6); table in claude_paired_comparisons.csv

## fig12_cannot_tell

Medical: share of questions answered "Cannot tell" by each model in Experiments 1 and 3 (after the fixed rules); the experts never chose this option.

Source: computed in this notebook from the saved predictions

## fig13_claude_stability

Share of answers that changed when Claude was asked the same 100 questions again (Experiment 1; Claude 5.5 does not accept temperature 0).

Source: results/step6_claude/raw/exp1_gold/*/<model>_rerun (Dg.stability)

