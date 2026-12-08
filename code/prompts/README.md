# Prompts

Every prompt is one text file in this folder. No prompt is written inside the code.

| File | What it is for | Used by | Tested in | Status |
|---|---|---|---|---|
| `system.txt` | System message: the persona and two key principles | every model call | not varied | current |
| `judge.txt` | The judge prompt: text, question, options, five answer lines | every experiment | not varied (approved design, 2026-11-16) | current |
| `query.txt` | The agent writes its own search query | Stage A, experiments 3 to 5 | Step 2 | current |
| `query_options.txt` | The search query, written while seeing the answer options | Step 6, every model (first answers of experiments 3 to 5) | Steps 2 and 3 | chosen by the team for the final test (2026-11-17) |
| `query_per_option.txt` | One search query per answer option | Step 2 only | Step 2 | candidate |
| `research_query.txt` | The query of the second search | experiments 3b and 5 | not varied | current |
| `review_revision.txt` | Revision round between the two agents | experiments 4 and 5 | Step 4 | current |
| `review_research.txt` | Revision round with a new search | experiment 5 | Step 4 | current |
| `review_arbiter.txt` | The arbiter decides between the two agents | experiments 4 and 5 | Step 4 | current |

Status: **current** = what the code uses now, **candidate** = being tested, **approved** = chosen by a step and
written in `configs/decisions.yaml`.

Which judge prompt a run uses is set by `judge_prompt` in its settings (default: `judge`).

Which query prompt the search uses: Steps 2 and 3 tested them (`configs/decisions.yaml`); the final test uses the one of its
chosen search (`configs/steps/step6_final_test.yaml`).
