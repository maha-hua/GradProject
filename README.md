# Checklist verification with retrieval and LLM agents

Graduation project, University of Jeddah.

The system reads a document and answers a checklist question about it. It gives the answer and the
sentences it used as evidence. We tested it on two kinds of documents:

- clinical-trial papers (SPIRIT-CONSORT-ELM)
- non-disclosure agreements (ContractNLI)

We compared one agent with search against two agents with an arbiter, and measured the cost of each.

## Try it

Online demo: https://huggingface.co/spaces/uj-checklist-team/checklist-verifier

Or run it on your computer with fake models (no API key, no cost):

```
pip install -r code/requirements.txt -r demo/requirements.txt
python demo/server.py --mock
```

## What is in this repository

| Folder | What it holds |
|---|---|
| `code/` | the research code: search, agents, experiments and evaluation |
| `code/notebooks/` | one notebook for each step of the experiments, with its outputs |
| `results/` | all results: answers, Excel tables and plots |
| `demo/` | the demo web page |

The final results are in `results/step6_final_test/excel/final_summary.xlsx`
and `results/analysis/results_all_runs.xlsx`.

Each folder has its own README with more detail.

## Data

`demo/data/` holds the test split only.

- ContractNLI (Koreeda and Manning, 2021), Hitachi America, Ltd., CC BY 4.0: `demo/data/legal/LICENSE` and `TERMS`.
- SPIRIT-CONSORT-ELM (Jiang et al., npj Digital Medicine, 2026), CC BY 4.0: data and code at https://osf.io/kznx4/.

## Use of AI tools

We used Claude (Anthropic), an AI assistant, to help write code and documentation and to maintain this
repository. Commits made with it show the author name "Claude". The research design, the decisions and the
review of the results are the team's own.
