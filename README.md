# Checklist verification with retrieval and LLM agents

Graduation project, University of Jeddah. A system that checks whether a document reports each item of a
checklist, and returns the answer with the sentences it relied on. Tested on two fields:
clinical-trial papers (SPIRIT-CONSORT-ELM) and non-disclosure agreements (ContractNLI).

```
code/              the research code: data loaders, search, agents, experiments, evaluation (see code/README.md)
code/notebooks/    one notebook per step of the experiments, with their saved outputs and plots
results/           every result: raw answers, Excel tables and plots of each step, and the report figures (see results/README.md)
demo/              the demo page: one question on one test document, live, next to the expert's answer (see demo/README.md)
```

Online demo: https://huggingface.co/spaces/uj-checklist-team/checklist-verifier

Run the demo without any key or cost:

```
pip install -r code/requirements.txt -r demo/requirements.txt
python demo/server.py --mock
```

## Data

`demo/data/` holds the test split only, built by `demo/build_pack.py`.

- ContractNLI (Koreeda and Manning, 2021), Hitachi America, Ltd., CC BY 4.0: `demo/data/legal/LICENSE` and `TERMS`.
- SPIRIT-CONSORT-ELM (Jiang et al., npj Digital Medicine, 2026), CC BY 4.0: data and code at https://osf.io/kznx4/.
