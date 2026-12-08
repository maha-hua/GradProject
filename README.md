---
title: Checklist Verifier
emoji: ✅
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Checklist verification with retrieval and LLM agents

Graduation project, University of Jeddah. A system that checks whether a document reports each item of a
checklist, and returns the answer with the sentences it relied on. Tested on two fields:
clinical-trial papers (SPIRIT-CONSORT-ELM) and non-disclosure agreements (ContractNLI).

```
code/    the research code: data loaders, search, agents, experiments, evaluation (see code/README.md)
demo/    the demo page: one question on one test document, live, next to the expert's answer (see demo/README.md)
```

Run the demo without any key or cost:

```
pip install -r code/requirements.txt -r demo/requirements.txt
python demo/server.py --mock
```

## Data

`demo/data/` holds the test split only, built by `demo/build_pack.py`.

- ContractNLI (Koreeda and Manning, 2021), Hitachi America, Ltd., CC BY 4.0: `demo/data/legal/LICENSE` and `TERMS`.
- SPIRIT-CONSORT-ELM (Jiang et al., 2026): used under the terms of its authors.
