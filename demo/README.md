# Checklist Verifier: the demo

A web page that answers **one checklist question on one test document, live**, and puts the
expert's answer and evidence next to it. It runs the same code as the final test (`code/`): the same search,
prompts and fixed rules. Nothing here is new research logic.

The three pages:

1. **Set up**: dataset, a document of the test split, one of its questions, and who answers.
2. **Answer**: the model's answer and the sentences it cited, against the expert's answer and the sentences
   the expert marked. A sentence that is in one side and not in the other is marked.
3. **Cost & history**: the real cost of the question (tokens, calls, dollars), what was spent in this
   session, and every question asked so far (Export = CSV).

## Who answers

The default is the winner by cost against performance in the report (Section 4.2.10):

| dataset | default | test score | cents per question |
|---|---|---|---|
| medical | one Qwen agent with the search (experiment 3) | F1 0.769 | 0.061 |
| legal | one DeepSeek agent that searches again (experiment 3b) | Accuracy 0.802 | 0.056 |

Every other system of the final test can be picked under "More models" (Glimmer, Claude Haiku and Sonnet, the
two-agent systems of experiments 4 and 5). Their measured scores and costs are in `systems.yaml`.

A medical question that depends on another one (for example `32b. [If 32a=No]`) also answers its parent
question first, because fixed rule B needs the parent's answer. Its cost is included.

## Files

```
demo/
├── server.py        the web server and its small API
├── engine.py        answers one question with the code of the final test
├── history.py       the request history, shared by everyone, kept in a private Hugging Face dataset
├── systems.yaml     every setting: systems, defaults, measured scores, spending limit
├── build_pack.py    builds data/ (the test split only) from the full datasets
├── build_index.py   builds data/index/: the search embeddings of every test document, made once
├── test_demo.py     free test: fake models, synthetic data
├── web/             the page (index.html, style.css, app.js)
└── data/            the test split (built by build_pack.py)
```

## Run it

```
pip install -r code/requirements.txt -r demo/requirements.txt
python demo/server.py --mock        # fake models, no key, no cost: try the page
python demo/server.py               # real models: http://127.0.0.1:7860
```

The keys are read from the environment only, never from a file in the repository:

- `DEEPINFRA_API_KEY`: Qwen, Glimmer, DeepSeek
- `ANTHROPIC_API_KEY`: Claude Haiku and Sonnet (optional; without it they are greyed out)

Speed: the search embeds a whole document before its first question, which takes minutes on a small CPU.
`data/index/` holds those embeddings for every test document (same model, same text, full precision), so a
question only pays for its own search and model calls. Run `python demo/build_index.py` again after any change
to the data or the search settings; a document without a matching file is embedded live, as before.
`/api/status` shows what the server measured at start.

The request history (page 3) is the same for everyone who opens the page. With a Hugging Face token in the
secret `HF_TOKEN`, it is also kept in the private dataset `<space owner>/checklist-verifier-history` (or the
repository named in the variable `HISTORY_REPO`), so it survives a restart. Without a token it lasts until the
server restarts. `/api/status` says which.

The server stops answering once it has spent `spend_cap_usd` (in `systems.yaml`) since it started.

## Online (Hugging Face Spaces)

The demo is online at https://huggingface.co/spaces/uj-checklist-team/checklist-verifier. Every push to `main` is copied
there by `.github/workflows/sync_space.yml`, and the Space rebuilds itself.

The `Dockerfile` at the top of the repository runs the demo on any server. On Hugging Face Spaces: a new
Space of type Docker, this repository's files, and the keys under Settings, Variables and secrets.
