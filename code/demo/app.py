"""
STEP 7 — the demo page (Gradio, the same tool as Das et al.). The logic is in demo/pipeline.py.

    python demo/app.py --shared <path to GradProject-shared>            # opens http://127.0.0.1:7860
    python demo/app.py --shared <...> --share                           # also a public link (Colab)
    python demo/app.py --shared <...> --mock                            # fake models, no cost (try the page)
    python demo/app.py --shared <...> --env_file <path to .env>         # a file with DEEPINFRA_API_KEY=...

The key is read from the environment (Colab Secrets, or a .env file kept OUTSIDE the shared folders).
"""
import argparse
import html
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr                                # noqa: E402

from demo import pipeline as P                     # noqa: E402

COLAB = "/content/drive/MyDrive"
INTRO = """# Checklist verification with retrieval and agents — demo
Upload a document. The system finds out what kind of document it is, answers the checklist questions, and shows
for every answer the sentences it relied on, a short rationale, how the answer was decided, and what it cost.

**What this page does not do.** A new document has no expert answers, so nothing here is marked right or wrong.
The system was tested on two fields only (clinical-trial papers and non-disclosure agreements). A document from
another field is answered with the same code and your own questions, but its quality there was not measured.
"""
CSS = "mark{background:#ffe08a;padding:0 2px} .doc{max-height:480px;overflow:auto;line-height:1.6} .sid{color:#888}"


def read_env_file(path):
    """KEY=VALUE lines -> environment variables (lines starting with # are skipped)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def document_html(units, cited=()):
    """The whole document, the evidence sentences of the chosen question highlighted."""
    cited, out = set(cited), []
    for u in units:
        text = html.escape(u["text"])
        if u["heading"]:
            out.append(f"<p><b>{text}</b></p>")
        elif u["uid"] in cited:
            out.append(f"<mark id='s{u['uid']}'><span class='sid'>[S{u['uid']}]</span> {text}</mark> ")
        else:
            out.append(f"<span class='sid'>[S{u['uid']}]</span> {text} ")
    return "<div class='doc'>" + "".join(out) + "</div>"


def details_md(r):
    """Everything about one question."""
    lines = [f"### {r['n']}. {r['question']}", f"**Answer:** {r['answer_text']}",
             f"**How it was decided:** {r['path_label']}"]
    if r["rule"]:
        lines.append(f"**Fixed rule applied:** {r['rule']} (the models answered: {r['answer_before_rules']})")
    lines.append(f"**Rationale:** {r['rationale'] or 'none'}")
    lines.append("**Evidence:**" if r["evidence"] else "**Evidence:** none")
    lines += [f"- `S{e['uid']}` {e['text']}" for e in r["evidence"]]
    for name, a in r["agents"].items():
        line = f"**{name}** searched for “{a['query']}” and answered **{a['answer']}**: {a['rationale'] or 'no rationale'}"
        if "revised_answer" in a:
            again = f", searched again for “{a['second_query']}”" if a.get("second_query") else ""
            line += f"  \nAfter seeing the other agent{again}: **{a['revised_answer']}**: {a['revised_rationale'] or ''}"
        lines.append(line)
    if r["arbiter"]:
        lines.append(f"**Arbiter:** **{r['arbiter']['answer']}**: {r['arbiter']['rationale'] or ''}")
    lines.append(f"**Cost of this question:** ${r['cost_usd']:.5f} ({r['calls']} model calls, "
                 f"{r['in_tokens']} tokens in, {r['out_tokens']} out, {r['seconds']} s)")
    return "\n\n".join(lines)


def summary_md(result):
    d, s, t = result["document"], result["system"], result["total"]
    lines = [f"**{d['name']}** | {d['kind_label']} | {d['sentences']} sentences | {s['label']}",
             f"**Total cost: ${t['cost_usd']:.4f}** for {t['questions']} questions "
             f"(${t['cost_usd'] / max(1, t['questions']):.5f} per question) | {t['calls']} model calls | "
             f"{t['seconds']} s",
             f"Search: {s['search']} | models: {', '.join(s['models'].values())}"]
    if s["mock"]:
        lines.append("**MOCK RUN: the answers are fake (page test only).**")
    if not s["measured_in_research"]:
        lines.append("**Not measured:** this kind of document is outside the two tested fields.")
    lines += [f"⚠ question {e['item_id']}: {e['error']}" for e in result["errors"]]
    return "\n\n".join(lines)


def build(demo, examples_dir):
    S = demo.settings
    kind_choices = [(k["label"], key) for key, k in S["kinds"].items()]
    system_choices = [(s["label"], key) for key, s in S["systems"].items()]

    def read(doc_file, pasted):
        """Step 1: read the text and recognise the kind (one cheap call)."""
        if doc_file:
            text, warn = P.read_text(doc_file)
            name = os.path.basename(doc_file)
        else:
            text, warn, name = pasted or "", "", "pasted text"
        if not text.strip():
            raise gr.Error("Upload a document or paste its text first.")
        kind, cost, _ = demo.detect(text)
        n = len(P.make_document(text, kind).units)
        note = (f"Read **{name}**: {n} sentences. Recognised as **{S['kinds'][kind]['label']}** "
                f"(cost ${cost:.5f}). Change it below if this is wrong." + (f"\n\n⚠ {warn}" if warn else ""))
        if kind == "other":
            note += "\n\nThis kind has no standard checklist: upload a questions file."
        return {"text": text, "name": name, "detect_cost": cost}, gr.update(value=kind), note

    def answer(state, kind, system, questions_file, doc_type, keep, progress=gr.Progress()):
        """Step 2: answer every question."""
        if not state:
            raise gr.Error("Read a document first (step 1).")
        try:
            items = demo.items(kind, questions_file)
        except ValueError as e:
            raise gr.Error(str(e))
        doc = P.make_document(state["text"], kind, doc_type=(doc_type or "").strip() or None, name=state["name"])
        progress(0, desc=f"{len(items)} questions")
        result = demo.run(doc, kind, items, system, detect_cost=state["detect_cost"],
                          progress=lambda n, total, spent: progress(n / total, desc=f"{n}/{total} | ${spent:.4f}"))
        if keep and examples_dir:
            P.save_example(result, examples_dir)
        return show(result) + (gr.update(choices=P.list_examples(examples_dir)),)

    def show(result):
        if not result["rows"]:
            raise gr.Error("No question was answered: " + "; ".join(e["error"] for e in result["errors"]))
        xlsx = os.path.join(tempfile.mkdtemp(), os.path.splitext(result["document"]["name"])[0] + "_answers.xlsx")
        P.to_excel(result, xlsx)
        first = result["rows"][0]
        return (result, summary_md(result), P.table(result), details_md(first),
                document_html(result["document"]["units"], [e["uid"] for e in first["evidence"]]), xlsx)

    def pick(result, evt: gr.SelectData):
        """A click on a line of the table: that question's details and its evidence in the text."""
        r = result["rows"][evt.index[0]]
        return details_md(r), document_html(result["document"]["units"], [e["uid"] for e in r["evidence"]])

    def open_example(name):
        if not name:
            raise gr.Error("Choose a saved result first.")
        return show(P.load_example(examples_dir, name))

    with gr.Blocks(title="Checklist verification demo") as page:
        gr.HTML(f"<style>{CSS}</style>")
        gr.Markdown(INTRO + ("\n**MOCK MODE: fake models, the answers mean nothing.**" if demo.mock else ""))
        state, result = gr.State(), gr.State()
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 1. The document")
                doc_file = gr.File(label="Document (.txt, .md, .pdf, .docx)", type="filepath",
                                   file_types=[".txt", ".md", ".pdf", ".docx"])
                pasted = gr.Textbox(label="or paste the text", lines=4)
                read_btn = gr.Button("Read the document", variant="primary")
                note = gr.Markdown()
            with gr.Column():
                gr.Markdown("### 2. The questions and the system")
                kind = gr.Dropdown(kind_choices, value="medical_results", label="Kind of document (recognised, can be changed)")
                questions_file = gr.File(label="Your own questions (optional; .csv or .xlsx with the columns: "
                                               "question, options separated by |, instruction, type, empty_option)",
                                         type="filepath", file_types=[".csv", ".xlsx"])
                doc_type = gr.Textbox(label="Document type shown to the model (only for 'Other')", value="")
                system = gr.Dropdown(system_choices, value=S["default_system"], label="Who answers")
                keep = gr.Checkbox(label="Keep this result as a saved example", value=False, visible=bool(examples_dir))
                run_btn = gr.Button("Answer the questions", variant="primary")
        with gr.Accordion("Saved results (shown without calling any model)", open=False, visible=bool(examples_dir)):
            example = gr.Dropdown(P.list_examples(examples_dir), label="Saved result")
            example_btn = gr.Button("Show it")
        summary = gr.Markdown()
        table = gr.Dataframe(label="Answers (click a line to see its evidence)", interactive=False, wrap=True)
        with gr.Row():
            details = gr.Markdown()
            text = gr.HTML(label="Document")
        xlsx = gr.File(label="Download the result (Excel)")

        shown = [result, summary, table, details, text, xlsx]
        read_btn.click(read, [doc_file, pasted], [state, kind, note])
        run_btn.click(answer, [state, kind, system, questions_file, doc_type, keep], shown + [example])
        example_btn.click(open_example, [example], shown)
        table.select(pick, [result], [details, text])
    return page


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--shared", default=os.path.join(COLAB, "GradProject-shared"),
                   help="the GradProject-shared folder (the data and the checklists)")
    p.add_argument("--examples", default=os.path.join(COLAB, "GradProject-v1.1", "results", "step7_demo", "examples"),
                   help="where saved results are kept ('' = off)")
    p.add_argument("--env_file", default=None, help="a file with DEEPINFRA_API_KEY=... (keep it outside Drive)")
    p.add_argument("--mock", action="store_true", help="fake models, no cost")
    p.add_argument("--share", action="store_true", help="public link (needed on Colab)")
    p.add_argument("--port", type=int, default=None)
    a = p.parse_args(argv)
    if a.env_file:
        read_env_file(a.env_file)
    if not os.path.isdir(a.shared):
        raise SystemExit(f"data folder not found: {a.shared}  (pass --shared <path to GradProject-shared>)")
    page = build(P.Demo(a.shared, mock=a.mock), a.examples)
    page.queue().launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
