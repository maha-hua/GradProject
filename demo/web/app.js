// Checklist Verifier: the page. All answers come from the server (/api/run), live.
const $ = (s) => document.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const money = (usd) => (Number(usd || 0) * 100).toFixed(3) + "¢";
const f1Name = () => (state.ds === "legal" ? "Macro-F1" : "F1");

const state = { meta: null, ds: "medical", docs: [], doc: null, questions: [], q: null, system: null,
                last: null, history: [], running: false };

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" },
                                       body: JSON.stringify(body) } : {});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `error ${r.status}`);
  return j;
}

// ------------------------------------------------------------------ pages
function show(page) {
  for (const p of ["setup", "answer", "cost"]) $("#page-" + p).hidden = p !== page;
  document.querySelectorAll(".steps button").forEach((b) => b.classList.toggle("on", b.dataset.page === page));
  window.scrollTo({ top: 0 });
}
document.querySelectorAll(".steps button").forEach((b) => b.addEventListener("click", () => show(b.dataset.page)));

// ------------------------------------------------------------------ searchable dropdown
function combo(root, { items, render, text, onPick, empty, ok = () => true }) {
  const input = root.querySelector("input"), menu = root.querySelector(".menu");
  let list = [], act = 0;
  const draw = () => {
    const f = input.value.trim().toLowerCase();
    list = input.readOnly ? items() : items().filter((x) => !f || text(x).toLowerCase().includes(f)).slice(0, 300);
    act = Math.min(act, Math.max(0, list.length - 1));
    menu.innerHTML = list.length ? list.map((x, i) => x.group
        ? `<li class="grp">${esc(x.group)}</li>`
        : `<li data-i="${i}" class="${i === act ? "act" : ""}${ok(x) ? "" : " off"}">${render(x)}</li>`).join("")
                                 : `<li class="none">${empty}</li>`;
    menu.hidden = false;
  };
  const pick = (i) => { if (list[i] && !list[i].group && ok(list[i])) { onPick(list[i]); menu.hidden = true; input.blur(); } };
  input.addEventListener("focus", () => { if (!input.readOnly) input.select(); draw(); });
  input.addEventListener("input", () => { act = 0; draw(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { act = Math.min(act + 1, list.length - 1); draw(); e.preventDefault(); }
    if (e.key === "ArrowUp") { act = Math.max(act - 1, 0); draw(); e.preventDefault(); }
    if (e.key === "Enter") { pick(act); e.preventDefault(); }
    if (e.key === "Escape") menu.hidden = true;
  });
  menu.addEventListener("mousedown", (e) => { const li = e.target.closest("li[data-i]"); if (li) pick(+li.dataset.i); });
  input.addEventListener("blur", () => setTimeout(() => (menu.hidden = true), 150));
}

combo($("#doc-combo"), {
  items: () => state.docs, text: (d) => d.label, empty: "No document",
  render: (d) => `<span>${esc(d.label)}</span><span class="muted" style="margin-left:auto">${d.sentences} sentences</span>`,
  onPick: (d) => pickDoc(d),
});
combo($("#q-combo"), {
  items: () => state.questions, text: (q) => q.num + " " + q.text, empty: "No question",
  render: (q) => `<b>${esc(q.num)}</b><span>${esc(q.text)}</span>`,
  onPick: (q) => pickQuestion(q),
});

// A conditional question ('2b. [If 2a=Yes]') needs the answer of its parent for fixed rule B.
// The parent must be asked first, on the same document with the same model; its saved answer is then used.
function savedAnswer(itemId) {
  return state.history.find((h) => h.dataset === state.ds && h.doc_id === state.doc.id &&
                                   h.system === state.system && h.item_id === itemId);
}

function pickQuestion(q, note = "") {
  state.q = q;
  const missing = (q.parents || []).filter((p) => !savedAnswer(p.id));
  if (missing.length) {
    const p = state.questions.find((x) => x.id === missing[0].id);
    const names = q.parents.map((x) => x.num).join(", ");
    return pickQuestion(p, `${q.num} depends on ${names} (fixed rule B). Ask ${p.num} first with this model, ` +
                           `then ${q.num} can be asked. The question was switched to ${p.num}.`);
  }
  $("#q-input").value = `${q.num} · ${q.text}`;
  const el = $("#q-note");
  if (note) { el.textContent = "⚠ " + note; el.className = "qnote"; el.hidden = false; }
  else if ((q.parents || []).length) {
    const saved = q.parents.map((p) => `${p.num} = ${savedAnswer(p.id).model.answer_text}`).join(", ");
    el.textContent = `✓ ${q.num} depends on ${q.parents.map((p) => p.num).join(", ")}. The saved answer (${saved}) is used for fixed rule B, at no extra cost.`;
    el.className = "qnote ok"; el.hidden = false;
  } else el.hidden = true;
  refresh();
}

combo($("#m-combo"), {
  items: () => modelItems(), text: (s) => s.label, empty: "No model", ok: (s) => s.available,
  render: (s) => {
    const m = dsMeta();
    const num = s.test_f1 != null ? `${f1Name()} ${s.test_f1.toFixed(3)} · Acc ${s.test_accuracy.toFixed(3)}<br>${money(s.usd_per_question)} / question` : "";
    return `<span class="mrow"><span>${esc(s.label)}${s.key === m.default_system ? '<span class="mdef">DEFAULT</span>' : ""}</span>
            <small>${esc(s.sub)}${s.available ? "" : " · no API key on the server"}</small></span><span class="mnum">${num}</span>`;
  },
  onPick: (s) => { state.system = s.key; drawModels(); if (state.q) pickQuestion(state.q); else refresh(); },
});

function modelItems() {
  // the default first, then single agents, then the two-agent systems
  const m = dsMeta(), all = m.systems, def = all.find((s) => s.key === m.default_system);
  const single = all.filter((s) => s.kind === "single" && s !== def), multi = all.filter((s) => s.kind === "multi" && s !== def);
  return [{ group: "Default: the winner by cost against performance" }, def,
          { group: "One agent" }, ...single, { group: "Two agents + arbiter" }, ...multi];
}

// ------------------------------------------------------------------ set up
async function init() {
  state.meta = await api("/api/meta");
  $("#mockbar").hidden = !state.meta.mock;
  $("#datasets").innerHTML = Object.entries(state.meta.datasets)
    .map(([k, d]) => `<button data-ds="${k}">${esc(d.label)}</button>`).join("");
  document.querySelectorAll("#datasets button").forEach((b) => b.addEventListener("click", () => pickDataset(b.dataset.ds)));
  await pickDataset("medical");
}

const dsMeta = () => state.meta.datasets[state.ds];
const sysOf = (k) => dsMeta().systems.find((s) => s.key === k);

async function pickDataset(ds) {
  state.ds = ds; state.doc = null; state.q = null; state.questions = [];
  state.system = dsMeta().default_system;
  document.querySelectorAll("#datasets button").forEach((b) => b.classList.toggle("on", b.dataset.ds === ds));
  $("#doc-input").value = ""; $("#q-input").value = ""; $("#q-input").disabled = true; $("#q-note").hidden = true;
  $("#q-input").placeholder = "Pick a document first";
  drawModels(); refresh();
  state.docs = await api("/api/documents/" + ds);
  $("#doc-input").placeholder = `Search ${state.docs.length} test documents…`;
}

async function pickDoc(d) {
  state.doc = d; state.q = null;
  $("#doc-input").value = d.label;
  $("#q-input").value = ""; $("#q-input").disabled = true; $("#q-note").hidden = true; refresh();
  state.questions = await api(`/api/questions/${state.ds}/${encodeURIComponent(d.id)}`);
  $("#q-input").disabled = false;
  $("#q-input").placeholder = `Search ${state.questions.length} questions…`;
  refresh();
}

function drawModels() {
  const s = sysOf(state.system);
  $("#m-input").value = s.label + (state.system === dsMeta().default_system ? "  (default)" : "");
  const other = state.ds === "medical" ? "legal documents the default is DeepSeek + RAG, searches again"
                                       : "medical documents the default is Qwen + RAG";
  $("#model-hint").textContent = `The default is the winner of the final test by cost against performance. For ${other}.`;
}

function refresh() {
  const s = sysOf(state.system), m = dsMeta();
  $("#r-ds").textContent = state.ds === "medical" ? "Medical" : "Legal";
  $("#r-doc").textContent = state.doc ? state.doc.label : "–";
  $("#r-q").textContent = state.q ? state.q.num : "–";
  $("#r-model").textContent = s.label;
  $("#r-cost").textContent = s.usd_per_question != null ? money(s.usd_per_question) : "–";
  $("#score-note").innerHTML = s.test_f1 != null
    ? `<span>On the test split this system scored <b>${f1Name()} ${s.test_f1.toFixed(3)}</b> and <b>Accuracy ${s.test_accuracy.toFixed(3)}</b>, at an average cost of <b>${money(s.usd_per_question)}</b> ((¢ = US cents)) per question.</span>` : "";
  $("#run").disabled = !(state.doc && state.q && s.available) || state.running;
}

// ------------------------------------------------------------------ run
$("#run").addEventListener("click", async () => {
  state.running = true; refresh();
  const t0 = Date.now();
  $("#run").innerHTML = `<span class="spin"></span>Running…`;
  let stage = "Starting";
  const tick = setInterval(() => ($("#run-status").textContent =
    `${stage}… ${Math.round((Date.now() - t0) / 1000)} s`), 500);
  try {
    const { job } = await api("/api/run", { dataset: state.ds, doc_id: state.doc.id, item_id: state.q.id, system: state.system });
    let j;
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 1000));
      j = await api("/api/job/" + job);
      stage = j.stage || stage;
      if (j.status !== "running") break;
    }
    if (j.status === "error") throw new Error(j.error);
    const r = j.result;
    state.last = r;
    await loadHistory();
    drawAnswer(r); drawCost();
    $('.steps button[data-page="answer"]').disabled = false;
    $("#run-status").textContent = "";
    show("answer");
  } catch (e) {
    $("#run-status").textContent = "⚠ " + e.message;
  } finally {
    clearInterval(tick); state.running = false;
    $("#run").innerHTML = `Run <span>→</span>`; refresh();
  }
});

function evidence(list, side) {
  if (!list.length) return `<p class="noev">${side === "model" ? "The model cited no sentence." : "The expert marked no sentence."}</p>`;
  return list.map((e) => {
    const both = side === "model" ? e.in_expert : e.in_model;
    const note = side === "model"
      ? (both ? `<p class="ev-note ok">✓ Also in the expert's evidence</p>` : `<p class="ev-note miss">Not in the expert's evidence</p>`)
      : (both ? "" : `<p class="ev-note miss">The model did not cite this sentence</p>`);
    return `<div class="ev"><span class="sid">S${e.uid}</span>${esc(e.text)}</div>${note}`;
  }).join("");
}

function drawAnswer(r) {
  const c = r.compare;
  $("#a-chips").innerHTML = [r.dataset === "medical" ? "Medical" : "Legal", r.doc_label, r.system_label]
    .map((t) => `<span class="chip">${esc(t)}</span>`).join("");
  const qtext = r.question.replace(/^\s*\w+\.\s*/, "").replace(/^\[(Both|Protocol|Results)\]\s*/, "");
  $("#a-title").innerHTML = `<span class="num">${esc(r.q_num)}</span> · ${esc(qtext)}`;
  const found = `${c.expert_sentences_found} of ${c.expert_sentences} expert sentences found`;
  $("#a-verdict").innerHTML = c.same_answer
    ? `<span class="ic ok">✓</span><span><b>Matches the expert</b><small>Same answer · ${found}</small></span>`
    : `<span class="ic no">✗</span><span><b>Differs from the expert</b><small>Expert: ${esc(r.expert.answer_text)} · ${found}</small></span>`;
  $("#a-sys").textContent = r.system_label;
  $("#a-model").textContent = r.model.answer_text;
  $("#a-expert").textContent = r.expert.answer_text;
  $("#a-model-ev").innerHTML = evidence(r.model.evidence, "model");
  $("#a-expert-ev").innerHTML = evidence(r.expert.evidence, "expert");
  let h = `<p><b>Rationale:</b> ${esc(r.model.rationale || "none")}</p><p><b>How it was decided:</b> ${esc(r.model.path)}</p>`;
  if (r.model.rule) h += `<p><b>Fixed rule applied:</b> ${esc(r.model.rule)} (the model answered: ${esc(r.model.before_rules)})</p>`;
  for (const p of r.model.parents) h += `<p><b>Parent question (fixed rule B)${p.saved ? ", saved answer" : ", answered now"}:</b> ${esc(p.question)} → ${esc(p.answer)}</p>`;
  for (const [name, a] of Object.entries(r.model.agents)) {
    if (name === "arbiter") { h += `<div class="agent"><b>Arbiter (${esc(a.model)}):</b> ${esc(a.rationale || "")}</div>`; continue; }
    h += `<div class="agent"><b>${esc(name)}</b> searched for “${esc(a.query)}” and answered <b>${esc(a.answer_text)}</b>. ${esc(a.rationale || "")}`;
    if (a.revised_text) h += `<br>${a.second_query ? `Searched again for “${esc(a.second_query)}”, then` : "Then"} answered <b>${esc(a.revised_text)}</b>. ${esc(a.revised_rationale || "")}`;
    h += `</div>`;
  }
  $("#a-reason").innerHTML = h;
}

$("#again").addEventListener("click", () => { show("setup"); $("#q-input").focus(); });
$("#to-cost").addEventListener("click", () => show("cost"));
document.querySelector('.steps button[data-page="cost"]').addEventListener("click", loadHistory);
$("#new").addEventListener("click", () => show("setup"));

// ------------------------------------------------------------------ cost & history
// the history is kept on the server: everyone who opens the link sees the same list
const when = (x) => new Date(x.saved_at);
async function loadHistory() {
  try { state.history = await api("/api/history"); } catch (e) { /* keep what we have */ }
  drawCost();
}

function drawCost() {
  const h = state.history, r = state.last || h[0];
  if (r) {
    $("#c-this-label").textContent = state.last ? "This question" : "Last question";
    $("#c-this").textContent = money(r.cost.usd, 4);
    $("#c-tokens").textContent = `${r.cost.in_tokens} input · ${r.cost.out_tokens} output tokens · ${r.cost.calls} calls · ${r.cost.seconds} s`;
  }
  $("#c-spent").textContent = money(h.reduce((a, x) => a + x.cost.usd, 0), 4);
  $("#c-n").textContent = h.length;
  $("#c-match").textContent = `${h.filter((x) => x.compare.same_answer).length} match`;
  $("#hist-empty").hidden = h.length > 0;
  const now = state.last && state.last.id;
  $("#hist").innerHTML = h.map((x, i) => `<tr data-i="${i}" class="${x.id === now ? "now" : ""}" title="Open this answer">
      <td>${x.id === now ? '<span class="badge">NOW</span>' : ""}${when(x).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}</td>
      <td>${esc(x.doc_label)}</td><td><b>${esc(x.q_num)}</b></td><td>${esc(x.system_label)}</td>
      <td><b>${esc(x.model.answer_text)}</b></td>
      <td>${x.compare.same_answer ? '<span class="match">✓ Match</span>' : `<span class="nomatch">✗ Expert: ${esc(x.expert.answer_text)}</span>`}</td>
      <td class="r">${money(x.cost.usd, 5)}</td></tr>`).join("");
}

$("#hist").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-i]");
  if (!tr) return;
  drawAnswer(state.history[+tr.dataset.i]);
  $('.steps button[data-page="answer"]').disabled = false;
  show("answer");
});

$("#export").addEventListener("click", () => {
  const head = ["time", "dataset", "document", "question", "question_text", "system", "model_answer", "model_evidence",
                "expert_answer", "expert_evidence", "same_answer", "expert_sentences_found", "cost_usd", "in_tokens", "out_tokens", "calls", "seconds"];
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = state.history.map((x) => [x.saved_at, x.dataset, x.doc_label, x.q_num, x.question, x.system_label,
    x.model.answer_text, x.model.evidence.map((e) => "S" + e.uid).join(" "), x.expert.answer_text,
    x.expert.evidence.map((e) => "S" + e.uid).join(" "), x.compare.same_answer,
    `${x.compare.expert_sentences_found}/${x.compare.expert_sentences}`, x.cost.usd, x.cost.in_tokens, x.cost.out_tokens, x.cost.calls, x.cost.seconds].map(q).join(","));
  const blob = new Blob(["﻿" + [head.join(","), ...rows].join("\n")], { type: "text/csv" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "demo_history.csv" });
  a.click();
});

init().then(loadHistory).catch((e) => ($("#run-status").textContent = "⚠ " + e.message));
