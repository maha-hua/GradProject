// Checklist Verifier: the page. All answers come from the server (/api/run), live.
const $ = (s) => document.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const money = (usd, d = 4) => "$" + Number(usd || 0).toFixed(d);

const state = { meta: null, ds: "medical", docs: [], doc: null, questions: [], q: null, system: null,
                showMore: false, last: null, history: [], running: false };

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
function combo(root, { items, render, text, onPick, empty }) {
  const input = root.querySelector("input"), menu = root.querySelector(".menu");
  let list = [], act = 0;
  const draw = () => {
    const f = input.value.trim().toLowerCase();
    list = items().filter((x) => !f || text(x).toLowerCase().includes(f)).slice(0, 300);
    act = Math.min(act, Math.max(0, list.length - 1));
    menu.innerHTML = list.length ? list.map((x, i) => `<li data-i="${i}" class="${i === act ? "act" : ""}">${render(x)}</li>`).join("")
                                 : `<li class="none">${empty}</li>`;
    menu.hidden = false;
  };
  const pick = (i) => { if (list[i]) { onPick(list[i]); menu.hidden = true; input.blur(); } };
  input.addEventListener("focus", () => { input.select(); draw(); });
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
  onPick: (q) => { state.q = q; $("#q-input").value = `${q.num} · ${q.text}`; refresh(); },
});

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
  state.system = dsMeta().default_system; state.showMore = false;
  document.querySelectorAll("#datasets button").forEach((b) => b.classList.toggle("on", b.dataset.ds === ds));
  $("#doc-input").value = ""; $("#q-input").value = ""; $("#q-input").disabled = true;
  $("#q-input").placeholder = "Pick a document first";
  drawModels(); refresh();
  state.docs = await api("/api/documents/" + ds);
  $("#doc-input").placeholder = `Search ${state.docs.length} test documents…`;
}

async function pickDoc(d) {
  state.doc = d; state.q = null;
  $("#doc-input").value = d.label;
  $("#q-input").value = ""; $("#q-input").disabled = true; refresh();
  state.questions = await api(`/api/questions/${state.ds}/${encodeURIComponent(d.id)}`);
  $("#q-input").disabled = false;
  $("#q-input").placeholder = `Search ${state.questions.length} questions…`;
  refresh();
}

function modelCard(s, extra = "") {
  const on = s.key === state.system ? " on" : "";
  return `<button class="mcard${on}" data-sys="${s.key}" ${s.available ? "" : "disabled title='No API key set on the server'"}>
            ${extra}<strong>${esc(s.label)}</strong><span>${esc(s.sub)}</span></button>`;
}

function drawModels() {
  const m = dsMeta(), def = sysOf(m.default_system), second = sysOf(m.second_system);
  const inMore = ![m.default_system, m.second_system].includes(state.system);
  $("#models").innerHTML = modelCard(def, `<small class="def">Default</small>`) + modelCard(second) +
    `<button class="mcard${inMore ? " on" : ""}" id="more-btn"><strong>More models</strong>
       <span>${inMore ? esc(sysOf(state.system).label) : "Glimmer, Claude, multi-agent"}</span></button>`;
  const rest = m.systems.filter((s) => ![m.default_system, m.second_system].includes(s.key));
  $("#more").innerHTML = rest.map((s) => modelCard(s)).join("");
  $("#more").hidden = !state.showMore;
  document.querySelectorAll("[data-sys]").forEach((b) => b.addEventListener("click", () => {
    state.system = b.dataset.sys; drawModels(); refresh();
  }));
  $("#more-btn").addEventListener("click", () => { state.showMore = !state.showMore; $("#more").hidden = !state.showMore; });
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
  $("#r-cost").textContent = s.cents_per_question != null ? "$" + (s.cents_per_question / 100).toFixed(4) : "–";
  $("#score-note").innerHTML = s.test_score != null
    ? `<span>On the test split this system scored <b>${m.metric} ${s.test_score.toFixed(3)}</b> at an average of <b>${s.cents_per_question.toFixed(3)}¢</b> per question.</span>` : "";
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
    r.docLabel = state.doc.label; r.qNum = state.q.num; r.time = new Date();
    state.last = r; state.history.unshift(r);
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
  $("#a-chips").innerHTML = [r.dataset === "medical" ? "Medical" : "Legal", r.docLabel, r.system_label]
    .map((t) => `<span class="chip">${esc(t)}</span>`).join("");
  const qtext = r.question.replace(/^\s*\w+\.\s*/, "").replace(/^\[(Both|Protocol|Results)\]\s*/, "");
  $("#a-title").innerHTML = `<span class="num">${esc(r.qNum)}</span> · ${esc(qtext)}`;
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
  for (const p of r.model.parents) h += `<p><b>Parent question answered for rule B:</b> ${esc(p.question)} → ${esc(p.answer)}</p>`;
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
$("#new").addEventListener("click", () => show("setup"));

// ------------------------------------------------------------------ cost & history
function drawCost() {
  const h = state.history, r = state.last;
  $("#c-this").textContent = money(r.cost.usd, 4);
  $("#c-tokens").textContent = `${r.cost.in_tokens} input · ${r.cost.out_tokens} output tokens · ${r.cost.calls} calls · ${r.cost.seconds} s`;
  $("#c-spent").textContent = money(h.reduce((a, x) => a + x.cost.usd, 0), 4);
  $("#c-n").textContent = h.length;
  $("#c-match").textContent = `${h.filter((x) => x.compare.same_answer).length} match`;
  $("#hist-empty").hidden = h.length > 0;
  $("#hist").innerHTML = h.map((x, i) => `<tr class="${i === 0 ? "now" : ""}">
      <td>${i === 0 ? '<span class="badge">NOW</span>' : ""}${x.time.toLocaleTimeString()}</td>
      <td>${esc(x.docLabel)}</td><td><b>${esc(x.qNum)}</b></td><td>${esc(x.system_label)}</td>
      <td><b>${esc(x.model.answer_text)}</b></td>
      <td>${x.compare.same_answer ? '<span class="match">✓ Match</span>' : `<span class="nomatch">✗ Expert: ${esc(x.expert.answer_text)}</span>`}</td>
      <td class="r">${money(x.cost.usd, 5)}</td></tr>`).join("");
}

$("#export").addEventListener("click", () => {
  const head = ["time", "dataset", "document", "question", "question_text", "system", "model_answer", "model_evidence",
                "expert_answer", "expert_evidence", "same_answer", "expert_sentences_found", "cost_usd", "in_tokens", "out_tokens", "calls", "seconds"];
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = state.history.map((x) => [x.time.toISOString(), x.dataset, x.docLabel, x.qNum, x.question, x.system_label,
    x.model.answer_text, x.model.evidence.map((e) => "S" + e.uid).join(" "), x.expert.answer_text,
    x.expert.evidence.map((e) => "S" + e.uid).join(" "), x.compare.same_answer,
    `${x.compare.expert_sentences_found}/${x.compare.expert_sentences}`, x.cost.usd, x.cost.in_tokens, x.cost.out_tokens, x.cost.calls, x.cost.seconds].map(q).join(","));
  const blob = new Blob(["﻿" + [head.join(","), ...rows].join("\n")], { type: "text/csv" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "demo_history.csv" });
  a.click();
});

init().catch((e) => ($("#run-status").textContent = "⚠ " + e.message));
