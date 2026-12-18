"use strict";

const $ = (id) => document.getElementById(id);
const MAZE = { PAD: 0, WALL: 1, OPEN: 2, START: 3, GOAL: 4, PATH: 5 };
const C = { acc: "var(--good)", conf: "var(--path)", halt: "var(--warn)", alt: "var(--bad)", loss: "var(--muted)" };
const REVEAL_MS = 320;

const state = {
  tasks: {},
  models: [],
  model: null, // summary of the selected model
  detail: null, // /api/models/{id}
  compare: null,
  compareDetail: null,
  inputs: [],
  solution: null,
  traces: [], // [{ modelId, steps: [] }]
  step: 1,
  editing: false,
  selected: -1,
  running: false,
  timer: null,
  attn: null, // { key, layers, uniform } from /api/attention
  focus: -1,
};

// ------------------------------------------------------------------ api
async function api(path, body) {
  if (window.RecursaDemo) return window.RecursaDemo.api(path, body);
  const init = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, init);
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

async function errorText(res) {
  try {
    const j = await res.json();
    return typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
  } catch {
    return res.statusText;
  }
}

async function streamSolve(body, onStep) {
  if (window.RecursaDemo) return (await window.RecursaDemo.solve(body)).forEach(onStep);
  const res = await fetch("/api/solve/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await errorText(res));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line) continue;
      const msg = JSON.parse(line);
      if (msg.type === "step") onStep(msg);
    }
  }
}

// ---------------------------------------------------------------- setup
const task = () => state.tasks[state.model.task];
const isMaze = () => task().kind === "maze";
const maxLen = () => Math.max(0, ...state.traces.map((t) => t.steps.length));

async function init() {
  bindEvents();
  try {
    const [tasks, models] = await Promise.all([api("/api/tasks"), api("/api/models")]);
    tasks.forEach((t) => (state.tasks[t.name] = t));
    state.models = models;
    if (!models.length) return showEmpty();
    fillModelSelect();
    await applyLink(new URLSearchParams(location.search));
  } catch (err) {
    showEmpty(`Could not reach the API: ${err.message}`);
  }
}

// Deep links: ?model=sudoku6-trm&compare=sudoku6-looped&difficulty=hard&seed=7&steps=16&run=1
// &attn=1&focus=14 opens the attention overlay on cell 14
async function applyLink(params) {
  const known = (id) => state.models.some((m) => m.id === id);
  const featured = state.models.find((m) => m.arch === "trm") || state.models[0];
  const model = known(params.get("model")) ? params.get("model") : featured.id;
  if (params.has("difficulty")) $("difficulty").value = params.get("difficulty");
  const seed = Number.parseInt(params.get("seed"), 10);
  state.linkSeed = Number.isFinite(seed) ? seed : null;
  await selectModel(model);
  const compare = params.get("compare");
  if (compare && compare !== model && known(compare)) {
    $("compare-select").value = compare;
    await selectCompare(compare);
  }
  const steps = Number.parseInt(params.get("steps"), 10);
  if (Number.isFinite(steps)) {
    $("steps").value = steps;
    $("steps-out").textContent = $("steps").value;
  }
  if (params.get("run") === "1") await run();
  if (params.get("attn") === "1") {
    $("attn-toggle").checked = true;
    const focus = Number.parseInt(params.get("focus"), 10);
    if (Number.isFinite(focus)) state.focus = focus;
    await loadAttention();
  }
}

function fillModelSelect() {
  const select = $("model-select");
  select.replaceChildren();
  const byTask = {};
  state.models.forEach((m) => (byTask[m.task] ||= []).push(m));
  Object.entries(byTask).forEach(([taskName, models]) => {
    const group = document.createElement("optgroup");
    group.label = taskName;
    models.forEach((m) => group.append(new Option(`${m.id} · ${m.arch}/${m.mixer}`, m.id)));
    select.append(group);
  });
}

function fillCompareSelect() {
  const select = $("compare-select");
  select.replaceChildren(new Option("none", ""));
  state.models
    .filter((m) => m.task === state.model.task && m.id !== state.model.id)
    .forEach((m) => select.append(new Option(`${m.id} · ${m.arch}/${m.mixer}`, m.id)));
  select.disabled = select.options.length < 2;
}

async function selectModel(id) {
  const previousTask = state.model && state.model.task;
  state.model = state.models.find((m) => m.id === id);
  $("model-select").value = id;
  state.detail = await api(`/api/models/${encodeURIComponent(id)}`);
  state.compare = null;
  state.compareDetail = null;
  state.attn = null;
  fillCompareSelect();
  renderModelCard();
  const trained = state.model.trained_sup_steps || 8;
  $("steps").max = state.model.onnx_steps || Math.max(32, trained * 4);
  $("steps").value = trained;
  $("steps-out").textContent = trained;
  $("maze-tools").classList.toggle("hidden", !isMaze());
  renderInsights();
  if (previousTask !== state.model.task || !state.inputs.length) {
    await newPuzzle();
  } else {
    state.traces = [];
    renderAll();
    if ($("attn-toggle").checked) loadAttention();
  }
}

async function selectCompare(id) {
  state.compare = id ? state.models.find((m) => m.id === id) : null;
  state.compareDetail = id ? await api(`/api/models/${encodeURIComponent(id)}`) : null;
  state.traces = [];
  renderInsights();
  renderAll();
}

function renderModelCard() {
  const m = state.model;
  const badges = [
    [`${m.arch.toUpperCase()} · ${m.mixer}`, true],
    [`${(m.parameters / 1e6).toFixed(2)}M params`],
    [`${m.recursion_depth} layers / step`],
    [`trained ${m.trained_sup_steps} steps`],
  ];
  if (m.exact_accuracy !== undefined) badges.push([`${(m.exact_accuracy * 100).toFixed(1)}% solved`, true]);
  if (m.difficulty) badges.push([`${m.difficulty} puzzles`]);
  $("model-card").replaceChildren(
    ...badges.map(([text, strong]) => {
      const span = document.createElement("span");
      span.className = strong ? "badge strong" : "badge";
      span.textContent = text;
      return span;
    }),
  );
}

// -------------------------------------------------------------- puzzles
async function newPuzzle() {
  stopReveal();
  try {
    const body = { task: state.model.task, difficulty: $("difficulty").value };
    if (state.linkSeed !== null && state.linkSeed !== undefined) body.seed = state.linkSeed;
    state.linkSeed = null;
    const p = await api("/api/puzzles", body);
    state.inputs = p.inputs;
    state.solution = p.solution;
    state.traces = [];
    state.selected = -1;
    state.attn = null;
    state.focus = -1;
    $("seed").textContent = `seed ${p.seed}`;
    renderAll();
    if ($("attn-toggle").checked) loadAttention();
    refreshClassical(false);
  } catch (err) {
    flash(err.message);
  }
}

let classicalTimer = null;
function refreshClassical(updateSolution) {
  clearTimeout(classicalTimer);
  classicalTimer = setTimeout(async () => {
    try {
      const r = await api("/api/classical", { task: state.model.task, inputs: state.inputs });
      const unique = r.unique === undefined ? "" : r.unique ? ", unique solution" : ", NOT unique";
      $("classical").textContent = r.solution
        ? `Classical solver: ${r.ms.toFixed(2)} ms${unique}.`
        : "Classical solver: no solution exists for this puzzle.";
      if (updateSolution) {
        state.solution = r.solution && r.unique !== false ? r.solution : null;
        renderAll();
      }
    } catch (err) {
      $("classical").textContent = err.message;
    }
  }, 150);
}

function clearPuzzle() {
  stopReveal();
  const t = task();
  if (isMaze()) {
    const n = t.rows;
    state.inputs = Array.from({ length: n * n }, (_, i) => {
      const r = Math.floor(i / n), c = i % n;
      return r === 0 || c === 0 || r === n - 1 || c === n - 1 ? MAZE.WALL : MAZE.OPEN;
    });
    state.inputs[n + 1] = MAZE.START;
    state.inputs[n * n - n - 2] = MAZE.GOAL;
  } else {
    state.inputs = new Array(t.rows * t.cols).fill(0);
  }
  state.solution = null;
  state.traces = [];
  $("seed").textContent = "";
  setEditing(true);
  puzzleEdited();
}

function puzzleEdited() {
  state.attn = null;
  state.focus = -1;
  if ($("attn-toggle").checked) loadAttention();
  state.traces = [];
  state.solution = null;
  renderAll();
  refreshClassical(true);
}

function setEditing(on) {
  state.editing = on;
  state.selected = -1;
  $("edit-toggle").setAttribute("aria-pressed", String(on));
  const hint = $("edit-hint");
  hint.classList.toggle("hidden", !on);
  hint.textContent = isMaze()
    ? "Click cells to paint walls, or move the start and goal."
    : "Click a cell, then type a digit. Backspace clears; arrow keys move.";
  renderAll();
}

function editCell(i) {
  if (!state.editing) {
    if ($("attn-toggle").checked) {
      state.focus = state.focus === i ? -1 : i;
      renderBoards();
      renderAttentionInfo();
    }
    return;
  }
  if (!isMaze()) {
    state.selected = i;
    renderBoards();
    return;
  }
  const tool = document.querySelector('input[name="tool"]:checked').value;
  const n = task().rows;
  const r = Math.floor(i / n), c = i % n;
  if (r === 0 || c === 0 || r === n - 1 || c === n - 1) return; // keep the border
  const v = state.inputs[i];
  if (tool === "wall") {
    if (v === MAZE.WALL) state.inputs[i] = MAZE.OPEN;
    else if (v === MAZE.OPEN) state.inputs[i] = MAZE.WALL;
    else return;
  } else {
    const token = tool === "start" ? MAZE.START : MAZE.GOAL;
    if (v === MAZE.START || v === MAZE.GOAL) return;
    const old = state.inputs.indexOf(token);
    if (old >= 0) state.inputs[old] = MAZE.OPEN;
    state.inputs[i] = token;
  }
  puzzleEdited();
}

function onKey(e) {
  if (!state.editing || isMaze() || state.selected < 0) return;
  const t = task();
  const n = t.cols;
  const moves = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -n, ArrowDown: n };
  if (e.key in moves) {
    state.selected = Math.min(n * n - 1, Math.max(0, state.selected + moves[e.key]));
    e.preventDefault();
    return renderBoards();
  }
  let value = null;
  if (["Backspace", "Delete", "0", "."].includes(e.key)) value = 0;
  else {
    const idx = t.token_names.indexOf(e.key.toUpperCase());
    if (idx > 0) value = idx;
  }
  if (value === null) return;
  e.preventDefault();
  state.inputs[state.selected] = value;
  puzzleEdited();
}

// ------------------------------------------------------------------ run
async function run() {
  if (state.running || !state.inputs.length) return;
  setEditing(false);
  state.running = true;
  $("run").disabled = true;
  $("run").textContent = "Thinking…";
  const ids = [state.model.id, state.compare && state.compare.id].filter(Boolean);
  state.traces = ids.map((id) => ({ modelId: id, steps: [] }));
  state.step = 1;
  renderAll();
  startReveal();
  const body = { inputs: state.inputs, max_steps: Number($("steps").value), stop_on_halt: $("stop-on-halt").checked };
  try {
    await Promise.all(
      state.traces.map((tr) => streamSolve({ ...body, model_id: tr.modelId }, (s) => tr.steps.push(s))),
    );
  } catch (err) {
    flash(err.message);
  } finally {
    state.running = false;
    $("run").disabled = false;
    $("run").textContent = "Solve step by step";
  }
}

function startReveal() {
  stopReveal();
  $("play").textContent = "❚❚";
  state.timer = setInterval(() => {
    if (state.step < maxLen()) {
      state.step += 1;
      renderAll();
    } else if (!state.running) {
      stopReveal();
    }
  }, REVEAL_MS);
  renderAll();
}

function stopReveal() {
  clearInterval(state.timer);
  state.timer = null;
  $("play").textContent = "▶";
}

// -------------------------------------------------------------- boards
function renderAll() {
  renderBoards();
  renderTimeline();
  renderTraceChart();
}

function renderBoards() {
  const container = $("boards");
  const entries = state.traces.length ? state.traces : [{ modelId: state.model.id, steps: [] }];
  container.replaceChildren(...entries.map((tr, idx) => boardView(tr, idx === 0)));
}

function boardView(trace, primary) {
  const t = task();
  const k = Math.min(state.step, trace.steps.length);
  const cur = k > 0 ? trace.steps[k - 1] : null;
  const prev = k > 1 ? trace.steps[k - 2] : null;

  const wrap = document.createElement("div");
  wrap.className = "panel board-wrap";
  const head = document.createElement("div");
  head.className = "board-head";
  const title = document.createElement("h3");
  title.textContent = trace.modelId;
  head.append(title);
  if (cur) {
    const verdict = document.createElement("span");
    verdict.className = `verdict ${cur.valid ? "ok" : "no"}`;
    verdict.textContent = cur.valid ? "solved" : "not yet";
    head.append(verdict);
  }

  const board = document.createElement("div");
  board.className = `board ${isMaze() ? "maze" : "sudoku"} ${state.editing ? "editing" : ""}`;
  board.style.gridTemplateColumns = `repeat(${t.cols}, 1fr)`;
  for (let i = 0; i < state.inputs.length; i++) {
    const cell = document.createElement("div");
    const view = isMaze() ? mazeCell(i, cur, prev) : sudokuCell(t, i, cur, prev);
    cell.className = `cell ${view.cls.join(" ")}`;
    cell.textContent = view.text;
    if (view.style) Object.assign(cell.style, view.style);
    if (i === state.selected) cell.classList.add("selected");
    if (primary) applyAttention(cell, i);
    cell.addEventListener("click", () => editCell(i));
    board.append(cell);
  }
  wrap.append(head, board, statsView(cur));
  return wrap;
}

function attentionRow() {
  if (!$("attn-toggle").checked || !state.attn || state.focus < 0) return null;
  const pick = $("attn-layer").value;
  const layers = state.attn.layers.filter((l) => pick === "all" || l.name === pick);
  if (!layers.length) return null;
  const n = state.inputs.length;
  const row = new Array(n).fill(0);
  layers.forEach((l) => l.mean[state.focus].forEach((w, j) => (row[j] += w / layers.length)));
  return row;
}

function applyAttention(cell, i) {
  const row = attentionRow();
  if (!row) return;
  if (i === state.focus) return cell.classList.add("focus");
  const max = Math.max(...row.filter((_, j) => j !== state.focus), 1e-9);
  const pct = Math.round((row[i] / max) * 80);
  cell.style.background = `color-mix(in srgb, var(--warn) ${pct}%, var(--panel))`;
}

function sudokuCell(t, i, cur, prev) {
  const n = t.cols;
  const r = Math.floor(i / n), c = i % n;
  const cls = [];
  if ((c + 1) % t.box_cols === 0 && c !== n - 1) cls.push("box-r");
  if ((r + 1) % t.box_rows === 0 && r !== n - 1) cls.push("box-b");
  const given = state.inputs[i];
  if (given) return { cls: [...cls, "given"], text: t.token_names[given] };
  if (!cur) return { cls, text: "" };
  const p = cur.prediction[i];
  cls.push("pred");
  if (state.solution && p !== state.solution[i]) cls.push("wrong");
  if (prev && prev.prediction[i] !== p) cls.push("changed");
  return { cls, text: p ? t.token_names[p] : "", style: { opacity: String(0.35 + 0.65 * cur.confidence[i]) } };
}

function mazeCell(i, cur, prev) {
  const v = state.inputs[i];
  const base = { [MAZE.WALL]: "wall", [MAZE.OPEN]: "open", [MAZE.START]: "start", [MAZE.GOAL]: "goal" }[v] || "open";
  const cls = [base];
  const text = v === MAZE.START ? "S" : v === MAZE.GOAL ? "G" : "";
  if (!cur || v !== MAZE.OPEN) return { cls, text };
  const onPath = cur.prediction[i] === MAZE.PATH;
  const truth = state.solution ? state.solution[i] === MAZE.PATH : null;
  if (onPath) cls.push(truth === false ? "path-wrong" : "path-on");
  else if (truth) cls.push("path-missed");
  if (prev && (prev.prediction[i] === MAZE.PATH) !== onPath) cls.push("changed");
  return { cls, text, style: onPath ? { "--c": String(cur.confidence[i]) } : null };
}

function scoredCells() {
  return state.inputs.map((v) => (isMaze() ? v === MAZE.OPEN : v === 0));
}

function stepAccuracy(step) {
  if (!state.solution) return null;
  const mask = scoredCells();
  let hit = 0, total = 0;
  mask.forEach((m, i) => {
    if (!m) return;
    total += 1;
    if (step.prediction[i] === state.solution[i]) hit += 1;
  });
  return total ? hit / total : 1;
}

function statsView(cur) {
  const stats = document.createElement("div");
  stats.className = "stats";
  const meanConf = cur ? cur.confidence.reduce((a, b) => a + b, 0) / cur.confidence.length : null;
  const acc = cur ? stepAccuracy(cur) : null;
  const items = [
    [cur ? cur.step : "–", "step"],
    [cur ? cur.changed : "–", "cells changed"],
    [acc === null ? "–" : `${(acc * 100).toFixed(0)}%`, "cells correct"],
    [cur ? cur.halt_prob.toFixed(2) : "–", "halt probability"],
  ];
  if (meanConf !== null) items[1][1] += ` · conf ${(meanConf * 100).toFixed(0)}%`;
  stats.replaceChildren(
    ...items.map(([value, label]) => {
      const div = document.createElement("div");
      div.className = "stat";
      const b = document.createElement("b");
      b.textContent = value;
      const span = document.createElement("span");
      span.textContent = label;
      div.append(b, span);
      return div;
    }),
  );
  return stats;
}

function renderTimeline() {
  const n = maxLen();
  const slider = $("step-slider");
  slider.max = Math.max(1, n);
  slider.value = Math.min(state.step, Math.max(1, n));
  slider.disabled = n === 0;
  $("step-label").textContent = n ? `step ${Math.min(state.step, n)} / ${n}` : "step –";
}

// --------------------------------------------------------------- charts
function lineChart(svg, { series, xMin, xMax, yMax = 1, vline = null, cursor = null, yPct = true }) {
  const vb = svg.viewBox.baseVal;
  const W = vb.width, H = vb.height;
  const m = { l: 34, r: 10, t: 10, b: 22 };
  const span = Math.max(1e-9, xMax - xMin);
  const x = (v) => m.l + ((v - xMin) / span) * (W - m.l - m.r);
  const y = (v) => H - m.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - m.t - m.b);
  let out = "";
  for (let g = 0; g <= 4; g++) {
    const v = (g / 4) * yMax;
    out += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/>`;
    out += `<text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${yPct ? Math.round((v / yMax) * 100) + "%" : v.toFixed(1)}</text>`;
  }
  const step = niceStep(span / 6);
  for (let v = Math.ceil(xMin / step) * step; v <= xMax + 1e-9; v += step) {
    out += `<text x="${x(v)}" y="${H - 6}" text-anchor="middle">${Math.round(v)}</text>`;
  }
  out += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
  if (vline !== null) out += `<line class="marker" x1="${x(vline)}" x2="${x(vline)}" y1="${m.t}" y2="${H - m.b}"/>`;
  if (cursor !== null) out += `<line class="cursor" x1="${x(cursor)}" x2="${x(cursor)}" y1="${m.t}" y2="${H - m.b}"/>`;
  series.forEach((s) => {
    const pts = s.points.filter((p) => Number.isFinite(p.y));
    if (!pts.length) return;
    const style = `stroke:${s.color};stroke-width:${s.width || 2};fill:none;${s.dash ? `stroke-dasharray:${s.dash};` : ""}`;
    const d = pts.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
    out += `<path d="${d}" style="${style}"/>`;
    if (s.dots) pts.forEach((p) => (out += `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="2.6" style="fill:${s.color}"/>`));
  });
  svg.innerHTML = out;
}

function niceStep(raw) {
  if (raw <= 1) return 1;
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

function legend(el, items) {
  el.replaceChildren(
    ...items.map(([label, color, dashed]) => {
      const span = document.createElement("span");
      const sw = document.createElement("i");
      sw.style.background = dashed ? `repeating-linear-gradient(90deg, ${color} 0 3px, transparent 3px 5px)` : color;
      span.append(sw, document.createTextNode(label));
      return span;
    }),
  );
}

function renderTraceChart() {
  const svg = $("trace-chart");
  const n = Math.max(maxLen(), Number($("steps").value));
  const series = [];
  const items = [];
  state.traces.forEach((tr, idx) => {
    const pts = (f) => tr.steps.map((s) => ({ x: s.step, y: f(s) }));
    const dash = idx ? "6 4" : null;
    const tag = state.traces.length > 1 ? ` (${tr.modelId})` : "";
    if (state.solution) {
      series.push({ points: pts(stepAccuracy), color: idx ? C.alt : C.acc, dots: true, dash });
      items.push([`cells correct${tag}`, idx ? C.alt : C.acc, !!dash]);
    }
    series.push({ points: pts((s) => s.confidence.reduce((a, b) => a + b, 0) / s.confidence.length), color: C.conf, dash });
    series.push({ points: pts((s) => s.halt_prob), color: C.halt, dash });
    items.push([`mean confidence${tag}`, C.conf, !!dash], [`halt probability${tag}`, C.halt, !!dash]);
  });
  lineChart(svg, { series, xMin: 1, xMax: Math.max(2, n), cursor: maxLen() ? Math.min(state.step, maxLen()) : null });
  legend($("trace-legend"), items);
}

function renderInsights() {
  const curves = [];
  const add = (detail, dash) => {
    if (!detail || !detail.eval || !detail.eval.test) return;
    const t = detail.eval.test;
    curves.push({ points: t.exact_accuracy.map((v, i) => ({ x: i + 1, y: v })), color: dash ? C.alt : C.acc, dots: true, dash });
    curves.push({ points: t.cell_accuracy.map((v, i) => ({ x: i + 1, y: v })), color: C.conf, width: 1.5, dash });
  };
  add(state.detail, null);
  add(state.compareDetail, "6 4");
  const steps = state.detail && state.detail.eval && state.detail.eval.test ? state.detail.eval.test.n_steps : 16;
  lineChart($("ttc-chart"), { series: curves, xMin: 1, xMax: steps, vline: state.model.trained_sup_steps });

  const tc = (state.detail && state.detail.train_curve) || [];
  const ec = (state.detail && state.detail.eval_curve) || [];
  const maxLoss = Math.max(1e-9, ...tc.map((r) => r.loss));
  const maxStep = Math.max(1, ...tc.map((r) => r.step), ...ec.map((r) => r.step));
  lineChart($("train-chart"), {
    xMin: 0,
    xMax: maxStep,
    series: [
      { points: tc.map((r) => ({ x: r.step, y: r.loss / maxLoss })), color: C.loss, width: 1.5 },
      { points: tc.map((r) => ({ x: r.step, y: r.train_cell_acc })), color: C.conf, width: 1.5 },
      { points: ec.map((r) => ({ x: r.step, y: r.eval_exact })), color: C.acc, dots: true },
    ],
  });
  legend($("train-legend"), [
    ["loss (scaled)", C.loss],
    ["train cell acc", C.conf],
    ["eval exact acc", C.acc],
  ]);
}

// ------------------------------------------------------------ attention
async function loadAttention() {
  const info = $("attn-info");
  if (!$("attn-toggle").checked) {
    state.focus = -1;
    $("attn-layer").classList.add("hidden");
    info.textContent = "Overlays the model's attention, averaged over heads and every recursion, from the cell you click.";
    return renderBoards();
  }
  const key = `${state.model.id}:${state.inputs.join(",")}`;
  if (!state.attn || state.attn.key !== key) {
    info.textContent = "Loading attention…";
    try {
      const r = await api("/api/attention", { model_id: state.model.id, inputs: state.inputs, max_steps: Number($("steps").value) });
      state.attn = { key, layers: r.layers, uniform: r.uniform_peer_mass };
    } catch (err) {
      state.attn = null;
      info.textContent = window.RecursaDemo
        ? "Attention maps need the Python server: run `recursa serve` locally."
        : err.message;
      return;
    }
    const select = $("attn-layer");
    select.replaceChildren(new Option("all layers", "all"), ...state.attn.layers.map((l) => new Option(l.name, l.name)));
  }
  $("attn-layer").classList.remove("hidden");
  if (state.focus < 0) state.focus = state.inputs.findIndex((v) => (isMaze() ? v === MAZE.START : v === 0));
  renderBoards();
  renderAttentionInfo();
}

function renderAttentionInfo() {
  const info = $("attn-info");
  const row = attentionRow();
  if (!row) return;
  const t = task();
  const r = Math.floor(state.focus / t.cols) + 1, c = (state.focus % t.cols) + 1;
  let text = `Cell (row ${r}, col ${c}). Darker cells receive more attention.`;
  if (t.kind === "sudoku" && state.attn.uniform !== null) {
    const n = t.cols, fr = r - 1, fc = c - 1;
    const box = (i) => Math.floor(Math.floor(i / n) / t.box_rows) * (n / t.box_cols) + Math.floor((i % n) / t.box_cols);
    const peers = row.reduce((acc, w, j) => {
      const isPeer = j !== state.focus && (Math.floor(j / n) === fr || j % n === fc || box(j) === box(state.focus));
      return acc + (isPeer ? w : 0);
    }, 0);
    text += ` ${(peers * 100).toFixed(0)}% of its attention is on its row, column and box (uniform would be ${(state.attn.uniform * 100).toFixed(0)}%).`;
  }
  info.textContent = text;
}

// ---------------------------------------------------------------- misc
function showEmpty(message) {
  const el = $("empty");
  el.classList.remove("hidden");
  el.innerHTML = "";
  const h = document.createElement("h3");
  h.textContent = message || "No trained models found";
  const p = document.createElement("p");
  p.className = "muted";
  p.innerHTML = "Train one with <code>recursa train configs/sudoku6_trm.yaml</code>, then start the server with <code>recursa serve --models runs</code>.";
  el.append(h, p);
  document.querySelector(".controls").classList.add("hidden");
}

function flash(message) {
  $("classical").textContent = `⚠ ${message}`;
}

function bindEvents() {
  $("model-select").addEventListener("change", (e) => selectModel(e.target.value).catch((err) => flash(err.message)));
  $("compare-select").addEventListener("change", (e) => selectCompare(e.target.value).catch((err) => flash(err.message)));
  $("new-puzzle").addEventListener("click", newPuzzle);
  $("clear").addEventListener("click", clearPuzzle);
  $("edit-toggle").addEventListener("click", () => setEditing(!state.editing));
  $("run").addEventListener("click", run);
  $("steps").addEventListener("input", (e) => {
    $("steps-out").textContent = e.target.value;
    renderTraceChart();
  });
  $("step-slider").addEventListener("input", (e) => {
    stopReveal();
    state.step = Number(e.target.value);
    renderAll();
  });
  $("play").addEventListener("click", () => {
    if (state.timer) return stopReveal();
    if (!maxLen()) return;
    state.step = 1;
    startReveal();
  });
  document.addEventListener("keydown", onKey);
  $("attn-toggle").addEventListener("change", () => loadAttention());
  $("attn-layer").addEventListener("change", () => {
    renderBoards();
    renderAttentionInfo();
  });
}

init();
