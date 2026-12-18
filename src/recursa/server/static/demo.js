/*
 * In-browser backend for the static (GitHub Pages) build.
 *
 * It answers the same calls as the FastAPI server: puzzles are generated
 * and checked by JavaScript ports of recursa.tasks, and models run with
 * ONNX Runtime Web on exported, recursion-unrolled ONNX graphs. app.js uses
 * this object whenever window.RecursaDemo is defined.
 */
"use strict";

(() => {
  const BLANK_FRACTION = { easy: 0.45, medium: 0.6, hard: 1.0 };
  const LOOP_FRACTION = { easy: 0.0, medium: 0.04, hard: 0.1 };
  const WALL = 1, OPEN = 2, START = 3, GOAL = 4, PATH = 5;
  const DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]];

  // ------------------------------------------------------------ helpers
  function rng(seed) { // mulberry32
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const shuffle = (arr, rand) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  };
  const popcount = (m) => { let c = 0; while (m) { m &= m - 1; c++; } return c; };

  // ------------------------------------------------------------- sudoku
  function sudokuSolutions(cells, t, limit, rand) {
    const n = t.rows, br = t.box_rows, bc = t.box_cols, full = (1 << n) - 1;
    const boxOf = (i) => Math.floor(Math.floor(i / n) / br) * (n / bc) + Math.floor((i % n) / bc);
    const rows = new Array(n).fill(0), cols = new Array(n).fill(0), boxes = new Array(n).fill(0);
    cells = cells.slice();
    const empties = [];
    for (let i = 0; i < cells.length; i++) {
      const v = cells[i];
      if (!v) { empties.push(i); continue; }
      const bit = 1 << (v - 1), r = Math.floor(i / n), c = i % n, b = boxOf(i);
      if (rows[r] & bit || cols[c] & bit || boxes[b] & bit) return [];
      rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit;
    }
    const found = [];
    const recurse = () => {
      if (!empties.length) { found.push(cells.slice()); return found.length >= limit; }
      let bestIdx = -1, bestCnt = n + 1, bestMask = 0;
      for (let k = 0; k < empties.length; k++) {
        const i = empties[k];
        const m = full & ~(rows[Math.floor(i / n)] | cols[i % n] | boxes[boxOf(i)]);
        const cnt = popcount(m);
        if (cnt < bestCnt) { bestIdx = k; bestCnt = cnt; bestMask = m; if (cnt <= 1) break; }
      }
      if (bestCnt === 0) return false;
      const i = empties[bestIdx];
      const last = empties.pop();
      if (bestIdx < empties.length) empties[bestIdx] = last;
      const r = Math.floor(i / n), c = i % n, b = boxOf(i);
      const digits = [];
      for (let d = 0; d < n; d++) if (bestMask >> d & 1) digits.push(d);
      if (rand) shuffle(digits, rand);
      for (const d of digits) {
        const bit = 1 << d;
        rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit; cells[i] = d + 1;
        if (recurse()) return true;
        rows[r] ^= bit; cols[c] ^= bit; boxes[b] ^= bit;
      }
      cells[i] = 0;
      if (bestIdx < empties.length) {
        empties.push(empties[bestIdx]);
        empties[bestIdx] = i;
      } else {
        empties.push(i);
      }
      return false;
    };
    recurse();
    return found;
  }

  function makeSudoku(t, difficulty, seed) {
    const rand = rng(seed);
    const n = t.rows;
    const solution = sudokuSolutions(new Array(n * n).fill(0), t, 1, rand)[0];
    const puzzle = solution.slice();
    const order = shuffle([...Array(n * n).keys()], rand);
    const target = Math.round(BLANK_FRACTION[difficulty] * n * n);
    let blanks = 0;
    for (const i of order) {
      if (blanks >= target) break;
      const v = puzzle[i];
      puzzle[i] = 0;
      if (sudokuSolutions(puzzle, t, 2).length === 1) blanks++;
      else puzzle[i] = v;
    }
    return { inputs: puzzle, solution };
  }

  function sudokuValid(t, x, p) {
    const n = t.rows, br = t.box_rows, bc = t.box_cols;
    const ok = (vals) => vals.slice().sort((a, b) => a - b).every((v, i) => v === i + 1);
    for (let i = 0; i < n * n; i++) {
      if (p[i] < 1 || p[i] > n) return false;
      if (x[i] && x[i] !== p[i]) return false;
    }
    for (let r = 0; r < n; r++) if (!ok(p.slice(r * n, r * n + n))) return false;
    for (let c = 0; c < n; c++) if (!ok([...Array(n).keys()].map((r) => p[r * n + c]))) return false;
    for (let r0 = 0; r0 < n; r0 += br) {
      for (let c0 = 0; c0 < n; c0 += bc) {
        const vals = [];
        for (let r = r0; r < r0 + br; r++) for (let c = c0; c < c0 + bc; c++) vals.push(p[r * n + c]);
        if (!ok(vals)) return false;
      }
    }
    return true;
  }

  // --------------------------------------------------------------- maze
  function bfs(grid, n, start) {
    const dist = new Array(n * n).fill(-1), count = new Array(n * n).fill(0);
    dist[start] = 0; count[start] = 1;
    const queue = [start];
    for (let q = 0; q < queue.length; q++) {
      const cur = queue[q], r = Math.floor(cur / n), c = cur % n;
      for (const [dr, dc] of DIRS) {
        const nr = r + dr, nc = c + dc, nxt = nr * n + nc;
        if (nr < 0 || nc < 0 || nr >= n || nc >= n || grid[nxt] === WALL) continue;
        if (dist[nxt] === -1) { dist[nxt] = dist[cur] + 1; count[nxt] = count[cur]; queue.push(nxt); }
        else if (dist[nxt] === dist[cur] + 1) count[nxt] = Math.min(2, count[nxt] + count[cur]);
      }
    }
    return { dist, count };
  }

  function tracePath(grid, n, start, goal) {
    const { dist } = bfs(grid, n, start);
    if (dist[goal] < 0) return null;
    const path = [goal];
    while (path[path.length - 1] !== start) {
      const cur = path[path.length - 1], r = Math.floor(cur / n), c = cur % n;
      for (const [dr, dc] of DIRS) {
        const nr = r + dr, nc = c + dc, nxt = nr * n + nc;
        if (nr >= 0 && nc >= 0 && nr < n && nc < n && dist[nxt] === dist[cur] - 1) { path.push(nxt); break; }
      }
    }
    return path.reverse();
  }

  function makeMaze(t, difficulty, seed) {
    const rand = rng(seed), n = t.rows, cellsN = (n - 1) / 2;
    for (let attempt = 0; attempt < 50; attempt++) {
      const grid = new Array(n * n).fill(WALL);
      const seen = new Array(cellsN * cellsN).fill(false);
      const first = [Math.floor(rand() * cellsN), Math.floor(rand() * cellsN)];
      const stack = [first];
      seen[first[0] * cellsN + first[1]] = true;
      grid[(2 * first[0] + 1) * n + 2 * first[1] + 1] = OPEN;
      while (stack.length) {
        const [r, c] = stack[stack.length - 1];
        const options = DIRS.map(([dr, dc]) => [r + dr, c + dc])
          .filter(([a, b]) => a >= 0 && b >= 0 && a < cellsN && b < cellsN && !seen[a * cellsN + b]);
        if (!options.length) { stack.pop(); continue; }
        const [a, b] = options[Math.floor(rand() * options.length)];
        seen[a * cellsN + b] = true;
        grid[(2 * a + 1) * n + 2 * b + 1] = OPEN;
        grid[(r + a + 1) * n + (c + b + 1)] = OPEN;
        stack.push([a, b]);
      }
      const interior = [];
      for (let r = 1; r < n - 1; r++) for (let c = 1; c < n - 1; c++) {
        if (grid[r * n + c] === WALL && (r % 2) !== (c % 2)) interior.push(r * n + c);
      }
      const loops = Math.round(LOOP_FRACTION[difficulty] * interior.length);
      shuffle(interior, rand).slice(0, loops).forEach((i) => (grid[i] = OPEN));
      const open = grid.map((v, i) => (v === OPEN ? i : -1)).filter((i) => i >= 0);
      const start = open[Math.floor(rand() * open.length)];
      const { dist, count } = bfs(grid, n, start);
      const far = Math.max(2, Math.floor(Math.max(...dist) * 0.75));
      const candidates = dist.map((d, i) => (d >= far ? i : -1)).filter((i) => i >= 0);
      const goal = candidates[Math.floor(rand() * candidates.length)];
      if (count[goal] !== 1) continue;
      grid[start] = START;
      grid[goal] = GOAL;
      return { inputs: grid, solution: mazeSolve(t, grid) };
    }
    throw new Error("could not generate a maze");
  }

  function mazeSolve(t, x) {
    const n = t.rows, start = x.indexOf(START), goal = x.indexOf(GOAL);
    if (start < 0 || goal < 0) return null;
    const path = tracePath(x, n, start, goal);
    if (!path) return null;
    const out = x.slice();
    path.slice(1, -1).forEach((i) => (out[i] = PATH));
    return out;
  }

  function mazeValid(t, x, p) {
    const n = t.rows, start = x.indexOf(START), goal = x.indexOf(GOAL);
    if (start < 0 || goal < 0 || x.indexOf(START, start + 1) >= 0 || x.indexOf(GOAL, goal + 1) >= 0) return false;
    for (let i = 0; i < x.length; i++) {
      if (x[i] !== OPEN && p[i] !== x[i]) return false;
      if (x[i] === OPEN && p[i] !== OPEN && p[i] !== PATH) return false;
    }
    const { dist } = bfs(x, n, start);
    const on = p.map((v) => v === PATH || v === START || v === GOAL);
    if (dist[goal] < 0 || on.filter(Boolean).length !== dist[goal] + 1) return false;
    let prev = -1, cur = start, steps = 0;
    while (cur !== goal) {
      const r = Math.floor(cur / n), c = cur % n;
      const next = DIRS.map(([dr, dc]) => [r + dr, c + dc])
        .filter(([a, b]) => a >= 0 && b >= 0 && a < n && b < n && on[a * n + b] && a * n + b !== prev)
        .map(([a, b]) => a * n + b);
      if (next.length !== 1) return false;
      prev = cur; cur = next[0]; steps++;
    }
    return steps === dist[goal];
  }

  // ------------------------------------------------------------ backend
  let manifest = null;
  const sessions = {};
  const loadManifest = async () => (manifest ||= await (await fetch("models/manifest.json")).json());
  const taskInfo = (name) => manifest.tasks.find((t) => t.name === name);

  function generate(t, difficulty, seed) {
    return t.kind === "maze" ? makeMaze(t, difficulty, seed) : makeSudoku(t, difficulty, seed);
  }
  function valid(t, x, p) { return t.kind === "maze" ? mazeValid(t, x, p) : sudokuValid(t, x, p); }
  function checkInputs(t, inputs) {
    if (!Array.isArray(inputs) || inputs.length !== t.rows * t.cols) throw new Error(`expected ${t.rows * t.cols} cells`);
    if (inputs.some((v) => !Number.isInteger(v) || v < 0 || v >= t.vocab_size)) throw new Error("cell value out of range");
  }

  async function api(path, body) {
    await loadManifest();
    if (path === "/api/tasks") return manifest.tasks;
    if (path === "/api/models") return manifest.models;
    if (path.startsWith("/api/models/")) {
      const id = decodeURIComponent(path.slice("/api/models/".length));
      if (!manifest.details[id]) throw new Error(`unknown model ${id}`);
      return manifest.details[id];
    }
    if (path === "/api/puzzles") {
      const t = taskInfo(body.task);
      const seed = body.seed ?? Math.floor(Math.random() * 2 ** 31);
      return { task: t.name, seed, difficulty: body.difficulty, ...generate(t, body.difficulty, seed) };
    }
    if (path === "/api/classical") {
      const t = taskInfo(body.task);
      checkInputs(t, body.inputs);
      const start = performance.now();
      if (t.kind === "maze") {
        const solution = mazeSolve(t, body.inputs);
        return { solution, ms: performance.now() - start };
      }
      const sols = sudokuSolutions(body.inputs, t, 2);
      return { solution: sols[0] || null, ms: performance.now() - start, unique: sols.length === 1 };
    }
    throw new Error(`not available in the static demo: ${path}`);
  }

  async function solve(body) {
    await loadManifest();
    const info = manifest.models.find((m) => m.id === body.model_id);
    if (!info) throw new Error(`unknown model ${body.model_id}`);
    const t = taskInfo(info.task);
    checkInputs(t, body.inputs);
    sessions[info.id] ||= ort.InferenceSession.create(`models/${info.id}.onnx`, { executionProviders: ["wasm"] });
    const session = await sessions[info.id];
    const L = body.inputs.length;
    const tokens = new ort.Tensor("int64", BigInt64Array.from(body.inputs.map(BigInt)), [1, L]);
    const out = await session.run({ tokens });
    const logits = out.logits.data, halts = out.halt_prob.data;
    const [, S, , V] = out.logits.dims;
    const steps = [];
    let previous = body.inputs;
    for (let k = 0; k < Math.min(S, body.max_steps || S); k++) {
      const prediction = new Array(L), confidence = new Array(L);
      for (let i = 0; i < L; i++) {
        const base = (k * L + i) * V;
        let best = 0, max = -Infinity, sum = 0;
        for (let v = 0; v < V; v++) if (logits[base + v] > max) { max = logits[base + v]; best = v; }
        for (let v = 0; v < V; v++) sum += Math.exp(logits[base + v] - max);
        prediction[i] = best;
        confidence[i] = Math.round((1 / sum) * 1e4) / 1e4;
      }
      const changed = prediction.reduce((acc, v, i) => acc + (v !== previous[i]), 0);
      const halt = halts[k];
      steps.push({ type: "step", step: k + 1, prediction, confidence, halt_prob: halt, changed, valid: valid(t, body.inputs, prediction) });
      previous = prediction;
      if (body.stop_on_halt && halt > 0.5) break;
    }
    return steps;
  }

  if (window.ort && window.RECURSA_ORT_BASE) ort.env.wasm.wasmPaths = window.RECURSA_ORT_BASE;
  window.RecursaDemo = { api, solve };
})();
