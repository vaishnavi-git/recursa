# Recursa

[![CI](https://github.com/vaishnavi-git/recursa/actions/workflows/ci.yml/badge.svg)](https://github.com/vaishnavi-git/recursa/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-live-2f7d6d)](https://vaishnavi-git.github.io/recursa/)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A lab for tiny recursive reasoning models.** Train them, compare them,
export them, and watch them refine an answer one supervision step at a time.

Recursa implements the 2025–2026 line of work on small networks that reason
by recursion instead of scale: the [Tiny Recursive Model][trm] (TRM), the
[Hierarchical Reasoning Model][hrm] (HRM), a Mamba-2/attention hybrid in the
spirit of [Wang & Reid (2026)][mamba-trm], and two non-recursive or naive
recursive baselines. All of them run under the same deep-supervision trainer,
on puzzle generators with a guaranteed unique answer.

**[▶ Try the live demo](https://vaishnavi-git.github.io/recursa/)**: the models run in
your browser through ONNX Runtime Web, with no server and no install.

![Recursa web app: a TRM solving a 6x6 Sudoku, with the per-step reasoning trace](docs/images/ui.png)

## What it shows

On minimal-clue 6×6 Sudoku, every model is trained on the same 1,000 base puzzles
with symmetry augmentation, then tested on 1,000 unseen puzzles:

| model | params | layers / step | solved @ 8 steps | solved @ 16 steps |
|---|---:|---:|---:|---:|
| TRM, hybrid mixer (Mamba-2 SSD + attention) | 442K | 20 | **99.5%** | **99.7%** |
| TRM (attention) | 402K | 20 | 96.5% | 98.6% |
| TRM with bidirectional Mamba-2 SSD mixer | 481K | 20 | 95.6% | 96.1% |
| HRM (two modules) | 798K | 12 | 96.3% | 97.1% |
| Looped transformer (full backprop) | 402K | 8 | 98.4% | 99.3% |
| Plain 8-layer transformer (no recursion) | 1,590K | 8 | 73.3% | n/a |
| scikit-learn HGB, one cell at a time | | | 97.4% (465 ms/puzzle) | |
| scikit-learn HGB, all cells at once | | | 0.0% | |

* **The hybrid mixer wins.** Replacing TRM's first attention layer with a
  bidirectional Mamba-2 SSD layer, as proposed by [Wang & Reid (2026)][hybrid],
  gives the best model: 99.5% solved, halting after 1.4 steps on average.
* **Recursion beats size.** The non-recursive transformer has 4× the parameters
  of TRM and still solves 25 points fewer puzzles.
* **Thinking longer helps at test time.** Models trained with 8 supervision steps
  keep improving when allowed 16 (TRM: 96.5% → 98.6%). The app plots this curve for every model.
* **Iteration is the key ingredient, not the architecture.** A
  gradient-boosted tree that fills cells one at a time almost matches the
  networks, while the same tree predicting all cells at once solves nothing.
  On this small task, a naive looped transformer does as well as TRM, in line
  with the findings of [Tiny Autoregressive Recursive Models][tarm].
* **The networks rediscover the rules.** Scored against Sudoku's constraint
  graph, single attention heads put up to 90% of their attention on the cell's
  row, column and box, against 33% for uniform attention. In TRM, one layer
  checks constraints and the other mixes globally (`recursa attention`).

Full tables, the attention analysis, and the inference benchmarks are in [docs/RESULTS.md](docs/RESULTS.md).

## Features

| | |
|---|---|
| **Models** (PyTorch) | TRM, HRM, looped transformer and plain transformer behind one `step(carry, tokens)` interface; pluggable sequence mixers: attention, token-mixing MLP, bidirectional **Mamba-2 SSD**, hybrid |
| **Training** | deep supervision, adaptive computation time (halting head), EMA weights, stablemax loss, warm-up + cosine LR, AdamW, CUDA / Apple MPS / CPU, TensorBoard + JSONL logs, YAML configs validated by pydantic |
| **Tasks** | Sudoku 4×4 / 6×6 / 9×9 (unique solution guaranteed) and shortest-path mazes with loops, generated procedurally with label-preserving augmentation |
| **Evaluation** | accuracy after every supervision step, halting statistics, rule validity, test-time compute curves, attention scored against the puzzle's constraint graph |
| **Baselines** | exact backtracking search, scikit-learn classifiers (HGB, random forest, logistic regression) on constraint features, one-shot and iterative |
| **Deployment** | safetensors checkpoints, ONNX export with the recursion unrolled (checked against ONNX Runtime), FastAPI with NDJSON streaming, Docker image, GitHub Pages demo |
| **Web app** | step-by-step playback, per-cell confidence, halt probability, side-by-side model comparison, editable puzzles, click-a-cell attention overlay, training and test-time compute charts |

## Quick start

```bash
git clone https://github.com/vaishnavi-git/recursa && cd recursa
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
recursa serve            # http://127.0.0.1:8000, serves the pretrained models in models/
```

Or with Docker:

```bash
docker compose up --build   # http://localhost:8000
```

## Train and evaluate

```bash
recursa train configs/sudoku6_trm.yaml                 # ~6 min on an Apple M2
recursa train configs/sudoku6_trm.yaml --set model.mixer=ssd --set name=my-ssd
recursa eval runs/sudoku6-trm --steps 32                # accuracy after every step
recursa solve runs/sudoku6-trm --seed 7                 # watch one puzzle in the terminal
recursa baseline --task sudoku6 --model hgb             # classical + scikit-learn baselines
recursa attention runs/sudoku6-trm                      # which heads learned the rules
recursa export runs/sudoku6-trm                         # ONNX + parity check
recursa compare runs/*/                                 # markdown results table
tensorboard --logdir runs
./scripts/train_all.sh                                  # reproduce every shipped model
```

Every run directory holds `model.safetensors`, the full `config.json`,
`eval.json` with per-step curves, and `metrics.jsonl`. Point the server at
any folder of runs with `recursa serve --models runs`.

## REST API

```bash
curl -s localhost:8000/api/models
curl -s -X POST localhost:8000/api/puzzles -H 'content-type: application/json' \
     -d '{"task": "sudoku6", "difficulty": "hard"}'
curl -s -X POST localhost:8000/api/solve/stream -H 'content-type: application/json' \
     -d '{"model_id": "sudoku6-trm", "inputs": [0,0,3,0,...], "max_steps": 8}'   # NDJSON, one line per step
```

All endpoints are listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#rest-api), and interactive docs are at `/docs`.

## How a Tiny Recursive Model thinks

```mermaid
flowchart LR
    x[puzzle x] --> R
    subgraph R[one supervision step]
        direction TB
        Z["z ← net(z + x + y)<br/>n times"] --> Y["y ← net(y + z)"]
        Y -->|repeat T times| Z
    end
    R --> O[answer logits]
    R --> H[halt probability]
    R -. "carry (y, z), detached" .-> R
```

One two-layer network does everything. Each supervision step refines a latent
scratchpad `z` several times, then rewrites the answer `y`. Gradients flow only
through the last of `T` recursions, the state is carried detached into the next
step, and a halting head learns when the answer is already correct. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system, and
[docs/PAPERS.md](docs/PAPERS.md) for the research and where this code departs from it.

## Project layout

```
src/recursa/
├── tasks/        Sudoku and maze generators, validators, classical solvers
├── models/       layers (attention, token MLP, Mamba-2 SSD) and architectures
├── training/     losses and the deep-supervision trainer
├── baselines/    scikit-learn baselines
├── server/       FastAPI app and the web UI (static/)
├── evaluation.py inference.py interpret.py export.py checkpoint.py data.py config.py cli.py
configs/          one YAML per experiment
models/           pretrained checkpoints served by the app
scripts/          train_all.sh, build_site.py, benchmark_inference.py, check_models.py
tests/            pytest suite (tasks, models, training, API, ONNX, CLI)
```

## Development

```bash
pip install -e ".[dev]"
pytest                     # about 60 tests, ~15 s on a laptop
ruff check src tests scripts && ruff format --check src tests scripts
```

CI runs lint and tests on Python 3.10 and 3.12, checks that the shipped models
still solve puzzles, builds the Docker image and smoke-tests the API. A second
workflow exports the models to ONNX and deploys the browser demo to GitHub Pages.

## Limitations

These are scaled-down reproductions sized for a laptop: models of 0.4–1.6M
parameters and 4–9K optimizer steps, on puzzles generated here rather than the
papers' Sudoku-Extreme, Maze-Hard or ARC-AGI. The numbers compare architectures
under one controlled setup and are not a reproduction of the papers' headline
results. The SSD mixer is a compact reimplementation of the Mamba-2 dual form,
not the authors' kernels.

## References

* Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks*, 2025. [arXiv:2510.04871][trm]
* Wang et al., *Hierarchical Reasoning Model*, 2025. [arXiv:2506.21734][hrm]
* Wang & Reid, *Tiny Recursive Reasoning with Mamba-2 Attention Hybrid*, 2026. [arXiv:2602.12078][mamba-trm]
* Rauba, Fanconi & van der Schaar, *Tiny Autoregressive Recursive Models*, 2026. [arXiv:2603.08082][tarm]
* Dao & Gu, *Transformers are SSMs* (Mamba-2), 2024. [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)

More in [docs/PAPERS.md](docs/PAPERS.md).

## License

MIT

[trm]: https://arxiv.org/abs/2510.04871
[hrm]: https://arxiv.org/abs/2506.21734
[mamba-trm]: https://arxiv.org/abs/2602.12078
[hybrid]: https://arxiv.org/abs/2602.12078
[tarm]: https://arxiv.org/abs/2603.08082
