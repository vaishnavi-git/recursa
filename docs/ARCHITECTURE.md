# Architecture

```mermaid
flowchart LR
    subgraph data[Data]
        gen[Task generators<br/>Sudoku 4/6/9 · Maze] --> cache[(npz cache)]
        cache --> sampler[BatchSampler<br/>+ symmetry augmentation]
    end
    subgraph train[Training · PyTorch]
        sampler --> trainer[Trainer<br/>deep supervision · ACT · EMA]
        trainer --> ckpt[(checkpoint dir<br/>safetensors + config + eval)]
        trainer --> tb[TensorBoard / metrics.jsonl]
    end
    subgraph serve[Serving]
        ckpt --> solver[Solver<br/>step-by-step traces]
        solver --> api[FastAPI<br/>REST + NDJSON stream]
        api --> ui[Web UI<br/>vanilla JS + SVG]
        ckpt --> onnx[ONNX export<br/>ONNX Runtime parity check]
    end
    gen --> baselines[Baselines<br/>backtracking · scikit-learn]
```

## Package layout

| Module | Responsibility |
|---|---|
| `recursa.tasks` | Puzzle families behind one `Task` interface: generate, augment, validate, solve classically. Sudoku of any box shape; mazes with a unique shortest path. |
| `recursa.data` | Deterministic train/test generation with disjoint seeds, on-disk caching, an infinite augmented batch stream. |
| `recursa.models` | `ReasoningModel` base class and four architectures (TRM, HRM, looped, plain transformer) over pluggable mixers (attention, token MLP, Mamba-2 SSD, hybrid). |
| `recursa.training` | Losses (softmax / stablemax CE, halt BCE) and the deep-supervision trainer. |
| `recursa.evaluation` | Accuracy after every supervision step, halting statistics, rule validity. |
| `recursa.inference` | Thread-safe `Solver` that yields a `StepTrace` per supervision step. |
| `recursa.export` | ONNX export with the recursion unrolled; ONNX Runtime inference. |
| `recursa.baselines` | Constraint features + scikit-learn classifiers, one-shot and iterative. |
| `recursa.server` | FastAPI app and static single-page UI. |
| `recursa.cli` | `recursa train / eval / solve / generate / baseline / export / serve / compare`. |

## One supervision step of TRM

```mermaid
flowchart TB
    x[puzzle embedding x] --> L
    y0[answer y] --> L
    z0[latent z] --> L
    subgraph rec[latent recursion, repeated T times<br/>first T-1 without gradients]
        L["z ← net(z + x + y)  ×n"] --> A["y ← net(y + z)"]
    end
    A --> head[output head → logits]
    A --> halt[halt head → P(answer correct)]
    A -. detach .-> next[carry y, z to next step]
```

Every architecture implements the same two methods, so the trainer,
evaluator, server and exporter never need to know which one they hold:

```python
carry = model.initial_carry(batch_size, device)
carry, logits, halt_logit = model.step(carry, tokens)   # one supervision step
```

## Training loop

For each batch the trainer runs up to `n_sup` supervision steps. Each step
computes `loss = CE(logits, solution) + w · BCE(halt, answer_is_correct)`,
takes one optimizer step and updates the EMA weights. The carry is detached
between steps. With `act: true`, samples whose halt logit is positive are
dropped from the rest of the batch, so later steps spend compute on the
puzzles that are still unsolved. Periodic evaluation uses the EMA weights,
and the best checkpoint is evaluated on the full test set at twice the
trained number of steps.

## Checkpoint format

```
runs/<name>/
├── model.safetensors   # EMA weights
├── config.json         # full ExperimentConfig + parameter count + training summary
├── eval.json           # per-step test curves (cell, exact, halt rate), halted accuracy
├── metrics.jsonl       # training log, one JSON object per line
└── tb/                 # TensorBoard events (optional)
```

`recursa serve --models <dir>` lists every subfolder that has
`config.json` and `model.safetensors`.

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness, version, model count |
| GET | `/api/tasks` | grid shapes and token names for every task |
| GET | `/api/models` | model summaries with test accuracy |
| GET | `/api/models/{id}` | config, per-step eval curves, training curves |
| POST | `/api/puzzles` | generate a puzzle `{task, difficulty, seed?}` |
| POST | `/api/classical` | exact solver result, timing and uniqueness |
| POST | `/api/solve` | full trace `{model_id, inputs, max_steps?, stop_on_halt?}` |
| POST | `/api/solve/stream` | the same trace as NDJSON, one line per step |
| POST | `/api/attention` | head-averaged attention per layer and its share on constraint peers |

Interactive OpenAPI docs are served at `/docs`.
