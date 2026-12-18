# Results

All runs were trained on one Apple M2 laptop (8 GB, PyTorch MPS backend)
with the configs in [`configs/`](../configs). Each run directory in
[`models/`](../models) keeps its full config, training log and per-step test
curves, so every number below can be regenerated with
`recursa compare models/*/` or `recursa eval models/<name>`.

**Setup.** Puzzles are generated with a unique solution. Training uses 1,000
base puzzles (2,000 for 9×9 Sudoku and mazes) and fresh symmetry augmentations
for every batch; test puzzles come from a disjoint seed stream and are checked
for overlap. "Solved" means every cell of the grid is right. *N* is the number
of supervision steps used in training; *2N* runs the same model for twice as
many steps at test time.

## 6×6 Sudoku, minimal clues (hard), 1,000 test puzzles

All models: `d_model=128`, 4,000 optimizer steps, batch 128.

| model | params | layers / step | cell acc @N | solved @N | solved @2N | solved, stopping at halt | train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRM, attention | 402K | 20 | 0.984 | 0.965 | **0.986** | 0.952 | 6 min |
| HRM, attention | 798K | 12 | 0.988 | 0.963 | 0.971 | 0.924 | 3 min |
| Looped transformer | 402K | 8 | 0.994 | 0.984 | 0.993 | 0.927 | 4 min |
| Plain transformer, 8 layers | 1,590K | 8 | 0.958 | 0.733 | n/a | 0.733 | 7 min |

| TRM, hybrid (SSD + attention) | 442K | 20 | **0.998** | **0.995** | **0.997** | **0.965** | 11 min |
| TRM, Mamba-2 SSD mixer | 481K | 20 | 0.980 | 0.956 | 0.961 | 0.902 | 23 min |
<!-- mixers -->

What stands out:

1. **Recursion beats parameters.** The plain transformer has four times the
   parameters and the same depth per pass as the looped model, but without
   recursion and deep supervision it solves 25 points fewer puzzles.
2. **Test-time compute keeps paying off.** Every recursive model improves when
   run past its training horizon: TRM goes from 96.5% at 8 steps to 98.6% at 16,
   and the looped transformer from 98.4% to 99.3%. The per-step curves are in
   each model's `eval.json` and in the app's *Test-time compute* panel.
3. **On a small grid, TRM's tricks are not needed.** A weight-tied looped
   transformer trained with full backpropagation matches or beats TRM here.
   This agrees with Rauba et al. (2026), who find that simple two-level
   refinement baselines are strong. TRM's no-gradient recursions are a
   memory-saving device that matters more as depth and grid size grow.
4. **Mixing SSD and attention is the best design; pure SSD is not.** The
   hybrid (layer 0 a bidirectional Mamba-2 SSD mixer, layer 1 attention) is
   the strongest model in the study: 99.5% at 8 steps, 99.7% at 16, and it is
   confident early, halting after 1.4 steps on average with 96.5% of halted
   answers correct. This reproduces on Sudoku the gain Wang & Reid (2026)
   report on ARC-AGI. With SSD in *both* layers the model reaches only 95.6%
   and trains about 4× slower on MPS, since the quadratic dual form is not a
   fused kernel here.
5. **The halting head is useful but conservative.** Stopping at the first
   step where the halt probability exceeds 0.5 costs 1–6 points of accuracy
   while saving compute on easy puzzles.

## Baselines: is it the network, or the iteration?

`recursa baseline --task sudoku6 --model hgb` trains a scikit-learn
`HistGradientBoostingClassifier` on hand-made constraint features (remaining
candidates and hidden singles for each cell), using the same training puzzles.

| method | task | cell acc | solved | ms / puzzle |
|---|---|---:|---:|---:|
| classical backtracking (exact) | 6×6 hard | 1.000 | 1.000 | 0.06 |
| HGB, all blank cells at once | 6×6 hard | 0.520 | **0.000** | 52 |
| HGB, commit confident cells, recompute, repeat | 6×6 hard | 0.986 | 0.974 | 465 |
| classical backtracking (exact) | 9×9 medium | 1.000 | 1.000 | 0.44 |
| HGB, all blank cells at once | 9×9 medium | 0.500 | **0.000** | 68 |
| HGB, commit confident cells, recompute, repeat | 9×9 medium | 0.980 | 0.954 | 602 |

The same classifier goes from solving nothing to solving almost everything
once it is allowed to iterate. Iterative refinement, not the model family,
is the ingredient that matters. Recursive networks learn the features and the
refinement rule end to end, and they run all cells in parallel on an
accelerator.

## Inference engines

`python scripts/benchmark_inference.py models/sudoku6-trm` on 256 test
puzzles in one batch, 8 supervision steps (M2 CPU, measured while another
model was training on the GPU):

| engine | ms / puzzle | puzzles / s | solved |
|---|---:|---:|---:|
| PyTorch (CPU) | 18.0 | 55 | 0.973 |
| ONNX Runtime (CPU), recursion unrolled | 49.8 | 20 | 0.973 |
| classical backtracking | 0.15 | 6,808 | 1.000 |

The ONNX graph reproduces PyTorch to within 4e-4 in the logits, and gives the
same final grid on 99.2% of puzzles; the rest differ on cells the model is
unsure about. The exported graph exists for portability: it runs the browser
demo through ONNX Runtime Web. On CPU it is slower than eager PyTorch because
the 8 unrolled steps are one large graph. Neural solvers are not a speed play
on 6×6 Sudoku, where exact search takes microseconds. The point is that a
400K-parameter network *learns* a reasoning procedure from 1,000 examples.

## What the attention layers learned

`recursa attention models/<name>` runs the model on 64 fresh puzzles,
averages each head's attention over every recursion, and measures the share
of a cell's attention that lands on its 12 *peers* (the other cells in its
row, column and box). Uniform attention would give 33%.

| model | layer | share of attention on peers, per head |
|---|---|---|
| TRM | `net.layers.0` | 0.84 · 0.81 · 0.77 · 0.79 |
| TRM | `net.layers.1` | 0.37 · 0.37 · 0.37 · 0.36 |
| Hybrid | `net.layers.1` (layer 0 is SSD) | 0.72 · 0.70 · 0.73 · 0.72 |
| HRM | `low.layers.0` | 0.31 · 0.42 · 0.75 · 0.84 |
| HRM | `low.layers.1` | 0.79 · 0.81 · 0.85 · 0.83 |
| HRM | `high.layers.0` | 0.28 · 0.33 · 0.29 · 0.34 |
| HRM | `high.layers.1` | 0.33 · 0.34 · 0.34 · 0.35 |
| Looped | `net.layers.0` | 0.58 · 0.58 · 0.88 · 0.90 |
| Looped | `net.layers.1` | 0.36 · 0.46 · 0.50 · 0.43 |
| Plain transformer | layers 0–7 | 0.34 – 0.90, most heads above 0.65 |

* Nobody told the models the rules of Sudoku, but every one of them learns
  the constraint graph: individual heads put up to 90% of their attention on
  exactly the cells that can conflict with the current one.
* **TRM specialises its two layers.** Layer 0 checks constraints, and layer 1
  attends almost uniformly, behaving like a global mixing step.
* **In the hybrid, the roles flip.** With an SSD layer doing the sequence
  mixing, the one remaining attention layer becomes a constraint checker
  (72% on peers), where TRM's second layer stayed near uniform.
* **HRM splits the work across modules.** The fast low-level module does the
  constraint checking. The slow high-level module attends uniformly, which fits
  the paper's picture of a local worker and a global planner.
* **The plain transformer learns the constraints too.** Seven of its eight
  layers are constraint-focused. What it lacks is not the rules but the
  chance to apply them repeatedly, which is why it stops at 73%.

The web app shows the same maps: tick *show where a cell looks* and click a cell.

![Attention overlay: the selected cell attends to its row, column and box](images/attention.png)

<!-- more -->
