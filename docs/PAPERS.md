# Research behind Recursa

Recursa reimplements and compares a line of 2025–2026 work on *small recursive
reasoners*: networks of a few million parameters that solve hard puzzles by
applying the same tiny network over and over, instead of being large.
This page lists the papers, what each one contributes, and where this code
follows them or deliberately departs from them.

## Core models

### Hierarchical Reasoning Model (HRM)
Wang et al., 2025. [arXiv:2506.21734](https://arxiv.org/abs/2506.21734)

Two recurrent transformer modules at different speeds: a fast low-level
module updated several times per slow high-level update. It is trained with
*deep supervision* (the recurrent state is carried, detached, across several
supervised segments), a one-step gradient approximation instead of
backpropagation through time, and adaptive computation time (ACT) learned
with Q-learning. With 27M parameters and about 1K training examples it
reported strong results on Sudoku-Extreme, Maze-Hard and ARC-AGI.

*In Recursa:* `HierarchicalReasoningModel` (`arch: hrm`) keeps the two
modules, the cycle structure and the one-step gradient. The halting head is
trained with the same binary "is the answer correct?" loss as TRM rather than
HRM's Q-learning, so the two models differ only in their recursion.

### Tiny Recursive Model (TRM)
Jolicoeur-Martineau, 2025. *Less is More: Recursive Reasoning with Tiny
Networks.* [arXiv:2510.04871](https://arxiv.org/abs/2510.04871)

TRM strips HRM down to one two-layer network and two states: the current
answer `y` and a latent scratchpad `z`. One recursion is `n` latent updates
`z ← net(x + y + z)` followed by one answer update `y ← net(y + z)`. Each
supervision step runs `T` recursions, only the last with gradients, and up
to 16 supervision steps are used. The paper reports 87.4% on Sudoku-Extreme
with an MLP token mixer (5M parameters) against 55% for HRM, and 45% / 8% on
ARC-AGI-1 / ARC-AGI-2 with 7M parameters. It drops HRM's fixed-point
justification and its extra ACT forward pass: halting is a single BCE head.

*In Recursa:* `TinyRecursiveModel` (`arch: trm`) follows this algorithm
exactly. The defaults are smaller so a laptop can train them
(`d_model=128`, `n=4`, `T=2`, 8 supervision steps rather than 512, 6, 3 and
16), positions use learned absolute embeddings instead of RoPE, and ACT
drops halted samples from the current batch instead of TRM's
carry-replacement scheme. Stablemax loss and EMA weights (0.999) follow the
paper.

## 2026 follow-ups that shaped the comparisons

### Tiny Recursive Reasoning with Mamba-2 Attention Hybrid
Wang & Reid, 2026 (ICLR 2026 Latent & Implicit Thinking workshop).
[arXiv:2602.12078](https://arxiv.org/abs/2602.12078)

Replaces TRM's transformer blocks with Mamba-2 hybrid operators at parameter
parity (about 6.8M parameters) and reports 45.88% vs 43.88% pass@2 on
ARC-AGI-1, with a larger gain at pass@100. The authors read this as better
coverage of candidate answers with similar top-1 selection.

*In Recursa:* `mixer: ssd` is a bidirectional Mamba-2 SSD layer evaluated in
its exact quadratic dual form (cheap for grids of 36–225 cells), and
`mixer: hybrid` alternates SSD and attention layers. A unit test checks the
dual form against the sequential state-space recurrence. This is a compact
reimplementation for comparison, not the authors' code.

### Tiny Autoregressive Recursive Models
Rauba, Fanconi & van der Schaar, 2026 (ICLR 2026 workshop, spotlight).
[arXiv:2603.08082](https://arxiv.org/abs/2603.08082)

Moves step by step from a standard transformer to an autoregressive TRM
under a controlled setup on character-level algorithmic tasks. Some
two-level refinement baselines do well, but the full autoregressive TRM shows
no reliable gain. This is why Recursa includes non-TRM recursion baselines:
a weight-tied looped transformer and a plain deep transformer.

### Related analyses
* *Tiny Recursive Models on ARC-AGI-1: Inductive Biases, Identity
  Conditioning, and Test-Time Compute.*
  [arXiv:2512.11847](https://arxiv.org/abs/2512.11847). Asks how much of TRM's
  score comes from test-time compute and dataset priors. Recursa's per-step
  evaluation, run to twice the trained number of steps, measures that
  directly on its own tasks.
* *Test-time Adaptation of Tiny Recursive Models.*
  [arXiv:2511.02886](https://arxiv.org/abs/2511.02886)
* Asadulaev et al., latent reasoning as policy improvement.
  [arXiv:2511.16886](https://arxiv.org/abs/2511.16886)
* *Recursive Stem Model*, a restructured TRM backbone.
  [arXiv:2603.15641](https://arxiv.org/abs/2603.15641)

## Supporting techniques

| Technique | Source | Where |
|---|---|---|
| Stablemax cross-entropy | Prieto et al., 2025, *Grokking at the Edge of Numerical Stability*, [arXiv:2501.04697](https://arxiv.org/abs/2501.04697) | `training/losses.py` |
| Structured state-space duality (Mamba-2) | Dao & Gu, 2024, [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) | `models/layers.py: SSDMixer` |
| Adaptive computation time | Graves, 2016, [arXiv:1603.08983](https://arxiv.org/abs/1603.08983) | halting head + ACT in `training/trainer.py` |
| Weight-tied depth (looped baseline) | Dehghani et al., 2018, *Universal Transformers*, [arXiv:1807.03819](https://arxiv.org/abs/1807.03819) | `LoopedTransformer` |
| Token-mixing MLP | Tolstikhin et al., 2021, *MLP-Mixer*, [arXiv:2105.01601](https://arxiv.org/abs/2105.01601) | `TokenMixingMLP` |

All numbers quoted above are the authors' own; Recursa's measurements are in
[RESULTS.md](RESULTS.md).
