"""Deep-supervision training loop with adaptive halting (ACT) and EMA weights.

This follows the TRM recipe: every batch is unrolled for up to ``n_sup``
supervision steps, each step gets its own loss and optimizer update, the
recurrent state is carried (detached) into the next step, and samples whose
halt head fires stop early so compute goes to the puzzles that still need it.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from recursa.checkpoint import EVAL, METRICS, save_checkpoint
from recursa.config import ExperimentConfig
from recursa.data import BatchSampler, load_split
from recursa.evaluation import evaluate
from recursa.models import build_model, count_parameters
from recursa.tasks import get_task
from recursa.training.losses import halt_loss, token_loss
from recursa.utils import resolve_device, seed_everything


class MetricLogger:
    def __init__(self, run_dir: Path, tensorboard: bool):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.file = (run_dir / METRICS).open("w")
        self.writer = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(str(run_dir / "tb"))
            except ImportError:  # tensorboard is an optional extra
                self.writer = None

    def log(self, step: int, values: dict) -> None:
        self.file.write(json.dumps({"step": step, **values}) + "\n")
        self.file.flush()
        if self.writer:
            for key, value in values.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    self.writer.add_scalar(key, value, step)

    def close(self) -> None:
        self.file.close()
        if self.writer:
            self.writer.close()


def _lr_lambda(cfg) -> callable:
    def schedule(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine

    return schedule


def _param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and "embed" not in name else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class Trainer:
    def __init__(self, cfg: ExperimentConfig, progress: bool = True):
        self.cfg = cfg
        self.progress = progress
        seed_everything(cfg.train.seed)
        self.device = resolve_device(cfg.train.device)
        self.task = get_task(cfg.data.task)
        self.train_split = load_split(cfg.data, "train")
        self.test_split = load_split(cfg.data, "test")
        self.model = build_model(cfg.model, self.task.spec).to(self.device)
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        t = cfg.train
        self.optimizer = torch.optim.AdamW(
            _param_groups(self.model, t.weight_decay), lr=t.lr, betas=(t.beta1, t.beta2)
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, _lr_lambda(t))
        self.run_dir = cfg.run_dir
        self.step = 0

    @torch.no_grad()
    def _update_ema(self) -> None:
        decay = min(self.cfg.train.ema_decay, (1 + self.step) / (10 + self.step))
        for p_ema, p in zip(self.ema.parameters(), self.model.parameters(), strict=True):
            p_ema.lerp_(p.detach(), 1 - decay)

    def _evaluate(self, n_puzzles: int, n_steps: int):
        split = self.test_split
        return evaluate(
            self.ema,
            self.task,
            split.inputs[:n_puzzles],
            split.labels[:n_puzzles],
            n_steps=n_steps,
            device=self.device,
        )

    def train(self) -> dict:
        cfg, t = self.cfg, self.cfg.train
        logger = MetricLogger(self.run_dir, t.tensorboard)
        sampler = iter(
            BatchSampler(self.task, self.train_split, t.batch_size, cfg.data.augment, t.seed)
        )
        n_params = count_parameters(self.model)
        self._print(
            f"[recursa] {cfg.name}: {cfg.model.arch}/{cfg.model.mixer} on {cfg.data.task} "
            f"({n_params / 1e6:.2f}M params, device={self.device}, "
            f"train={len(self.train_split)}, test={len(self.test_split)})"
        )
        best_exact, started = -1.0, time.time()
        window: dict[str, float] = {}
        window_n = 0
        self.model.train()
        while self.step < t.steps:
            x, y = next(sampler)
            mask = torch.from_numpy(self.task.loss_mask(x.numpy())).to(self.device)
            x, y = x.to(self.device), y.to(self.device)
            carry = self.model.initial_carry(x.shape[0], self.device)
            for sup in range(t.n_sup):
                if self.step >= t.steps:
                    break
                carry, logits, halt = self.model.step(carry, x)
                pred = logits.argmax(dim=-1)
                solved = (pred == y).all(dim=-1)
                loss_tok = token_loss(logits, y, t.loss).mean()
                loss_halt = halt_loss(halt, solved).mean()
                loss = loss_tok + t.halt_loss_weight * loss_halt
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                self.step += 1
                self._update_ema()

                with torch.no_grad():
                    hits = ((pred == y) & mask).sum() / mask.sum().clamp(min=1)
                    stats = {
                        "loss": loss.item(),
                        "loss_token": loss_tok.item(),
                        "loss_halt": loss_halt.item(),
                        "train_cell_acc": hits.item(),
                        "train_exact": solved.float().mean().item(),
                        "grad_norm": float(grad_norm),
                        "sup_step": sup + 1,
                    }
                for key, value in stats.items():
                    window[key] = window.get(key, 0.0) + value
                window_n += 1

                if self.step % t.log_every == 0:
                    avg = {k: round(v / window_n, 5) for k, v in window.items()}
                    avg["lr"] = self.scheduler.get_last_lr()[0]
                    avg["elapsed_s"] = round(time.time() - started, 1)
                    logger.log(self.step, avg)
                    window, window_n = {}, 0
                    if self.step % (t.log_every * 4) == 0:
                        self._print(
                            f"  step {self.step:>6}  loss {avg['loss']:.4f}  "
                            f"cell {avg['train_cell_acc']:.3f}  exact {avg['train_exact']:.3f}  "
                            f"sup {avg['sup_step']:.1f}  {avg['elapsed_s']:.0f}s"
                        )

                if self.step % t.eval_every == 0 or self.step == t.steps:
                    result = self._evaluate(t.eval_size, t.n_sup)
                    logger.log(
                        self.step,
                        {
                            "eval_cell_acc": result.cell_accuracy[-1],
                            "eval_exact": result.final_exact,
                            "eval_halted_acc": result.halted_accuracy,
                            "eval_mean_halt_step": result.mean_halt_step,
                        },
                    )
                    self._print(
                        f"  eval @ {self.step}: cell {result.cell_accuracy[-1]:.3f}  "
                        f"exact {result.final_exact:.3f}  halted {result.halted_accuracy:.3f}"
                    )
                    if result.final_exact >= best_exact:
                        best_exact = result.final_exact
                        save_checkpoint(self.ema, cfg, self.run_dir, self._summary(started))

                if t.act and sup < t.n_sup - 1:
                    keep = (halt.detach() <= 0).nonzero(as_tuple=True)[0]
                    if keep.numel() == 0:
                        break
                    if keep.numel() < x.shape[0]:
                        x, y, mask = x[keep], y[keep], mask[keep]
                        carry = tuple(c[keep] for c in carry)
        logger.close()
        return self.finalize(started)

    def finalize(self, started: float) -> dict:
        """Full test-set evaluation of the best checkpoint, at 2x the trained steps."""
        from recursa.checkpoint import load_checkpoint

        model, _, _, _ = load_checkpoint(self.run_dir, self.device)
        steps = self.cfg.train.n_sup * 2
        split = self.test_split
        result = evaluate(model, self.task, split.inputs, split.labels, steps, self.device)
        report = {
            "trained_sup_steps": self.cfg.train.n_sup,
            "test": result.to_dict(),
            **self._summary(started),
        }
        (self.run_dir / EVAL).write_text(json.dumps(report, indent=2))
        k = self.cfg.train.n_sup - 1
        self._print(
            f"[recursa] done: exact@{k + 1} {result.exact_accuracy[k]:.3f}, "
            f"exact@{steps} {result.final_exact:.3f}, cell {result.cell_accuracy[k]:.3f}, "
            f"halted {result.halted_accuracy:.3f} -> {self.run_dir}"
        )
        return report

    def _summary(self, started: float) -> dict:
        return {
            "train_steps": self.step,
            "train_seconds": round(time.time() - started, 1),
            "device": str(self.device),
            "train_size": len(self.train_split),
            "test_size": len(self.test_split),
        }

    def _print(self, msg: str) -> None:
        if self.progress:
            print(msg, flush=True)
