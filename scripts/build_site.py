"""Build the static GitHub Pages demo into ``site/``.

The page is the same UI the server ships. ``demo.js`` stands in for the API:
puzzles are generated in JavaScript and every model in ``models/`` is
exported to ONNX (recursion unrolled) and run with ONNX Runtime Web.

Usage: python scripts/build_site.py [--models models] [--out site]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from recursa.export import export_onnx
from recursa.server.app import STATIC, ModelRegistry, model_detail
from recursa.tasks import available_tasks, get_task

ORT_VERSION = "1.31.1"
ORT_BASE = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
REPO = "https://github.com/vaishnavi-git/recursa"
MAX_STEPS = 32


def build(models_dir: Path, out: Path) -> None:
    shutil.rmtree(out, ignore_errors=True)
    (out / "static").mkdir(parents=True)
    (out / "models").mkdir()
    for name in ("app.js", "styles.css", "demo.js"):
        shutil.copy2(STATIC / name, out / "static" / name)

    html = (STATIC / "index.html").read_text()
    html = html.replace('href="/static/', 'href="static/')
    html = html.replace(
        '<a href="/docs" target="_blank" rel="noopener">API docs</a>',
        f'<a href="{REPO}#readme" target="_blank" rel="noopener">Docs</a>',
    )
    html = html.replace(
        '<script src="/static/app.js"></script>',
        f'<script>window.RECURSA_ORT_BASE = "{ORT_BASE}";</script>\n'
        f'  <script src="{ORT_BASE}ort.min.js"></script>\n'
        '  <script src="static/demo.js"></script>\n'
        '  <script src="static/app.js"></script>',
    )
    html = html.replace(
        "one supervision step at a time.</p>",
        "one supervision step at a time. Running in your browser with ONNX Runtime Web.</p>",
    )
    (out / "index.html").write_text(html)

    registry = ModelRegistry(models_dir)
    models, details = [], {}
    for model_id in registry.ids():
        meta = json.loads((models_dir / model_id / "config.json").read_text())
        steps = min(MAX_STEPS, 2 * meta["config"]["train"]["n_sup"])
        path, diff = export_onnx(models_dir / model_id, steps, out / "models" / f"{model_id}.onnx")
        print(f"{model_id}: {steps} steps, {path.stat().st_size / 1e6:.1f} MB, parity {diff:.1e}")
        models.append({**registry.summary(model_id), "onnx_steps": steps})
        details[model_id] = {**model_detail(registry, model_id), "onnx_steps": steps}
    manifest = {
        "tasks": [get_task(name).describe() for name in available_tasks()],
        "models": models,
        "details": details,
    }
    (out / "models" / "manifest.json").write_text(json.dumps(manifest))
    (out / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args()
    build(args.models, args.out)
