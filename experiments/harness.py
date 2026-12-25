# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Shared plumbing for the experiment entry points.

Every script in experiments/ follows the same shape:

    from harness import ResultStore, record_run, header
    header("run_grid")
    ...
    store = ResultStore("optimization/grid")
    store.table(summary, "summary.csv")
    record_run("run_grid", config, store.outputs)

Responsibilities
  * put src/ on sys.path so `import factors`, `import data`, ... work from anywhere;
  * write outputs **only** under results/<category>/, never next to the code;
  * append one row per run to results/manifest.csv, so a run can be reproduced from
    the manifest alone (script, arguments, outputs, timestamp).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
RESULTS = PROJECT / "results"
MANIFEST = RESULTS / "manifest.csv"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def header(name: str, **config) -> float:
    """Print a run header and return the start time."""
    print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")
    if config:
        print("config: " + json.dumps(config, ensure_ascii=False))
    return time.time()


def footer(t0: float) -> None:
    print(f"\ndone in {time.time() - t0:.0f}s")


@dataclass
class ResultStore:
    """Writes artifacts under results/<category>/ and remembers what was written."""

    category: str
    root: Path = RESULTS
    outputs: list[str] = field(default_factory=list)

    @property
    def dir(self) -> Path:
        path = self.root / self.category
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _note(self, path: Path) -> Path:
        self.outputs.append(str(path.relative_to(self.root.parent)))
        print(f"  -> {path.relative_to(self.root.parent)}")
        return path

    # ------------------------------------------------------------------ writers
    def table(self, df, name: str, index: bool = False) -> Path:
        path = self.dir / name
        df.to_csv(path, index=index, encoding="utf-8-sig")
        return self._note(path)

    def json(self, obj, name: str) -> Path:
        path = self.dir / name
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        return self._note(path)

    def text(self, content: str, name: str) -> Path:
        path = self.dir / name
        path.write_text(content, encoding="utf-8")
        return self._note(path)

    def npz(self, name: str, **arrays) -> Path:
        import numpy as np
        path = self.dir / name
        np.savez_compressed(path, **arrays)
        return self._note(path)


def record_run(script: str, config: dict, outputs: list[str], seconds: float = 0.0,
               notes: str = "") -> None:
    """Append one reproducibility row to results/manifest.csv."""
    import pandas as pd
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": script,
        "config": json.dumps(config, ensure_ascii=False, sort_keys=True, default=str),
        "outputs": ";".join(outputs),
        "seconds": round(seconds, 1),
        "notes": notes,
    }])
    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST)
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    print(f"  -> manifest: {MANIFEST.relative_to(PROJECT)}")


def results_of(*parts: str) -> Path:
    """Path under results/, created if missing."""
    path = RESULTS.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_path(*parts: str) -> Path:
    return PROJECT.joinpath(*parts)


