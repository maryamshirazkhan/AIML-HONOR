"""Part E-1 (Unit V / CO4): package the audit module as a .whl and use it."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from .config import OUTPUT_DIR, ROOT

PKG_DIR = ROOT / "return_audit_pkg"


def build_wheel(dest: Path | None = None) -> Path:
    """Build return_audit-*.whl (needs `setuptools` and `wheel`, see requirements.txt)."""
    dest = Path(dest or OUTPUT_DIR / "dist")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "-w", str(dest), str(PKG_DIR)],
        check=True, capture_output=True, text=True)
    return sorted(dest.glob("return_audit-*.whl"))[-1]


def run(out_dir: Path = OUTPUT_DIR) -> dict:
    out_dir = Path(out_dir)
    try:
        wheel = build_wheel(out_dir / "dist")
        print("Built wheel:", wheel.name)
        print(f"Install it with:  pip install {wheel.relative_to(ROOT)}")
    except (subprocess.CalledProcessError, IndexError) as exc:
        detail = getattr(exc, "stderr", "") or exc
        print("WARNING: wheel build failed -", str(detail).strip()[-300:])

    try:
        import return_audit
    except ImportError:
        # not pip-installed yet: fall back to the source tree
        sys.path.insert(0, str(PKG_DIR))
        import return_audit
        print("(return_audit not installed - using source tree)")
    print("Using return_audit from:", return_audit.__file__)

    report = return_audit.audit_returns(pd.read_csv(out_dir / "merged.csv"))
    print("Audit report:", report)
    return report
