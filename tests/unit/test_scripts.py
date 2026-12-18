from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_scripts_compile_and_show_help():
    for script in ("eval_run.py", "ingest_batch.py"):
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help"],
                             capture_output=True, text=True, timeout=60, env={"GEMINI_API_KEY": "x", "PATH": ""})
        assert out.returncode == 0, out.stderr[-400:]
