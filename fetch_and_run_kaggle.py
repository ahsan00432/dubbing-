"""Fetch the Ahsan Dub repository on Kaggle and run the latest cell.

All pipeline logs are redirected to a `.log` file in the working directory
(`/kaggle/working/pipeline_<timestamp>.log`). Only the final Coverage report
UI is printed to the notebook output.

Usage in a Kaggle notebook cell:
    %run /path/to/fetch_and_run_kaggle.py
Or copy/paste the contents into a Kaggle notebook cell.
"""

import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

REPO_URL = "https://github.com/ahsan00432/dubbing-.git"
BRANCH = "arena/e5d6c544-dubbing"
REPO_DIR = Path("/tmp/dubbing-")
CELL_PATH = REPO_DIR / "kaggle_cell_latest.py"


def _log_path() -> Path:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return work_dir / f"pipeline_{stamp}.log"


def _extract_coverage_ui(log_text: str) -> str:
    """Return the Coverage report block from the pipeline log, if present."""
    lines = log_text.splitlines()
    start = None
    for idx, line in enumerate(lines):
        if "Coverage report" in line:
            start = idx
    if start is None:
        return ""
    return "\n".join(lines[start:])


def fetch_repo() -> Path:
    if not REPO_DIR.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, str(REPO_DIR)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "checkout", "-B", BRANCH, f"origin/{BRANCH}"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return CELL_PATH


if __name__ == "__main__":
    # Start from the beginning (Stage 1).
    os.environ["AHSAN_START_FROM_STAGE"] = ""
    log_file = _log_path()
    real_stdout = sys.stdout

    try:
        cell = fetch_repo()
    except Exception as exc:
        print(f"Fetch failed: {type(exc).__name__}: {exc}", file=real_stdout)
        raise

    try:
        from IPython import get_ipython

        ip = get_ipython()
    except ImportError:
        ip = None

    if ip is None:
        print(f"Not in IPython/Kaggle. Run inside a notebook: %run {cell}", file=real_stdout)
        raise SystemExit(0)

    print(f"Running silently. Full log: {log_file}", file=real_stdout, flush=True)
    run_error = None
    with open(log_file, "w", encoding="utf-8", errors="replace") as fh:
        try:
            with redirect_stdout(fh), redirect_stderr(fh):
                ip.run_line_magic("run", str(cell))
        except Exception as exc:
            run_error = exc
            fh.write(f"\n[fetch_and_run_kaggle] RUN ERROR: {type(exc).__name__}: {exc}\n")

    try:
        coverage_ui = _extract_coverage_ui(log_file.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        coverage_ui = ""

    if coverage_ui:
        print(coverage_ui, file=real_stdout)
    elif run_error is not None:
        print(f"Pipeline exited with error: {type(run_error).__name__}: {run_error}", file=real_stdout)
    else:
        print("Finished (no Coverage report block found in log).", file=real_stdout)
    print(f"Full log saved to: {log_file}", file=real_stdout)
