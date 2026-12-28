"""Fetch the Ahsan Dub repository on Kaggle and run the latest cell.

Usage in a Kaggle notebook cell:
    %run /path/to/fetch_and_run_kaggle.py
Or copy/paste the contents into a Kaggle notebook cell.
"""

import os
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/ahsan00432/dubbing-.git"
BRANCH = "arena/e5d6c544-dubbing"
REPO_DIR = Path("/tmp/dubbing-")
CELL_PATH = REPO_DIR / "kaggle_cell_latest.py"


def fetch_repo() -> Path:
    if not REPO_DIR.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, str(REPO_DIR)],
            check=True,
        )
    else:
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "checkout", "-B", BRANCH, f"origin/{BRANCH}"],
            check=True,
        )
    return CELL_PATH


if __name__ == "__main__":
    # Re-run Stage 7 onward using the fixed stage7_align.py (keeps Stages 1-6 cached).
    os.environ["AHSAN_START_FROM_STAGE"] = "stage7_alignment"
    cell = fetch_repo()
    print(f"Ready: {cell}")
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is not None:
            ip.run_line_magic("run", str(cell))
        else:
            print(f"Not in IPython/Kaggle. Run inside a notebook: %run {cell}")
    except ImportError:
        print(f"Not in IPython/Kaggle. Run inside a notebook: %run {cell}")
