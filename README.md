# Ahsan Dub — AI Dubbing Pipeline

Self-contained Kaggle dubbing pipeline (10 stages: separation → diarization →
profiling → translation → TTS → alignment → restore → mix → lipsync, with
broadcast loudness polish). The single-file Kaggle cell embeds the whole
pipeline as a base64 ZIP payload and extracts it at runtime.

## Files

- `kaggle_cell_latest.py` — latest delivered Kaggle cell (use this one).
  sha256 `f7ecdf38bf51ee67f1530f97fb2cb2864d0074d6f58ebe0896b69baca89dcef4`
- `kaggle_cell_maya2_full.py` — canonical cell source, rebuilt by
  `build_kaggle_cell.py` (identical content to `kaggle_cell_latest.py`).
- `ahsan_pipeline/` — authoritative pipeline modules (43 files).
- `tests/` — smoke/regression tests shipped inside the cell payload.
- `build_kaggle_cell.py` — rebuilds/verifies the cell payload from the tree:
  `python3 build_kaggle_cell.py` (or `--check` to verify only).
- `PRODUCTION.md` — production notes, filesystem layout, runbook.
- `migrate_resume_checkpoints.py` — checkpoint migration helper.

## Filesystem layout on Kaggle

- Scratch + model caches: `/tmp/ahsan_dub_work/<lang>/` (ephemeral, rebuilt
  each session).
- Resume checkpoints: `/kaggle/working/ahsan_dub_work/checkpoints/` (persistent).
- Final deliverables: `/kaggle/working/ahsan_dub/<lang>/` (persistent).

## Fetching from a Kaggle notebook

Public repo:

```python
import subprocess
from pathlib import Path

repo = "/tmp/dubbing-"
if not Path(repo).exists():
    subprocess.run(["git", "clone",
                    "https://github.com/ahsan00432/dubbing-.git", repo],
                   check=True)
```

Private repo: add a Kaggle Notebook Secret named `GH_TOKEN`, then:

```python
import subprocess
from pathlib import Path
from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("GH_TOKEN")
repo = "/tmp/dubbing-"
if not Path(repo).exists():
    subprocess.run(["git", "clone",
                    f"https://x-access-token:{token}@github.com/ahsan00432/dubbing-.git",
                    repo], check=True)
```

Then run the latest cell with `%run /tmp/dubbing-/kaggle_cell_latest.py`
in a notebook cell (or copy its contents into a cell).

## Rebuilding the cell after code changes

```bash
python3 build_kaggle_cell.py          # rebuild + verify payload
python3 tests/episode_assurance_smoke.py
python3 -m pytest tests/ -q
```
