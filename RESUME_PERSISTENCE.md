# Persistent Resume — surviving cell/kernel restarts

## Problem

Checkpoints and stage outputs lived under `/tmp/ahsan_dub_work/<lang>/`
(`runs/<run_id>/stage1…10`, `checkpoints/<run_id>/*.json`). `/tmp` is wiped
when the Kaggle kernel restarts, so a restarted cell found no checkpoints
and re-ran every stage. Three further factors broke resume even in-session:

- cell `RESUME = False` passed `--fresh` unconditionally;
- `AHSAN_RUN_ID` was a fresh timestamp+pid on every launch;
- `.vtt` inputs were re-converted each launch with a new mtime, changing
  the input signature → new `run_id` → orphaned previous run.

## Fix (this cell)

| Factor | Before | After |
|---|---|---|
| Work root | `/tmp/ahsan_dub_work/<lang>` | `/kaggle/working/ahsan_dub_work/<lang>` (persistent across restarts); `/tmp` fallback off-Kaggle; `AHSAN_WORK_ROOT` env still wins |
| Resume toggle | `RESUME = False` | `RESUME = True` |
| `AHSAN_RUN_ID` | timestamp + pid | deterministic `<lang>-mode<N>-<video-stem>-<srt-stem>` |
| Staged `.vtt` | fresh mtime each launch | source mtime preserved via `os.utime` (like `copy2` for `.srt`) |
| Stage 6 cache on resume | silent clips treated as valid | manifest re-validated: corrupt translation shapes, or silent clips with speakable text, invalidate → Stage 6 regenerates with recovered text |

`run_id` itself (`signature[:16]`) was already deterministic: settings +
input name/size/mtime + SRT content hash. With the root persistent and
mtimes preserved, the same inputs + settings reproduce the same `run_id`
after any restart, and every validated stage is skipped
(`SKIPPED <stage>: checkpoint and outputs are valid`).

At launch the cell prints a resume probe, e.g.
`Resume: work root /kaggle/working/ahsan_dub_work/hi (persistent /kaggle/working); previous checkpoint run(s): 42ef054729118fa7; RESUME=True`.

## Notes / limits

- First run under the new root starts fresh (nothing to migrate: the old
  `/tmp` checkpoints were bound to the old kernel). From then on, restarts
  resume.
- Changing pipeline **settings** intentionally starts a new signature/run —
  those outputs would differ, so they must not be reused.
- Model caches (`HF_HOME`, venv) still live in `/tmp` and re-download/rebuild
  after a kernel restart; this costs minutes, but no stage compute repeats.
- If you Save a Version, `/kaggle/working` contents are captured like any
  output — keep an eye on the working-directory size budget for very long
  inputs (the pipeline's storage guard already tracks the work root).
