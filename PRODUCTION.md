# Production operations — Ahsan Dub pipeline

Status: P0+P1/P2 readiness implemented as **additive-only** guards. Core logic
(translation, TTS, alignment, mix, rendering, Stage 10) is untouched;
every new behaviour is report-only unless its env switch is set.

## Release gate (end of every run)

`production_gate_<run_id>.json` (in OUTPUT_ROOT) + console verdict:

| Check | Pass threshold (env-tunable) |
|---|---|
| scholar_audit | `translation_scholar_audit.json` flagged lines = 0 |
| episode_review | `needs_review_count` = 0 |
| final_loudness | integrated LUFS within `AHSAN_GATE_LOUDNESS_TOLERANCE_DB` (default 1.0) of target |
| tts_coverage | synthesized/source lines = 1.0 |

Verdict `PASS` or `NEEDS_REVIEW`. Unknown/unavailable metrics count as
needs-review. Enforce (fail the run after artifacts are written) with
`AHSAN_ENFORCE_QUALITY_GATE=1`.

## Effective config dump

Every run writes `effective_config_<run_id>.json`: resolved models +
revisions, feature flags, paths, input file stats, estimated runtime,
package versions, and present/missing secret flags (values never logged).
Unpinned models are listed with a console warning — set the matching
`*_REVISION` env vars in the cell to pin them.

## Runtime budget

`AHSAN_MAX_RUNTIME_SEC=<seconds>` (default `0` = off): before starting
any uncached stage, if elapsed wall time exceeds the budget the run
stops cleanly; completed stages stay checkpointed for resume.

## Input integrity

Default signatures use name+size+mtime plus SRT content hashes.
`AHSAN_CONTENT_HASH_INPUTS=1` additionally SHA-256s every input
(slower on multi-GB video; changes run_id).

## Model cache persistence

Models download under `MODEL_CACHE_ROOT` =
`$AHSAN_MODEL_CACHE_ROOT` or `<work_root>/cache` (persistent
`/kaggle/working/...` on Kaggle) instead of `/tmp`, so new sessions do
not re-download. First run after this change re-downloads once into the
persistent cache. Per-model env overrides still win.

## P1 — reproducibility & operability

- **Model pinning audit:** the effective-config dump and production gate
  now carry `unpinned_models`. Set revision constants in the cell
  (`TRANSLATION_MODEL_REVISION`, `NLLB_TRANSLATION_REVISION`,
  `DIARIZATION_MODEL_REVISION`, `WHISPER_ASR_REVISION`) to verified Hub
  commit SHAs to pin. The default auto-subtitle Whisper model uses the
  already-pinned turbo revision. `AHSAN_REQUIRE_PINNED_MODELS=1` makes
  any remaining unpinned model a gate `NEEDS_REVIEW` (enforced only with
  `AHSAN_ENFORCE_QUALITY_GATE=1`).
- **Package evidence:** the dump records Python/platform plus installed
  versions for the key runtime distributions and the cell package-spec
  fingerprint/count (`AHSAN_PACKAGE_SPEC_*`, set by the outer cell).
- **Warning budget:** diagnostics warnings + fallback counters are
  collected into the gate metrics. `AHSAN_WARNING_BUDGET=<n>` (default
  `0` = disabled) flags runs over budget.
- **Stage heartbeat/timings:** every executed stage writes
  `stage_heartbeat_<run_id>.json` while running and records duration in
  `stage_timings_<run_id>.json`. Interval: `AHSAN_HEARTBEAT_INTERVAL_SEC`
  (default 30; `0` disables). `AHSAN_MAX_STAGE_SEC=<n>` gates the slowest
  stage in the report.
- **Optional stage timeout:** `AHSAN_STAGE_TIMEOUT_SEC=<n>` (default `0`
  = off) installs a main-thread SIGALRM guard around stage execution.
  Leave off unless you specifically need a hard stuck-stage abort; a
  timeout leaves completed stages checkpointed for resume.

## P2 — config safety & portability

- **Run-config validation:** unknown top-level `run_config.json` keys
  (usually stale files from older cells) warn by default and fail only
  with `AHSAN_STRICT_RUN_CONFIG=1`.
- **Input root override:** `INPUT_ROOT` defaults to `/kaggle/input` and
  can be overridden with `AHSAN_INPUT_ROOT` for non-Kaggle layouts.
- **Secret redaction:** effective-config values are recursively scanned
  for exact secret env values (`TOKEN`/`SECRET`/`PASSWORD`/`API_KEY`)
  and redacted before writing; the gate also reports if a secret value
  is found inside persisted diagnostics text (value never stored).

## Golden checks

- CPU logic golden (always): `python3 tests/golden_episode_test.py`
- Full suite: `python3 -m pytest tests/*.py -q` plus the 20 script-style
  files run directly (see episode_assurance block list).
- GPU golden episode (per release, manual on Kaggle): run the smoke
  test on the fixed reference clip; require production gate `PASS`,
  scholar audit 0, voice collisions 0, loudness within tolerance.
  Record the cell SHA-256 with the result.

## Rollback

Keep delivered cell files by SHA-256; rollback = rerun the previous
cell file. Recent: see git/chat history of `refreshed_ahsan_dub_*.py`.

## Preflight checklist (new session)

1. HF_TOKEN secret set (pyannote diarization is gated).
2. Correct cell SHA pinned; Qwen size toggle intended (7B default).
3. Run mode intended (smoke 60s / preview 10min / custom / full).
4. Disk: storage guard prints free space; clear old outputs if warned.
5. First run in a fresh session downloads models into the persistent
   cache — expect several minutes before Stage 1, with progress shown.


## Start-from-stage override

Normal resume skips stages whose checkpoints are valid. When a *later* stage
produces bad output but still checkpoints as "done" (e.g. the Stage 7 bug that
mixed silence for 19/21 lines), use **START_FROM_STAGE** to rerun from a
chosen stage without redoing the whole episode:

```text
cell top:  os.environ["AHSAN_START_FROM_STAGE"] = "stage7_alignment"  (settings section; shipped preset)
run_config.json:  "start_from_stage": "stage7_alignment"   (wins over env)
env:       AHSAN_START_FROM_STAGE=stage7_alignment
```

Accepted values: `0`/`off` (default, normal resume), a number `1`-`10`, a full
stage key (`stage1_separation` ... `stage10_musetalk_visual_lipsync`),
`stage7`-style names, or aliases (`separation`, `prepare`, `diarization`,
`profile`, `translation`, `tts`, `alignment`/`align`, `restore`, `mix`,
`render`). Invalid values fail fast at startup.

Semantics (enforced centrally in `main._run_stage`):

- Stages **before** the target are skipped and their existing output files
  reused as-is. If a required output is missing (fresh run, or a new
  random smoke-test window with a new run directory), that stage simply
  runs instead of being skipped. If the reused outputs do not match
  the current input signature (different/older run), a loud warning is printed
  but the override is honoured; downstream artifact signatures still reflect
  the reused files.
- The target stage **onward always rerun**, even with a valid checkpoint, and
  save fresh checkpoints (so the next normal run resumes cleanly).
- The resolved value is recorded in the effective-config dump as
  `start_from_stage` / `start_from_stage_key`.

Example — after fixing a Stage 7 bug: rerun with
`"start_from_stage": "stage7_alignment"` to keep Stages 1-6 and redo only
alignment, restore, mix, and render.


## No interactive UI — coverage-only display

`pipeline_ui.py` contains no widgets, buttons, or prompts, and the Kaggle
cell dashboard is display-only (run-settings summary, live stage progress,
failure card with auto-saved diagnostic report, result links). The cell
runs unattended from the settings section at the top of the cell
(`VIDEO_NAME`, `RUN_MODE`, `AHSAN_START_FROM_STAGE`, ...). The only "UI"
surface is coverage:

- `pipeline_ui.prepare_unattended_run_config` builds `run_config.json`.
  Its `start_from_stage` default derives from `AHSAN_START_FROM_STAGE`,
  so the cell-top env setting is never blanked out by the generated file.
- `pipeline_ui.show_coverage` renders stage checkpoint coverage plus
  dub-line coverage (clean vs fallback-silence vs silent, from the Stage 7
  alignment report, and TTS clips with audio). `main.py` prints it at the
  end of every run; it is safe to call any time (missing artifacts report
  as unknown) and never raises.

## Audit pass (2026-12-28)

Full-pipeline sweep fixes, each regression-covered in assurance block 19:

- **Checkpoint size floor vs text artifacts** (`utils_gpu`): JSON/SRT/VTT/
  TXT/MD outputs are now validated by content, not the 1024-byte media
  floor. Previously a small `character_bible.json`, `speaker_lines.json`,
  or translated SRT made its stage checkpoint permanently invalid, so
  resume silently reran expensive stages (profiling/diarization/alignment)
  on every restart.
- **Formant-shelf `__enter__` crash** (`broadcast_polish_realism`):
  `soundfile.read()` returns a tuple, not a context manager; the
  `with sf.read(...)` form always raised AttributeError and the engine
  silently fell back. Now reads directly.
- **Stage-4 profiling log** reports the evidence (diarized) line count
  actually profiled instead of the unrelated subtitle-assignment count.

Checked and clean: Python 3.10 syntax/f-string scan, `set_run_directory`
in-place `STAGE_DIRS` mutation (by-value `WORK_ROOT` captures: none),
cell runtime benchmark-patch anchors (simulated end-to-end), all 170
cell `RUN_CONFIG_SETTINGS` keys applied in `config.py`.

## Disk-full guard recovery (2026-12-28)

`_enforce_storage_budget` no longer fails fast when free space drops
below the reserve (default 4 GiB): it first purges regenerable
pipeline-owned caches (uv/pip caches, torch hub checkpoints, incomplete
HF download blobs — never model weights proper) and only raises if
space is still critically low afterwards. `TORCH_HOME` and
`UV_CACHE_DIR` are pinned under the persistent model cache root (like
`HF_HOME`) instead of the small ephemeral `/tmp`. If a session's `/tmp`
is already full of legitimate cached models from before this change,
restart the Kaggle session once; caches repin to the working disk.

## Filesystem layout — temp scratch, working deliverables + checkpoints

- **`/tmp/ahsan_dub_work/<lang>/`** (ephemeral, rebuilt each session):
  stage run outputs (`runs/<run_id>/stageN`), staged inputs, and all model
  caches (`cache/` — HF, torch, uv, triton, TTS/separator models).
- **`/kaggle/working/ahsan_dub_work/checkpoints/`** (persistent): resume
  checkpoints per run_id. Checkpoint validity still requires the stage
  outputs to exist, so same-session reruns resume fully, while a fresh
  session (temp wiped) safely reruns stages whose outputs are gone.
- **`/kaggle/working/ahsan_dub/<lang>/`** (persistent): final deliverables.
- Overrides: `AHSAN_WORK_ROOT` (scratch root), `AHSAN_CHECKPOINT_ROOT`
  (checkpoint root), `AHSAN_MODEL_CACHE_ROOT`, `AHSAN_OUTPUT_ROOT`.

Note: checkpoints from the previous layout (under the old working-disk
work root) are not migrated; the first run after this change redoes
stages once. Old model caches under the working disk may be deleted
manually to reclaim quota.
