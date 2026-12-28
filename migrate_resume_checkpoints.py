# ============================================================
# MIGRATE RESUME CHECKPOINTS:  /tmp  ->  Kaggle working dir
# Run this SMALL cell BEFORE the main dubbing cell (once),
# in the SAME kernel session where the old run was built.
# Copies /tmp/ahsan_dub_work/** -> /kaggle/working/ahsan_dub_work/**
# (checkpoints + stage outputs; mtimes and symlinks preserved,
# so the run signature / run_id still matches), verifies the
# copy file-by-file, then removes the /tmp tree.
# If the kernel was restarted, /tmp is already gone and there
# is nothing to migrate -- just run the main cell fresh.
# Optional env overrides: AHSAN_MIGRATE_SOURCE, AHSAN_MIGRATE_DEST,
#                         AHSAN_MIGRATE_MOVE=0  (copy only, keep /tmp)
# ============================================================
import json
import os
import shutil
from pathlib import Path

SRC = Path(os.environ.get("AHSAN_MIGRATE_SOURCE", "/tmp/ahsan_dub_work"))
DST = Path(os.environ.get("AHSAN_MIGRATE_DEST", "/kaggle/working/ahsan_dub_work"))
MOVE = os.environ.get("AHSAN_MIGRATE_MOVE", "1").strip().lower() not in {"0", "false", "no", "off"}


def _tree_stats(root):
    files = links = total = 0
    for p in root.rglob("*"):
        try:
            if p.is_symlink():
                links += 1
            elif p.is_file():
                files += 1
                total += p.stat().st_size
        except OSError:
            pass
    return files, links, total


def _done_stages(root):
    """{run_id: [done stage, ...]} from any <lang>/checkpoints/<run_id>/*.json."""
    out = {}
    if not root.is_dir():
        return out
    bases = [root] + [
        p for p in sorted(root.iterdir())
        if p.is_dir() and not p.is_symlink() and p.name != "checkpoints"
    ]
    for base in bases:
        ck = base / "checkpoints"
        if not ck.is_dir():
            continue
        for run_dir in sorted(p for p in ck.iterdir() if p.is_dir()):
            done = []
            for jf in sorted(run_dir.glob("*.json")):
                try:
                    state = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(state, dict) and state.get("status") == "done":
                    done.append(jf.stem)
            out.setdefault(run_dir.name, []).extend(done)
    return out


def _verify(src, dst):
    bad = []
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        q = dst / rel
        if p.is_symlink():
            if not q.is_symlink() or os.readlink(q) != os.readlink(p):
                bad.append(str(rel))
        elif p.is_file():
            if not q.is_file() or q.stat().st_size != p.stat().st_size:
                bad.append(str(rel))
    return bad


def main():
    candidates = []
    env_root = os.environ.get("AHSAN_WORK_ROOT", "").strip()
    for cand in (SRC, Path(env_root) if env_root else None):
        if cand is not None and cand not in candidates:
            candidates.append(cand)
    try:
        dst_resolved = DST.resolve()
    except Exception:
        dst_resolved = DST
    migrated = False
    for src in candidates:
        if not src.exists():
            continue
        try:
            src_resolved = src.resolve()
        except Exception:
            src_resolved = src
        if (
            src_resolved == dst_resolved
            or dst_resolved in src_resolved.parents
            or src_resolved in dst_resolved.parents
        ):
            print(f"SKIP {src}: source/destination overlap with {DST} (already migrated?).")
            continue
        print(f"Migrating {src}  ->  {DST} ...")
        files, links, total = _tree_stats(src)
        print(
            f"  source: {files} file(s), {links} symlink(s), {total / 1024**3:.2f} GiB; "
            f"checkpoint runs: {_done_stages(src) or 'none'}"
        )
        DST.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, DST, symlinks=True, dirs_exist_ok=True)
        bad = _verify(src, DST)
        if bad:
            print(f"  VERIFY FAILED for {len(bad)} item(s): {bad[:5]}")
            print("  /tmp source kept untouched; destination may be partial. Re-run to retry.")
            continue
        migrated = True
        print(f"  verified OK -> {DST}")
        if MOVE:
            shutil.rmtree(src)
            print(f"  removed source {src} (moved).")
        else:
            print(f"  kept source {src} (AHSAN_MIGRATE_MOVE=0).")
    if migrated:
        print("\nDone. Now run the MAIN cell (RESUME=True). It will find:")
        for run_id, stages in _done_stages(DST).items():
            print(f"  run {run_id}: done stages = {', '.join(stages) or 'none'}")
        print("Expect 'previous checkpoint run(s): <run_id>' + SKIPPED lines at launch.")
    else:
        print("\nNothing to migrate: no previous /tmp work root found.")
        print("If the kernel was restarted, /tmp is gone and old checkpoints are unrecoverable;")
        print("just run the main cell fresh under /kaggle/working (resume works from then on).")


main()
