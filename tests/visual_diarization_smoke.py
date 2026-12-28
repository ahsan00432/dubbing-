#!/usr/bin/env python3
"""Smoke test for visual_diarization.py (visual/face-cluster + active-speaker diarization).

Runs the visual pass deterministically with no vision-model dependencies (cv2 +
numpy only): a synthetic video covers the frame-sampling path, synthetic
embeddings cover the clustering/cue-scoring path, the audio-only fallback path
covers missing/unreadable video, and the roster/voice tests cover the distinct
voice_id and issues_repaired contracts. Exits non-zero on failure.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

# Resolve the pipeline root (tests/ sits next to the modules in the Kaggle
# bundle, or at the repo root with ahsan_pipeline/ below it).
def _find_engine_dir() -> Path:
    for candidate in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent.parent):
        if (candidate / "visual_diarization.py").is_file():
            return candidate
        nested = candidate / "ahsan_pipeline"
        if (nested / "visual_diarization.py").is_file():
            return nested
    raise SystemExit("could not locate visual_diarization.py (looked upward from this test file)")

ENGINE_DIR = Path(os.environ.get("AHSAN_ENGINE_DIR") or _find_engine_dir())
sys.path.insert(0, str(ENGINE_DIR))

import visual_diarization as vd  # noqa: E402

errors: list[str] = []


def check(cond: bool, message: str) -> None:
    if not cond:
        errors.append(message)


print("== 1. Missing video -> audio-only fallback, never raises ==")
r = vd.run("/tmp/nope/does-not-exist.mp4", [
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 2.0},
], profiles={"spk1": {"canonical_name": "Asha", "gender_presentation": "female", "maya2_voice": "Ahana"}},
          output_path=None, target_language="hi")
check(r["schema"] == "visual_diarization_v1", f"schema mismatch: {r.get('schema')}")
check(r["reason"] == "audio_only_fallback", f"reason {r.get('reason')!r}")
check("no_video_file" in (r.get("notes") or []), f"missing no_video_file note: {r.get('notes')}")
check(r["cue_count"] == 1 and len(r["roster"]) == 1, f"cues {r.get('cue_count')}/{len(r['roster'])}")
check(r["cues"][0]["status"] == "audio_only", "cue must stay audio_only (never dropped)")
check(r["cues"][0]["face_active"] is False, "cue must not be face-active without faces")
check(r["roster"][0]["voice_id"] == "Ahana", "profile voice should survive in-pool, un-used")

print("== 2. Synthetic video (cv2 only) -> sampling path ==")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="vd_smoke_"))
video = tmp / "synth.mp4"
writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
for i in range(40):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :, 0] = int(50 + 30 * np.sin(i / 4.0))
    frame[:, :, 1] = int(50 + 30 * np.cos(i / 4.0))
    writer.write(frame)
writer.release()

items = [
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.5},
    {"index": 1, "speaker_id": "spk2", "start": 1.5, "end": 3.0},
    {"index": 2, "speaker_id": "spk1", "start": 3.0, "end": 4.0},
]
profiles = {
    "spk1": {"canonical_name": "Asha", "display_name": "Asha", "gender_presentation": "female", "maya2_voice": "Ahana"},
    "spk2": {"canonical_name": "Suresh", "display_name": "Suresh", "gender_presentation": "male", "maya2_voice": "Anirban"},
}
r2 = vd.run(video, items, profiles=profiles, target_language="hi",
          output_path=tmp / "visual_diarization.json", fps=10.0, frame_limit=25)
check(r2["video_path_exists"] is True, "video must exist")
check(r2["frames_sampled"] > 0, f"frames_sampled {r2.get('frames_sampled')}")
check(r2["video_duration_seconds"] is not None and r2["video_duration_seconds"] > 0, "duration must be known")
check(r2["roster_count"] == 2, f"roster_count {r2.get('roster_count')}")
check(r2["cue_count"] == 3, f"cue_count {r2.get('cue_count')}")
check(r2["face_backend"] == "none", f"no vision libs -> backend none: {r2.get('face_backend')}")
check(r2["available"] is False, "no faces -> not available")
check(r2["roster"][0]["voice_id"] == "Ahana", "spk1 profile voice kept")
check(r2["roster"][1]["voice_id"] == "Anirban", "spk2 profile voice kept")
check(r2["voice_check"]["distinct_voices"] is True, "distinct voices expected")
check(Path(tmp / "visual_diarization.json").is_file(), "artifact not written")
check(len(json.loads((tmp / "visual_diarization.json").read_text())) >= 10, "artifact unreadable")

print("== 3. Face detection + clustering + cue scoring (synthetic embeddings, detection mocked) ==")
import numpy as np  # noqa: E402

original_load = vd._load_face_model
original_detect = vd._detect_faces

FAKE_EMB_A = [1.0, 0.0, 0.0]
FAKE_EMB_B = [0.0, 1.0, 0.0]

def _mock_load(backend, notes):
    return object(), "insightface"

def _mock_detect(frame, model, source):
    return [
        {"embedding": FAKE_EMB_A, "bbox": None, "confidence": 0.9, "source": "insightface", "landmarks": None},
        {"embedding": FAKE_EMB_B, "bbox": None, "confidence": 0.8, "source": "insightface", "landmarks": None},
    ]

try:
    vd._load_face_model = _mock_load
    vd._detect_faces = _mock_detect
    r3 = vd.run(video, [
        {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.0},
        {"index": 1, "speaker_id": "spk2", "start": 1.0, "end": 2.0},
    ], profiles=profiles, target_language="hi",
              output_path=tmp / "visual_mock.json", fps=10.0, frame_limit=20)
finally:
    vd._load_face_model = original_load
    vd._detect_faces = original_detect

check(r3["available"] is True, f"clusters must be available: {r3.get('available')} {r3.get('reason')}")
check(r3["face_backend"] == "insightface", f"backend: {r3.get('face_backend')}")
check(r3["faces_detected"] >= 2, f"faces detected: {r3.get('faces_detected')}")
check(r3["cluster_count"] >= 2, f"cluster_count {r3.get('cluster_count')}")
cluster_ids = [c.get("cluster_id") for c in r3["clusters"]]
check(cluster_ids == ["FACE_01", "FACE_02"], f"stable labels: {cluster_ids}")
check(all(c.get("frames", 0) >= 2 for c in r3["clusters"]), f"clusters must have >= 2 frames: {r3['clusters']}")
check(r3["active_cue_count"] == 2, f"active cues: {r3['active_cue_count']}")
check(all(c["status"] == "visual+audio" for c in r3["cues"]), f"cues must be visual+audio: {r3['cues']}")
check(all(c["face_active"] is True for c in r3["cues"]), "cues must be face_active")
check(r3["roster"][0]["visual_status"] == "visual+audio", "roster spk1 must be visual+audio")
check(len(r3["roster"][0]["face_clusters"]) >= 1, "spk1 must carry visual clusters")
check(Path(tmp / "visual_mock.json").is_file(), "artifact must be written")
written = json.loads((tmp / "visual_mock.json").read_text())
check(written["schema"] == "visual_diarization_v1", "artifact schema")
check(written["cluster_count"] >= 2, "artifact clusters")
check(written["cue_count"] == 2, "artifact cue_count")
check(written["roster_count"] == 2, "artifact roster_count")

print("== 3b. Clustering invariants (synthetic embeddings) ==")
records = [
    {"time": 0.10, "embedding": [1.0, 0.0, 0.0], "confidence": 0.90, "source": "itf", "landmarks": None, "cluster_id": ""},
    {"time": 0.20, "embedding": [0.95, 0.10, 0.0], "confidence": 0.80, "source": "itf", "landmarks": None, "cluster_id": ""},
    {"time": 0.30, "embedding": [0.0, 1.0, 0.0], "confidence": 0.85, "source": "itf", "landmarks": None, "cluster_id": ""},
    {"time": 0.40, "embedding": [0.10, 0.95, 0.0], "confidence": 0.70, "source": "itf", "landmarks": None, "cluster_id": ""},
    {"time": 0.50, "embedding": [0.0, 0.0, 1.0], "confidence": 0.95, "source": "itf", "landmarks": None, "cluster_id": ""},  # singleton
]
ids, summaries, cluster_notes = vd._cluster_faces(records, 0.55, 2)
check(ids[0] == ids[1] and ids[0] == "FACE_01", f"first cluster: {ids[0]!r} {ids[1]!r}")
check(ids[2] == ids[3] and ids[2] == "FACE_02", f"second cluster: {ids[2]!r} {ids[3]!r}")
check(ids[0] != ids[2], "clusters must be distinct")
check(ids[4] == "", f"singleton must be dropped: {ids[4]!r}")
check([s["cluster_id"] for s in summaries] == ["FACE_01", "FACE_02"], f"stable cluster labels: {[s['cluster_id'] for s in summaries]}")

for _rec, _cid in zip(records, ids):
    _rec["cluster_id"] = _cid

cues = vd._scored_cues([
    {"index": 0, "speaker_id": "spk1", "start": 0.05, "end": 0.35},
    {"index": 1, "speaker_id": "spk2", "start": 0.05, "end": 0.25},
], records)
check(cues[0]["face_cluster"] in {"FACE_01", "FACE_02"}, "dominant cluster must be assigned")
check(cues[0]["status"] == "visual+audio", "cue with clustered face must be visual+audio")
check(cues[0]["face_active"] is True, "cue must be face_active")
check(cues[1]["face_active"] is True, "second cue face_active")
check(cues[0]["window"] == 0.3, f"window {cues[0]['window']}")
check(cues[0]["confidence"] > 0, "confidence must be positive")
check(cues[0]["index"] == 0 and cues[0]["cue"] == 1, "index/cue preserved")

print("== 4. Distinct voices never silently collapsed ==")
r4 = vd.run("/tmp/nope/x.mp4", [
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.5},
    {"index": 1, "speaker_id": "spk2", "start": 1.5, "end": 3.0},
], profiles={
    "spk1": {"canonical_name": "Asha", "gender_presentation": "female", "maya2_voice": "Ahana"},
    "spk2": {"canonical_name": "Priya", "gender_presentation": "female", "maya2_voice": "Ahana"},
}, output_path=None, target_language="hi")
voice_a = r4["roster"][0]["voice_id"]
voice_b = r4["roster"][1]["voice_id"]
check(voice_a != voice_b, f"distinct characters collapsed onto {voice_a!r}")
check("profile_voice_shared" in r4["issues_repaired"], f"shared voice must be recorded: {r4['issues_repaired']}")
check(r4["voice_check"]["distinct_voices"] is True, "distinct_voices must be True")

print("== 5. Pool exhaustion records issues_repaired (never silent) ==")
roster10 = [f"spk{i}" for i in range(10)]
r5 = vd.run("/tmp/nope/x.mp4",
            [{"index": i, "speaker_id": s, "start": 0.0, "end": 1.0} for i, s in enumerate(roster10)],
            profiles={s: {"canonical_name": s, "gender_presentation": "female"} for s in roster10},
            output_path=None, target_language="hi")
check(r5["voice_check"]["distinct_voices"] is False, f"pool exhaustion must be visible: {r5['voice_check']}")
check(any("pool_exhausted" in x for x in r5["issues_repaired"]), f"pool exhaustion must be recorded: {r5['issues_repaired']}")
check(len({e["voice_id"] for e in r5["roster"] if e["voice_id"]}) == 9, "9 distinct female voices expected, got %s" % r5["roster"])

print("== 6. Voice pool safety: unavailable gender/voice ==")
r6 = vd.run("/tmp/nope/x.mp4", [
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.0},
], profiles={"spk1": {"canonical_name": "Aurora", "gender_presentation": "nonbinary"}},
          output_path=None, target_language="hi")
voice = r6["roster"][0]["voice_id"]
check(voice == "", f"unknown gender must not invent a voice: {voice!r}")
check(r6["roster"][0]["voice_assignment_notes"], "unknown gender must record a note")
check(any("voice_pool_unavailable" in x for x in r6["issues_repaired"]), "unknown gender must be in issues_repaired")

print("== 7. Urdu language: no named voice pool (style-prompt provider) ==")
r7 = vd.run("/tmp/nope/x.mp4", [
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.0},
    {"index": 1, "speaker_id": "spk2", "start": 1.0, "end": 2.0},
], profiles={
    "spk1": {"canonical_name": "Asha", "gender_presentation": "female"},
    "spk2": {"canonical_name": "Suresh", "gender_presentation": "male"},
}, output_path=None, target_language="ur")
check(all(e["voice_id"] == "" for e in r7["roster"]), f"ur must not invent voices: {r7['roster']}")
check(any("voice_pool_unavailable" in x for x in r7["issues_repaired"]), f"ur must record unavailable pool: {r7['issues_repaired']}")
check(r7["roster"][0]["voice_assignment_notes"], "ur roster must record a note")

print()
if errors:
    print("ERRORS:")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("VISUAL DIARIZATION SMOKE TEST PASSED")
