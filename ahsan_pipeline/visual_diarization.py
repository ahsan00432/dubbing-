# VISUAL / FACE-CLUSTER & ACTIVE-SPEAKER DIARIZATION (2026-12-12)
# ---------------------------------------------------------------------------
# Fault-tolerant pre-mapping visual pass run before the final speaker/voice
# mapping. It never raises an unhandled exception: every stage degrades to an
# honest audio-only interpretation.
#
#   1. Sample video frames at a bounded rate (configurable FPS, default 8.0,
#      soft-capped). cv2 / ffprobe / frame-read failures all degrade gracefully
#      with an explicit note. No video file, unreadable video, or missing cv2
#      → frames = [] and the pass becomes audio-only.
#   2. Detect & embed faces via insightface / FaceAnalysis (with a mediapipe
#      FaceMesh fallback path). Missing deps/weights → audio-only notes, never
#      a crash.
#   3. Cluster recurring faces into stable visual track ids (FACE_01, FACE_02, ...)
#      via cosine similarity over embeddings (greedy nearest-centroid,
#      deterministic). A cluster needs >= _MIN_CLUSTER_FRAMES detections to
#      count as tracked; singleton faces are kept but labelled unclustered.
#   4. Score active-speaker / lip-activity / window coverage per cue [start, end].
#      Cue windows are never dropped nor mislabeled: off-screen / reaction /
#      unseen cues stay with status audio_only and an honest note.
#   5. Build a per-speaker roster (character identity, gender, role, visual
#      evidence, active-speaker confidence, notes) and assign distinct
#      gender-matched voice_ids. Distinct characters are never silently
#      collapsed onto the same voice: pool exhaustion / gender mismatch is
#      flagged explicitly and recorded in issues_repaired.
#
# The artifact (visual_diarization.json) is written alongside
# logic_engine_output.json and speaker_mapping.json. Frames and embeddings are
# never serialized — only metadata, cluster summaries, roster and per-cue
# scores.
from __future__ import annotations

import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from config import (
    TARGET_LANGUAGE,
    ENABLE_SPATIAL_STEREO_PANNING,
    STAGE_DIRS,
)
except Exception:  # pragma: no cover
    TARGET_LANGUAGE = "ur"

_DEFAULT_FPS = 8.0
_MIN_FPS = 0.5
_MAX_FPS = 15.0
_MAX_FRAMES = 500
_MAX_FACE_DETECTIONS_PER_FRAME = 6
_COSINE_THRESHOLD = 0.55
_MIN_CLUSTER_FRAMES = 2
_WINDOW_PAD_SEC = 0.25
_CONFIDENCE_FLOOR = 0.0            # kept 0 so presence, not a fake threshold, drives status
_DOWNSCALE_MAX_WIDTH = 640
_FACE_LABEL_FORMAT = "FACE_{:02d}"

_VALID_STATUSES = {"visual+audio", "audio_only", "undetermined", "no_faces", "off_screen"}
_VALID_ROSTER_STATUSES = {"visual+audio", "audio_only"}
_ALLOWED_BACKENDS = ("insightface", "mediapipe")


def _safe_str(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def _norm_gender(value: Any) -> str:
    text = _safe_str(value).strip().casefold()
    if text in {"female", "woman", "girl", "feminine"}:
        return "female"
    if text in {"male", "man", "boy", "masculine"}:
        return "male"
    return "unknown"


def _norm_index(value: Any, fallback: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return fallback


def _clamp_fps(fps: Any) -> float:
    try:
        return min(max(_MIN_FPS, float(fps)), _MAX_FPS)
    except Exception:
        return _DEFAULT_FPS


def _now_iso() -> str:
    try:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Duration probing (best-effort; never raises)
# ---------------------------------------------------------------------------


def _probe_duration(video_path: Path) -> float | None:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=20,
        )
        if result.returncode == 0 and result.stdout.strip():
            value = float(result.stdout.strip())
            if value > 0:
                return value
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Face detection backends (lazy, guarded; never imported at module load)
# ---------------------------------------------------------------------------


def _load_face_model(backend: str, notes: list[str]) -> tuple[Any, str]:
    """Load a face backend. Returns (model, source) where source is one of
    'insightface' / 'mediapipe' / 'none'. Never raises."""
    backend = backend if backend in _ALLOWED_BACKENDS else "insightface"
    # insightface first
    try:
        from insightface.app import FaceAnalysis  # type: ignore

        model = FaceAnalysis(name="buffalo_l")
        try:
            model.prepare(ctx_id=0, det_size=(640, 640))
        except Exception:
            model.prepare(ctx_id=-1, det_size=(640, 640))
        return model, "insightface"
    except Exception as exc:
        notes.append(f"insightface_unavailable:{type(exc).__name__}")
    # mediapipe fallback
    try:
        import mediapipe as mp  # type: ignore

        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=_MAX_FACE_DETECTIONS_PER_FRAME,
            refine_landmarks=False,
        )
        return mesh, "mediapipe"
    except Exception as exc:
        notes.append(f"mediapipe_unavailable:{type(exc).__name__}")
    return None, "none"


def _detect_faces(frame_bgr: Any, model: Any, source: str) -> list[dict]:
    """Best-effort face detection on one BGR frame. Returns [] on any failure."""
    try:
        if source == "insightface":
            try:
                import numpy as np  # noqa: F401

                faces = model.get(frame_bgr) if hasattr(model, "get") else None
            except TypeError:
                faces = model.detect(frame_bgr)  # alternate API
            faces = faces or []
            out = []
            for face in faces[:_MAX_FACE_DETECTIONS_PER_FRAME]:
                embedding = getattr(face, "normed_embedding", None) or getattr(face, "embedding", None)
                bbox = getattr(face, "bbox", None)
                try:
                    conf = float(getattr(face, "det_score", 1.0) or 1.0)
                except Exception:
                    conf = 1.0
                try:
                    emb = None
                    if embedding is not None:
                        emb = [float(x) for x in embedding]
                except Exception:
                    emb = None
                out.append({
                    "embedding": emb,
                    "bbox": [float(x) for x in bbox] if bbox is not None and len(bbox) == 4 else None,
                    "confidence": conf,
                    "source": "insightface",
                    "landmarks": None,
                })
            return out
        if source == "mediapipe":
            import cv2  # type: ignore

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = model.process(rgb)
            out = []
            for landmarks in (result.multi_face_landmarks or [])[:_MAX_FACE_DETECTIONS_PER_FRAME]:
                pts = [(float(p.x), float(p.y)) for p in landmarks.landmark] if landmarks.landmark else []
                out.append({
                    "embedding": None,
                    "bbox": None,
                    "confidence": 1.0,
                    "source": "mediapipe_landmarks",
                    "landmarks": pts,
                })
            return out
    except Exception:
        return []
    return []


def _mouth_aspect(landmarks: list[tuple[float, float]] | None) -> float | None:
    """Mouth aspect ratio from normalized landmarks (indices 13 upper, 14 lower)."""
    try:
        if not landmarks or len(landmarks) < 15:
            return None
        upper = landmarks[13]
        lower = landmarks[14]
        return float(abs(upper[1] - lower[1]))
    except Exception:
        return None


def _probe_duration_cv2(video_path: Path) -> float | None:
    """cv2-based duration fallback; never raises."""
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return None
        try:
            total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if total > 0 and src_fps > 0:
                return total / src_fps
        finally:
            cap.release()
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Frame sampling (cv2 lazy; bounded; never raises)
# ---------------------------------------------------------------------------


def _iter_frame_timestamps(duration: float | None, fps: float, limit: int) -> list[float]:
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return []
    count = int(max(1, min(limit, math.ceil(duration * fps))))
    return [i / fps for i in range(count)]


def _sample_frames(
    video_path: Path,
    fps: float,
    frame_limit: int,
    duration_override: float | None,
    notes: list[str],
):
    """Yield (time, bgr_frame) pairs. Never raises."""
    try:
        import cv2  # type: ignore
    except Exception:
        notes.append("cv2_unavailable")
        return
    try:
        duration = duration_override or _probe_duration(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            notes.append("video_unreadable")
            cap.release()
            return
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if duration is None and src_fps > 0 and total_frames > 0:
                duration = total_frames / src_fps
            if duration is None and src_fps > 0 and total_frames > 0:
                duration = total_frames / src_fps
            if duration is None or duration <= 0:
                # unknown duration — sample a bounded set of frames instead
                duration = None
            else:
                duration = float(duration)
                timestamps = _iter_frame_timestamps(duration, fps, frame_limit)
                for timestamp in timestamps:
                    frame_index = int(round(timestamp * src_fps)) if src_fps > 0 else int(round(timestamp))
                    frame_index = max(0, min(frame_index, total_frames - 1)) if total_frames > 0 else max(0, frame_index)
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    except Exception:
                        pass
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        notes.append(f"frame_read_failed_at~{timestamp:.2f}s")
                        continue
                    try:
                        height, width = frame.shape[:2]
                        if width > _DOWNSCALE_MAX_WIDTH:
                            scale = _DOWNSCALE_MAX_WIDTH / float(width)
                            frame = cv2.resize(frame, (_DOWNSCALE_MAX_WIDTH, int(round(height * scale))), interpolation=cv2.INTER_AREA)
                    except Exception:
                        pass
                    yield timestamp, frame
            if duration is None:
                # bounded fallback: walk to frame_limit frames
                for _i in range(min(frame_limit, max(1, total_frames or 0))):
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    yield float(_i) / max(1.0, src_fps), frame
        finally:
            cap.release()
    except Exception as exc:
        notes.append(f"frame_sampling_failed:{type(exc).__name__}")
        return


# ---------------------------------------------------------------------------
# Clustering (numpy lazy; deterministic greedy nearest-centroid)
# ---------------------------------------------------------------------------


def _cluster_faces(records: list[dict], threshold: float, min_frames: int = _MIN_CLUSTER_FRAMES) -> tuple[list[str], list[dict], list[str]]:
    """Cluster face records with embeddings. Returns (cluster_ids, clusters, notes).

    cluster_ids[i] is the FACE_NN label for records[i], or '' when unclustered.
    clusters is the per-FACE summary list (stable order by first appearance).
    """
    notes: list[str] = []
    try:
        import numpy as np  # type: ignore
    except Exception:
        notes.append("numpy_unavailable_no_clustering")
        return [""] * len(records), [], notes
    embeddings = []
    valid_indices = []
    for idx, rec in enumerate(records):
        emb = rec.get("embedding")
        if isinstance(emb, list) and len(emb) > 0:
            try:
                vec = np.asarray(emb, dtype=np.float64).ravel()
                if vec.size > 0 and float(np.linalg.norm(vec)) > 1e-9:
                    embeddings.append(vec)
                    valid_indices.append(idx)
            except Exception:
                continue
    if not embeddings:
        notes.append("no_valid_embeddings")
        return [""] * len(records), [], notes
    try:
        centroids: list[Any] = []
        members: list[list[int]] = []
        self_cluster: list[int] = [-1] * len(embeddings)
        for j, vec in enumerate(embeddings):
            best_idx = -1
            best_sim = -1.0
            for c, centroid in enumerate(centroids):
                sim = float(np.dot(vec, centroid) / (np.linalg.norm(vec) * np.linalg.norm(centroid) + 1e-12))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = c
            if best_idx >= 0 and best_sim >= threshold:
                self_cluster[j] = best_idx
                members[best_idx].append(j)
                centroids[best_idx] = np.mean(np.asarray([embeddings[m] for m in members[best_idx]]), axis=0)
            else:
                self_cluster[j] = len(centroids)
                centroids.append(vec.copy())
                members.append([j])
        # keep clusters with >= min_frames members; drop singleton clusters
        kept, kept_label = [], {}
        label_counter = 1
        for c in range(len(centroids)):
            if len(members[c]) >= min_frames:
                kept.append(c)
                kept_label[c] = label_counter
                label_counter += 1
        # re-order surviving clusters by their earliest member time
        kept.sort(key=lambda c: records[valid_indices[members[c][0]]]["time"])
        order_to_label = {c: i + 1 for i, c in enumerate(kept)}
        # stable mapping: final label per record
        final_labels = [""] * len(records)
        for j, original_idx in enumerate(valid_indices):
            c = self_cluster[j]
            if c in order_to_label:
                final_labels[original_idx] = _FACE_LABEL_FORMAT.format(order_to_label[c])
        cluster_summaries = []
        for c in kept:
            member_records = [records[valid_indices[m]] for m in members[c]]
            cluster_summaries.append({
                "cluster_id": _FACE_LABEL_FORMAT.format(order_to_label[c]),
                "frames": len(member_records),
                "mean_confidence": round(float(np.mean([r.get("confidence", 0.0) or 0.0 for r in member_records])), 3),
                "sources": sorted({str(r.get("source") or "unknown") for r in member_records}),
            })
        dropped = sum(1 for j in self_cluster if j < 0 or j not in order_to_label)
        if dropped:
            notes.append(f"{dropped} singleton face(s) kept unclustered")
        return final_labels, cluster_summaries, notes
    except Exception as exc:
        notes.append(f"clustering_failed:{type(exc).__name__}")
        return [""] * len(records), [], notes


# ---------------------------------------------------------------------------
# Roster / voice assignment (audio_realism pools, guarded)
# ---------------------------------------------------------------------------


def _available_voice_pool(gender: str, language: str) -> list[str]:
    try:
        import audio_realism  # type: ignore

        lang = (_safe_str(language) or _safe_str(TARGET_LANGUAGE) or "ur").casefold()
        # urdu has no named pool of its own (indic-parler is style-prompt based).
        voices = [
            name
            for name, voice_gender, langs in getattr(audio_realism, "_VOICES", ())
            if voice_gender == gender and lang in langs
        ]
        return voices
    except Exception:
        return []


def _build_roster(items: list[dict], profiles: dict) -> list[dict]:
    """One roster entry per unique speaker_id (first appearance order)."""
    roster: list[dict] = []
    by_speaker: dict[str, dict] = {}
    for item in items:
        speaker = _safe_str(item.get("speaker_id")) or "spk1"
        if speaker in by_speaker:
            by_speaker[speaker]["cue_indices"].append(_norm_index(item.get("index"), len(by_speaker[speaker]["cue_indices"])))
            continue
        profile = profiles.get(speaker, {}) if isinstance(profiles, dict) else {}
        profile = profile if isinstance(profile, dict) else {}
        entry = {
            "speaker_id": speaker,
            "character": _safe_str(profile.get("canonical_name")) or _safe_str(profile.get("display_name")) or "unknown",
            "display_name": _safe_str(profile.get("display_name")) or _safe_str(profile.get("canonical_name")) or "unknown",
            "gender": _norm_gender(profile.get("gender_presentation") or profile.get("detected_gender") or profile.get("gender")),
            "role": _safe_str(profile.get("role")) or "everyday",
            "profile_voice": _safe_str(profile.get("maya2_voice") or profile.get("voice_name")),
            "cue_indices": [_norm_index(item.get("index"), 0)],
        }
        by_speaker[speaker] = entry
        roster.append(entry)
    return roster


def _assign_voices(roster: list[dict], language: str) -> tuple[list[dict], list[str], list[dict]]:
    """Distinct, gender-matched voice assignment. Never raises.

    Returns (roster, issues_repaired, flags). Distinct characters never share a
    voice silently: pool exhaustion is recorded explicitly.
    """
    issues: list[str] = []
    flags: list[dict] = []
    used: set[str] = set()
    for entry in roster:
        gender = entry.get("gender") if entry.get("gender") in {"male", "female"} else "unknown"
        profile_voice = _safe_str(entry.get("profile_voice"))
        notes: list[str] = []
        if gender in {"male", "female"}:
            pool = _available_voice_pool(gender, language)
            candidate = ""
            if profile_voice and profile_voice in pool and profile_voice not in used:
                # in-pool and unused (or roster-local) — keep the profile voice
                candidate = profile_voice
            elif profile_voice and profile_voice in pool:
                # shared profile voice: distinct voices exist -> repair to a distinct one
                flags.append({
                    "speaker_id": entry.get("speaker_id"),
                    "reason": "profile_voice_shared",
                })
                issues.append("profile_voice_shared")
            elif profile_voice:
                # profile voice is off the gender pool — never silently keep it
                flags.append({
                    "speaker_id": entry.get("speaker_id"),
                    "reason": f"profile_voice_off_pool:{profile_voice}",
                })
                issues.append(f"voice_id_off_pool:{profile_voice}")
            if not candidate:
                unused = [v for v in pool if v not in used]
                if unused:
                    candidate = unused[0]
                elif pool:
                    candidate = pool[0]
                    flags.append({
                        "speaker_id": entry.get("speaker_id"),
                        "reason": "voice_pool_exhausted",
                    })
                    issues.append("voice_pool_exhausted")
                    notes.append(f"voice_pool_exhausted: reused {candidate} (deterministic)")
                else:
                    candidate = ""
                    flags.append({
                        "speaker_id": entry.get("speaker_id"),
                        "reason": f"voice_pool_unavailable_gender_{gender}",
                    })
                    issues.append(f"voice_pool_unavailable:{gender}")
                    notes.append(f"no {gender} voice available for {language!r}")
        else:
            if profile_voice:
                candidate = profile_voice
                notes.append("profile_voice_unvalidated_gender_unknown")
            else:
                candidate = ""
                flags.append({
                    "speaker_id": entry.get("speaker_id"),
                    "reason": "voice_pool_unavailable_gender_unknown",
                })
                issues.append("voice_pool_unavailable:unknown")
                notes.append("gender unknown — no voice pool; kept profile voice only if set")
        entry["voice_id"] = candidate
        entry["voice_assignment_notes"] = notes
        entry["voice_issue_count"] = len([n for n in notes])
        if candidate and candidate not in used:
            used.add(candidate)
        elif candidate:
            # another roster entry already took this voice — record it honestly
            flags.append({
                "speaker_id": entry.get("speaker_id"),
                "reason": "shared_voice_pool_exhausted",
            })
            issues.append("shared_voice_pool_exhausted")
    return roster, issues, flags


def _voice_check(roster: list[dict]) -> dict:
    owners: dict[str, list[str]] = {}
    for entry in roster:
        vid = entry.get("voice_id")
        if vid:
            owners.setdefault(vid, []).append(entry.get("speaker_id"))
    collisions = []
    for vid, speakers in sorted(owners.items()):
        if len(speakers) > 1:
            collisions.append({
                "voice_id": vid,
                "speakers": speakers,
                "reason": "voice_pool_exhausted_shared_voice",
            })
    return {
        "distinct_voices": not collisions,
        "collisions": collisions,
        "voice_count": len(owners),
        "characters": len(roster),
    }


# ---------------------------------------------------------------------------
# Cue scoring
# ---------------------------------------------------------------------------


def _scored_cues(items: list[dict], face_records: list[dict]) -> list[dict]:
    cues: list[dict] = []
    for position, item in enumerate(items):
        try:
            index = _norm_index(item.get("index"), position)
            start = _safe_float(item.get("start", item.get("slot_start", 0.0)), 0.0)
            end = _safe_float(item.get("end", item.get("slot_end", 0.0)), 0.0)
        except Exception:
            continue
        window = max(0.0, end - start)
        start_pad = start - _WINDOW_PAD_SEC
        end_pad = end + _WINDOW_PAD_SEC
        window_records = [r for r in face_records if start_pad <= float(r.get("time", -1.0)) <= end_pad]
        clustered = [r for r in window_records if r.get("cluster_id")]
        unclustered = [r for r in window_records if not r.get("cluster_id")]
        cluster_counts: dict[str, int] = {}
        cluster_first_time: dict[str, float] = {}
        for r in clustered:
            cid = r.get("cluster_id") or ""
            cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
            t = float(r.get("time", 0.0) or 0.0)
            if cid not in cluster_first_time or t < cluster_first_time[cid]:
                cluster_first_time[cid] = t
        dominant = ""
        if cluster_counts:
            best_key = None
            for cid, count in cluster_counts.items():
                # prefer the most frames; break ties toward the cluster that appeared earliest
                key = (count, -cluster_first_time[cid])
                if best_key is None or key > best_key:
                    best_key = key
                    dominant = cid
        confidence = (
            float(sum(float(r.get("confidence", 0.0) or 0.0) for r in window_records) / len(window_records))
            if window_records else 0.0
        )
        status = "visual+audio" if dominant else "audio_only"
        notes: list[str] = []
        if not window_records:
            notes.append("no_faces_in_window")
        elif not clustered:
            notes.append("faces_seen_but_unclustered")
        lip_aspects = [a for a in (_mouth_aspect(r.get("landmarks")) for r in window_records) if a is not None]
        # Round-12 spatial hook: smoothed horizontal face centroid for the
        # dominant cluster in this cue window (0.5 center when off-screen).
        _tr12_x = 0.5
        try:
            _tr12_centers = []
            for _r in clustered:
                _bb = _r.get("bbox")
                _fw = _r.get("frame_width")
                if not _bb or not _fw or float(_fw) <= 0:
                    continue
                _bb = [float(_v) for _v in _bb]
                if len(_bb) != 4:
                    continue
                _cx = (_bb[0] + _bb[2]) / 2.0 / float(_fw)
                if 0.0 <= _cx <= 1.0:
                    _tr12_centers.append(_cx)
            if _tr12_centers:
                _tr12_centers.sort()
                _tr12_x = round(_tr12_centers[len(_tr12_centers) // 2], 4)
        except Exception:
            _tr12_x = 0.5
        # Round-15 engine 2 (additive, gated): when multiple faces share the
        # cue window, re-choose the dominant cluster by mouth-aperture motion
        # energy so active lip motion (correlated with speaking) wins over a
        # static listener face; stores lip_motion_energy on every cue.
        _tr15_lip_energy = 0.0
        try:
            from config import ENABLE_LIP_MOTION_DIARIZATION as _tr15_lip_on
            if _tr15_lip_on:
                from stage2_9_theatrical_plus import (
                    lip_motion_dominant as _tr15_lip_pick,
                    lip_motion_energy as _tr15_lip_e,
                )
                dominant, _tr15_lip_energy, _tr15_lip_changed = _tr15_lip_pick(
                    window_records, dominant
                )
                if _tr15_lip_changed:
                    status = "visual+audio"
                    notes = [n for n in notes if n != "no_faces_in_window"]
                    notes.append("lip_motion_reassigned")
            else:
                _tr15_lip_energy = 0.0
        except Exception:
            _tr15_lip_energy = 0.0
        _tr21_gaze = "unknown"
        _tr21_yaw = 0.0
        try:
            from config import ENABLE_ADDRESSEE_GAZE_TRACKING as _tr21_gaze_on

            if _tr21_gaze_on:
                from deep_research_realism import (
                    orientation_from_face_records as _tr21_orient,
                )

                _tr21_pool = [
                    r for r in clustered if r.get("cluster_id") == dominant
                ] or window_records
                _tr21_gaze, _tr21_yaw = _tr21_orient(_tr21_pool)
        except Exception:
            _tr21_gaze, _tr21_yaw = "unknown", 0.0
        cues.append({
            "index": index,
            "x_center": _tr12_x,
            "lip_motion_energy": round(float(_tr15_lip_energy), 4),
            "gaze_orientation": _tr21_gaze,
            "head_yaw_ratio": _tr21_yaw,
            "cue": index + 1,
            "speaker_id": _safe_str(item.get("speaker_id")) or "spk1",
            "slot_start": round(start, 3),
            "slot_end": round(end, 3),
            "window": round(window, 3),
            "face_cluster": dominant or None,
            "face_frames_in_window": len(window_records),
            "clustered_frames_in_window": len(clustered),
            "lip_aspect_mean": round(float(sum(lip_aspects) / len(lip_aspects)), 4) if lip_aspects else None,
            "face_active": bool(window_records),
            "status": status,
            "confidence": round(confidence, 3),
            "notes": notes,
        })
    return cues


# ---------------------------------------------------------------------------
# Roster assembly (after scoring, so visual evidence joins the roster)
# ---------------------------------------------------------------------------


def _attach_visual_evidence(roster: list[dict], cues: list[dict]) -> None:
    by_speaker: dict[str, list[dict]] = {}
    for cue in cues:
        by_speaker.setdefault(cue.get("speaker_id") or "spk1", []).append(cue)
    for entry in roster:
        speaker = entry.get("speaker_id")
        speaker_cues = by_speaker.get(speaker, [])
        clusters = sorted({c["face_cluster"] for c in speaker_cues if c.get("face_cluster")})
        any_face = any(c.get("face_active") for c in speaker_cues)
        entry["cue_indices"] = [c.get("index") for c in speaker_cues] or entry.get("cue_indices", [])
        entry["cue_window_count"] = len(speaker_cues)
        entry["face_clusters"] = clusters
        entry["visual_status"] = "visual+audio" if any_face else "audio_only"
        entry["confidence"] = round(
            sum(c.get("confidence", 0.0) for c in speaker_cues) / len(speaker_cues), 3
        ) if speaker_cues else 0.0
        entry["active_cue_count"] = sum(1 for c in speaker_cues if c.get("face_active"))
        entry["visual_notes"] = []
        if clustered_count := sum(1 for c in speaker_cues if c.get("clustered_frames_in_window", 0) > 0):
            entry["visual_notes"].append(f"{clustered_count} cue(s) with tracked clusters")
        if not any_face:
            entry["visual_notes"].append("audio_only_no_visual_tracks")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


def run(
    video_path: Any,
    items: list[dict] | None,
    *,
    profiles: dict | None = None,
    target_language: str | None = None,
    fps: float = _DEFAULT_FPS,
    frame_limit: int = _MAX_FRAMES,
    cosine_threshold: float = _COSINE_THRESHOLD,
    output_path: Any = None,
    backend: str = "insightface",
    duration_override: float | None = None,
) -> dict:
    """Run the visual/face-cluster + active-speaker diarization pass. Never raises."""
    started = time.time()
    notes: list[str] = []
    flags: list[dict] = []
    issues_repaired: list[str] = []
    try:
        language = (_safe_str(target_language) or _safe_str(TARGET_LANGUAGE)).casefold() or "ur"
        source_items = [item for item in (items or []) if isinstance(item, dict)]
        profiles = profiles if isinstance(profiles, dict) else {}
        fps = _clamp_fps(fps)
        frame_limit = int(max(0, min(_MAX_FRAMES, _norm_index(frame_limit, _MAX_FRAMES))))
        video = Path(video_path) if video_path else None
        video_path_exists = bool(video and Path(video).is_file())
        duration = duration_override
        frames_sampled = 0
        face_backend = "none"
        faces_detected = 0

        # --- A. roster ---
        roster = _build_roster(source_items, profiles)

        # --- B. sample + detect ---
        face_records: list[dict] = []
        if not video_path_exists:
            notes.append("no_video_file")
        elif frame_limit <= 0:
            notes.append("frame_limit_zero")
        else:
            duration = duration_override or _probe_duration(Path(video)) or _probe_duration_cv2(Path(video))
            model, detected_source = _load_face_model(backend, notes) if isinstance(video, Path) else (None, "none")
            face_backend = detected_source
            for timestamp, frame in _sample_frames(Path(video), fps, frame_limit, duration, notes):
                frames_sampled += 1
                if model is not None and detected_source in {"insightface", "mediapipe"}:
                    try:
                        faces = _detect_faces(frame, model, detected_source)
                    except Exception:
                        faces = []
                    for face in faces:
                        faces_detected += 1
                        face_records.append({
                            "time": float(timestamp),
                            "embedding": face.get("embedding"),
                            "confidence": float(face.get("confidence", 0.0) or 0.0),
                            "source": face.get("source", "unknown"),
                            "landmarks": face.get("landmarks"),
                            "cluster_id": "",
                            # Round-12 additive keys (spatial panning): pixel
                            # bbox + frame width so cues can carry x_center.
                            "bbox": face.get("bbox"),
                            "frame_width": float(frame.shape[1])
                            if hasattr(frame, "shape") and len(frame.shape) >= 2
                            else None,
                        })
            if face_backend == "none":
                notes.append("face_detection_unavailable_audio_only_fallback")
            elif frames_sampled == 0:
                notes.append("zero_frames_sampled")

        # --- C. cluster ---
        clusters_used: list[str] = []
        if face_records:
            cluster_ids, cluster_summaries, cluster_notes = _cluster_faces(face_records, cosine_threshold)
            notes.extend(cluster_notes)
            for rec, cid in zip(face_records, cluster_ids):
                rec["cluster_id"] = cid
            clusters_used = [c.get("cluster_id") for c in cluster_summaries]
        else:
            cluster_summaries = []

        # --- D. cue scoring + roster attachment ---
        cues = _scored_cues(source_items, face_records)
        _attach_visual_evidence(roster, cues)

        # --- E. voice assignment (distinct, gender-matched) ---
        roster, voice_issues, voice_flags = _assign_voices(roster, language)
        issues_repaired.extend(voice_issues)
        flags.extend(voice_flags)
        voice_check = _voice_check(roster)
        for collision in voice_check["collisions"]:
            issues_repaired.append(f"voice_pool_exhausted:shared:{collision['voice_id']}:{'|'.join(str(s) for s in collision['speakers'])}")

        # --- F. reason ---
        if face_records and clusters_used:
            reason = "ok_clustered"
        elif face_records:
            reason = "ok_unclustered"
        elif frames_sampled:
            reason = "no_faces_detected"
        elif video_path_exists:
            reason = "audio_only_no_frames"
        else:
            reason = "audio_only_fallback"

        result = {
            "schema": "visual_diarization_v1",
            "available": bool(cluster_summaries),
            "reason": reason,
            "generated_at": _now_iso(),
            "video": str(video) if video else None,
            "video_path_exists": video_path_exists,
            "video_duration_seconds": round(float(duration), 3) if duration else None,
            "frame_fps": fps,
            "frame_limit": frame_limit,
            "frames_sampled": frames_sampled,
            "face_backend": face_backend,
            "faces_detected": faces_detected,
            "clusters": cluster_summaries,
            "cluster_count": len(cluster_summaries),
            "roster": roster,
            "roster_count": len(roster),
            "roster_voice_count": voice_check["voice_count"],
            "voice_check": voice_check,
            "cues": cues,
            "cue_count": len(cues),
            "active_cue_count": sum(1 for c in cues if c.get("face_active")),
            "audio_only_cue_count": sum(1 for c in cues if c.get("status") == "audio_only"),
            "issues_repaired": issues_repaired,
            "flags": flags,
            "notes": notes,
            "duration_seconds": round(time.time() - started, 3),
        }

        # --- G. write artifact (best-effort) ---
        try:
            if output_path:
                out = Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            result["flags"] = list(result.get("flags") or []) + [{"scope": "artifact_write", "reason": f"{type(exc).__name__}: {exc}"}]
        # Round-12 spatial hook (additive, gated): persist the per-cue pan
        # map for Stage 9's constant-power dialogue placement.
        try:
            if ENABLE_SPATIAL_STEREO_PANNING:
                from theatrical_postprod import atomic_write_json as _tr12_atomic

                _tr12_rows = [
                    {
                        "index": int(c.get("index", -1)),
                        "start": float(c.get("slot_start", 0.0) or 0.0),
                        "end": float(c.get("slot_end", 0.0) or 0.0),
                        "x_center": float(c.get("x_center", 0.5) or 0.5),
                    }
                    for c in cues
                    if isinstance(c, dict)
                    and float(c.get("slot_end", 0.0) or 0.0)
                    > float(c.get("slot_start", 0.0) or 0.0)
                ]
                _tr12_atomic(
                    STAGE_DIRS["diarization"] / "spatial_pan_map.json",
                    _tr12_rows,
                )
        except Exception as exc12:
            print(
                f"[visual-diarization] spatial pan map skipped "
                f"({type(exc12).__name__}: {exc12}).",
                flush=True,
            )
        # Round-21 engine 3 (additive, gated): persist per-cue gaze
        # orientations for Stage 3 annotation, Stage 5 addressee hints
        # and Stage 8 turned-away air roll-off.
        try:
            from config import ENABLE_ADDRESSEE_GAZE_TRACKING as _tr21_gaze_map_on

            if _tr21_gaze_map_on:
                from theatrical_postprod import atomic_write_json as _tr21_atomic_g

                _tr21_atomic_g(
                    STAGE_DIRS["diarization"] / "gaze_orientation_map.json",
                    {
                        "rows": [
                            {
                                "index": int(c.get("index", -1)),
                                "start": float(c.get("slot_start", 0.0) or 0.0),
                                "end": float(c.get("slot_end", 0.0) or 0.0),
                                "gaze_orientation": str(c.get("gaze_orientation") or "unknown"),
                                "head_yaw_ratio": float(c.get("head_yaw_ratio", 0.0) or 0.0),
                            }
                            for c in cues
                            if isinstance(c, dict)
                        ],
                        "count": len(cues),
                    },
                )
        except Exception as _tr21_gaze_exc:
            print(
                f"[visual-diarization] Round-21 gaze map skipped "
                f"({type(_tr21_gaze_exc).__name__}: {_tr21_gaze_exc}).",
                flush=True,
            )
        return result
    except Exception as exc:
        # Absolute safety net — never raise.
        return {
            "schema": "visual_diarization_v1",
            "available": False,
            "reason": f"exception:{type(exc).__name__}",
            "generated_at": _now_iso(),
            "video": str(video_path) if video_path else None,
            "video_path_exists": False,
            "video_duration_seconds": None,
            "frame_fps": _clamp_fps(fps),
            "frame_limit": int(frame_limit or 0),
            "frames_sampled": 0,
            "face_backend": "none",
            "faces_detected": 0,
            "clusters": [],
            "cluster_count": 0,
            "roster": [],
            "roster_count": 0,
            "roster_voice_count": 0,
            "voice_check": {"distinct_voices": True, "collisions": [], "voice_count": 0, "characters": 0},
            "cues": [],
            "cue_count": 0,
            "active_cue_count": 0,
            "audio_only_cue_count": 0,
            "issues_repaired": [],
            "flags": [{"scope": "top_level_exception", "reason": f"{type(exc).__name__}: {exc}"}],
            "notes": [f"exception:{exc}"],
            "duration_seconds": None,
        }
