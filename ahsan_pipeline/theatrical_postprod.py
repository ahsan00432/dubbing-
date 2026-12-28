# -*- coding: utf-8 -*-
"""Theatrical Post-Production - eight Dolby/IMAX-grade additive engines.

Round-12 directive: every engine composes ON TOP of the existing pipeline as
gated helpers with pure-NumPy/FFmpeg finite-safe fallbacks.  Disabling the
matching ``ENABLE_*`` flag in ``config.py`` (or the outer cell) reverts the
pipeline to the exact pre-Round-12 behaviour: no existing function, class,
fallback, error handler, teardown call, CLI flag or test was deleted.

Engines
-------
1.  ``ENABLE_SPATIAL_STEREO_PANNING``    - x_center constant-power pan (+-18%).
2.  ``ENABLE_SERIES_CONTINUITY_VAULT``   - cross-episode voice/register/lexicon locks.
3.  ``ENABLE_SCENE_DYNAMIC_LOUDNESS``    - 10 s window gain (-1.5 / +1.0 dB).
4.  ``ENABLE_VOCAL_EFFORT_EQ``           - spectral-tilt effort tags -> matched EQ.
5.  ``ENABLE_PLOSIVE_TRANSIENT_ALIGN``   - +-65 ms gap-safe plosive onset lock.
6.  ``ENABLE_IDIOM_POLISH_GATE``         - Qwen3-14B naturalness 1-5 polish gate.
7.  ``ENABLE_ADAPTIVE_DEESSER``          - 5.5-8.5 kHz split-band sibilance limiter.
8.  ``ENABLE_STEREO_AMBIENCE_WIDTH``     - M/S side +12% above 300 Hz, <250 Hz mono.

Every public helper is defensive: invalid/non-finite inputs never raise; they
degrade to a safe constant (or the unchanged input array) and stage hooks log
a warning and continue with the pre-Round-12 behaviour.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    # engine 1 - spatial stereo panning
    "smoothed_x_center",
    "pan_offset_from_x",
    "constant_power_gains",
    "apply_spatial_pan",
    # engine 2 - series continuity vault
    "series_vault_dir",
    "load_vault_json",
    "atomic_write_json",
    "speaker_feature_vector",
    "cosine_similarity",
    "match_series_speaker",
    "preload_series_voice_locks",
    "merge_series_ledger",
    "update_series_vault",
    # engine 3 - scene dynamic loudness
    "classify_scene_windows",
    "apply_scene_gains",
    # engine 4 - vocal effort EQ
    "spectral_tilt_db",
    "classify_vocal_effort",
    "effort_eq_spec",
    "peaking_coefficients",
    "high_shelf_coefficients",
    "apply_effort_eq",
    # engine 5 - plosive transient alignment
    "contains_plosive",
    "detect_burst_shift",
    "bounded_plosive_shift",
    # engine 6 - idiom polish gate
    "idiom_prompt_suffix",
    "parse_naturalness_score",
    # engine 7 - adaptive de-esser
    "de_esser_gain_curve",
    "apply_adaptive_deesser",
    # engine 8 - stereo ambience width
    "ms_ambience_width",
]


# --------------------------------------------------------------------------
# shared finite-safe utilities
# --------------------------------------------------------------------------
def _finite(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return number


def _clamp(value: Any, low: float, high: float, fallback: float) -> float:
    return max(low, min(high, _finite(value, fallback)))


def _cfg() -> Any:
    import config  # local import on purpose (keeps this module acyclic)

    return config


def _flag(name: str, default: bool = False) -> bool:
    try:
        return bool(getattr(_cfg(), name, default))
    except Exception:
        return default


def _as_array(samples: Any) -> Any | None:
    """Finite 1-D float32 numpy view or ``None`` when unusable."""
    try:
        import numpy as np

        array = np.asarray(samples, dtype=np.float32)
        if array.ndim > 1:
            array = array.mean(axis=1)
        if array.size == 0:
            return None
        return np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


def _stereo_view(samples: Any) -> Any | None:
    """Finite 2-D (n, 2) float32 view or ``None``."""
    try:
        import numpy as np

        array = np.asarray(samples, dtype=np.float32)
        if array.ndim == 1:
            array = np.repeat(array[:, None], 2, axis=1)
        if array.ndim != 2 or array.shape[0] == 0:
            return None
        if array.shape[1] == 1:
            array = np.repeat(array, 2, axis=1)
        elif array.shape[1] > 2:
            array = array[:, :2]
        return np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


def _edge_fades(view: Any, fade: int) -> None:
    """In-place raised-cosine edge fades (click protection)."""
    try:
        import numpy as np

        fade = int(max(4, min(fade, view.shape[0] // 2)))
        if fade < 4:
            return
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        view[:fade] *= ramp[:, None]
        view[-fade:] *= ramp[::-1][:, None]
    except Exception:
        return


# ==========================================================================
# Engine 1 - spatial stereo panning & on-screen localization
# ==========================================================================
def smoothed_x_center(centers: Sequence[Any], *, window: int = 5) -> list[float]:
    """Median-smoothed horizontal face centroid sequence (0.0 left .. 1.0 right)."""
    try:
        values = [_clamp(c, 0.0, 1.0, 0.5) for c in list(centers or []) if c is not None]
        if not values:
            return []
        window = max(1, int(window))
        out: list[float] = []
        for index in range(len(values)):
            lo = max(0, index - window // 2)
            hi = min(len(values), index + window // 2 + 1)
            window_values = sorted(values[lo:hi])
            out.append(round(window_values[len(window_values) // 2], 4))
        return out
    except Exception:
        return []


def pan_offset_from_x(x_center: Any) -> float:
    """Directive formula: clip((x_center - 0.5) * 0.36, -0.18, 0.18)."""
    x = _clamp(x_center, 0.0, 1.0, 0.5)
    return round(max(-0.18, min(0.18, (x - 0.5) * 0.36)), 4)


def constant_power_gains(offset: Any) -> tuple[float, float]:
    """Constant-power (equal-power) stereo gains for a pan offset in [-0.18, 0.18]."""
    try:
        p = _clamp(offset, -0.18, 0.18, 0.0) / 0.18  # normalize to [-1, 1]
        angle = (p + 1.0) * (math.pi / 4.0)  # 0 .. pi/2
        left = math.cos(angle)
        right = math.sin(angle)
        # Keep unity-ish loudness around center (cos+sin at center ~ 1.41 -> /sqrt2).
        return (round(left * math.sqrt(2.0) * 0.7071 * 1.4142, 4),
                round(right * math.sqrt(2.0) * 0.7071 * 1.4142, 4))
    except Exception:
        return (1.0, 1.0)


def apply_spatial_pan(
    audio: Any,
    sample_rate: int,
    rows: Sequence[dict],
) -> Any:
    """Per-segment constant-power pan of dubbed dialogue (Stage 9 pre-pass).

    ``rows`` carry {start, end, x_center} in seconds.  Slices are gained with
    short edge fades; any failure returns the input unchanged.
    """
    view = _stereo_view(audio)
    if view is None or not rows:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        work = view.copy()
        fade = max(16, sr // 200)  # ~5 ms
        for row in list(rows)[:4096]:
            if not isinstance(row, dict):
                continue
            try:
                start = max(0, int(float(row.get("start", -1.0)) * sr))
                end = min(work.shape[0], int(float(row.get("end", -1.0)) * sr))
            except (TypeError, ValueError):
                continue
            if end - start < 2 * fade:
                continue
            gains = constant_power_gains(pan_offset_from_x(row.get("x_center", 0.5)))
            slice_audio = work[start:end].copy()
            slice_audio[:, 0] *= np.float32(gains[0])
            slice_audio[:, 1] *= np.float32(gains[1])
            _edge_fades(slice_audio, fade)
            work[start:end] = slice_audio
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 2 - multi-episode series continuity vault
# ==========================================================================
_DEFAULT_VAULT = "/kaggle/working/ahsan_dub/series_vault"


def series_vault_dir() -> Path:
    """SERIES_VAULT_DIR (AHSAN_SERIES_VAULT_DIR, default /kaggle/working/...)."""
    try:
        raw = os.environ.get(
            "AHSAN_SERIES_VAULT_DIR",
            str(getattr(_cfg(), "SERIES_VAULT_DIR", _DEFAULT_VAULT)),
        )
        return Path(raw or _DEFAULT_VAULT)
    except Exception:
        return Path(_DEFAULT_VAULT)


def load_vault_json(name: str, default: Any) -> Any:
    """Guarded vault JSON reader; returns ``default`` on any problem."""
    try:
        path = series_vault_dir() / name
        if not path.is_file():
            return default
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded
    except Exception:
        return default


def atomic_write_json(path: Path, data: Any) -> bool:
    """Atomic vault write (tmp file + os.replace); never raises."""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            tmp_name = handle.name
        os.replace(tmp_name, path)
        return True
    except Exception:
        return False


def speaker_feature_vector(
    profile: dict | None,
    prosody_rows: Sequence[dict] | None = None,
    speaker: str = "",
) -> Any:
    """Centroid speaker feature vector for cosine matching across episodes.

    Uses stable, always-available stats: speaking rate, relative energy, F0
    slope, gender code and voice-hash - no model download required.
    """
    try:
        import numpy as np

        profile = profile if isinstance(profile, dict) else {}
        rates: list[float] = []
        energies: list[float] = []
        slopes: list[float] = []
        for row in list(prosody_rows or []):
            if not isinstance(row, dict):
                continue
            if speaker and str(row.get("speaker", "")) != speaker:
                continue
            if row.get("speaking_rate_sps"):
                rates.append(_finite(row.get("speaking_rate_sps"), 0.0))
            energies.append(_finite(row.get("relative_energy_db"), 0.0))
            slopes.append(_finite(row.get("f0_slope_hz_per_sec"), 0.0))
        gender = str(profile.get("detected_gender", "unknown")).lower()
        gender_code = 1.0 if gender.startswith("f") else (-1.0 if gender.startswith("m") else 0.0)
        voice = str(profile.get("maya2_voice", "") or "")
        voice_hash = (sum(ord(ch) for ch in voice) % 97) / 97.0 if voice else 0.0
        rate = float(np.median(rates)) if rates else 0.0
        energy = float(np.median(energies)) if energies else 0.0
        slope = float(np.median(slopes)) if slopes else 0.0
        vector = np.asarray(
            [rate, energy, slope, gender_code, voice_hash], dtype=np.float64
        )
        return np.nan_to_num(vector, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


def cosine_similarity(a: Any, b: Any) -> float:
    """Cosine similarity in [-1, 1]; 0.0 on degenerate inputs."""
    try:
        import numpy as np

        va = np.asarray(a, dtype=np.float64).ravel()
        vb = np.asarray(b, dtype=np.float64).ravel()
        if va.size == 0 or vb.size == 0 or va.size != vb.size:
            return 0.0
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        value = float(np.dot(va, vb) / (na * nb))
        return _clamp(value, -1.0, 1.0, 0.0)
    except Exception:
        return 0.0


def match_series_speaker(
    vector: Any,
    vault_vectors: dict,
    *,
    threshold: float = 0.72,
) -> str | None:
    """Best vault speaker with cosine >= 0.72 (directive threshold).

    Round-18 engine 5 (additive, gated): with
    ENABLE_STRICT_VAULT_EMBEDDING_LOCK the gate tightens to cosine >= 0.75
    AND a 15% margin over the runner-up candidate
    (runtime_stability_plus.strict_vault_match); flag-off keeps the exact
    legacy 0.72 scan.
    """
    try:
        if vector is None or not isinstance(vault_vectors, dict) or not vault_vectors:
            return None
        try:
            from config import ENABLE_STRICT_VAULT_EMBEDDING_LOCK as _tr18_sv_match

            if _tr18_sv_match:
                from runtime_stability_plus import strict_vault_match

                _tr18_scores = {
                    str(name): cosine_similarity(vector, stored)
                    for name, stored in vault_vectors.items()
                }
                return strict_vault_match(_tr18_scores)
        except Exception:
            pass
        best_name = None
        best_score = _clamp(threshold, -1.0, 1.0, 0.72)
        for name, stored in vault_vectors.items():
            score = cosine_similarity(vector, stored)
            if score >= best_score:
                best_score = score
                best_name = str(name)
        return best_name
    except Exception:
        return None


def preload_series_voice_locks(profiles: dict, prosody_rows: Sequence[dict] | None = None) -> dict:
    """Apply stored series voice locks to fresh-episode profiles (additive keys only)."""
    report: dict[str, Any] = {"matched": {}, "vault_present": False}
    try:
        if not _flag("ENABLE_SERIES_CONTINUITY_VAULT", True):
            return report
        voice_map = load_vault_json("series_voice_map.json", {})
        vectors_raw = load_vault_json("series_speaker_vectors.json", {})
        if not isinstance(voice_map, dict) or not voice_map:
            return report
        report["vault_present"] = True
        vault_vectors = {}
        if isinstance(vectors_raw, dict):
            for name, row in vectors_raw.items():
                if isinstance(row, (list, tuple)):
                    vault_vectors[str(name)] = row
        traits_map = load_vault_json("series_speaker_traits.json", {})
        if not isinstance(traits_map, dict):
            traits_map = {}
        try:
            from config import ENABLE_STRICT_VAULT_EMBEDDING_LOCK as _tr18_sv_pre

            _tr18_strict = bool(_tr18_sv_pre)
        except Exception:
            _tr18_strict = False
        profiles = profiles if isinstance(profiles, dict) else {}
        for speaker, profile in list(profiles.items()):
            if not isinstance(profile, dict):
                continue
            vector = speaker_feature_vector(profile, prosody_rows, speaker=str(speaker))
            matched = match_series_speaker(vector, vault_vectors)
            if matched is None and not _tr18_strict:
                # Fall back to exact-name match for stable speaker labels.
                # Round-18 engine 5: the strict lock NEVER binds on mutable
                # diarization labels - embedding evidence only.
                if str(speaker) in voice_map:
                    matched = str(speaker)
            if matched is None:
                continue
            if _tr18_strict:
                # Round-18 engine 5: gender/gravity archetype agreement -
                # the stored traits must match this profile (unknown vault
                # traits keep the strict-cosine binding; disagreement rejects).
                try:
                    _tr18_va = traits_map.get(str(matched))
                    if isinstance(_tr18_va, dict) and _tr18_va:
                        _tr18_ok = True
                        _tr18_g_mine = str(profile.get("detected_gender", "") or "").lower()
                        _tr18_g_vault = str(_tr18_va.get("detected_gender", "") or "").lower()
                        if _tr18_g_mine and _tr18_g_vault and _tr18_g_mine[0] != _tr18_g_vault[0]:
                            _tr18_ok = False
                        _tr18_a_mine = str(profile.get("gravity_archetype", "") or "").lower()
                        _tr18_a_vault = str(_tr18_va.get("gravity_archetype", "") or "").lower()
                        if _tr18_a_mine and _tr18_a_vault and _tr18_a_mine != _tr18_a_vault:
                            _tr18_ok = False
                        if not _tr18_ok:
                            report.setdefault("rejected", {})[str(speaker)] = (
                                "gender_or_gravity_archetype_disagreement"
                            )
                            continue
                except Exception:
                    pass
            stored_voice = None
            stored = voice_map.get(matched)
            if isinstance(stored, dict):
                stored_voice = stored.get("maya2_voice") or stored.get("voice")
            elif isinstance(stored, str):
                stored_voice = stored
            if stored_voice:
                profile["series_voice_lock"] = str(stored_voice)
                profile["series_matched_speaker"] = matched
                report["matched"][str(speaker)] = matched
        return report
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report



def persist_series_traits(profiles: dict | None = None) -> dict:
    """Round-18 engine 5 (additive, gated): snapshot gender + gravity
    archetype per vault speaker for the strict embedding lock (first-wins,
    never raises)."""
    status: dict[str, Any] = {"written": False}
    try:
        if not _flag("ENABLE_STRICT_VAULT_EMBEDDING_LOCK", True):
            status["skipped"] = "flag off"
            return status
        profiles = profiles if isinstance(profiles, dict) else {}
        vault = series_vault_dir()
        vault.mkdir(parents=True, exist_ok=True)
        existing = load_vault_json("series_speaker_traits.json", {})
        merged = dict(existing) if isinstance(existing, dict) else {}
        for speaker, profile in profiles.items():
            if not isinstance(profile, dict):
                continue
            key = str(speaker)
            if key in merged:
                continue
            gender = str(profile.get("detected_gender", "") or "").lower()
            archetype = str(profile.get("gravity_archetype", "") or "").lower()
            if gender or archetype:
                merged[key] = {
                    "detected_gender": gender,
                    "gravity_archetype": archetype,
                }
        if atomic_write_json(vault / "series_speaker_traits.json", merged):
            status["written"] = True
            status["speakers"] = len(merged)
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def merge_series_ledger(local: dict, incoming: dict) -> dict:
    """First-wins merge: local (current episode) entries are never overwritten."""
    try:
        merged: dict[str, str] = {}
        # First-wins: the LOCAL (current-episode) ledger is applied first so
        # curated registers/pronunciations are never overwritten by the vault.
        for source in (local, incoming):
            if isinstance(source, dict):
                for key, value in source.items():
                    merged.setdefault(str(key), str(value))
        return merged
    except Exception:
        return dict(local) if isinstance(local, dict) else {}


def update_kinship_titles(locks: dict) -> dict:
    """Persist Round-20 kinship title locks into series_honorific_ledger.json.

    First-wins merge under the "kinship_titles" key so Episode 2+ keeps the
    exact locked canonical address per speaker pair. Never raises.
    """
    status: dict[str, Any] = {"written": False, "pairs": 0}
    try:
        if not isinstance(locks, dict) or not locks:
            return status
        if not _flag("ENABLE_SERIES_CONTINUITY_VAULT", True):
            status["skipped"] = "flag off"
            return status
        vault = series_vault_dir()
        vault.mkdir(parents=True, exist_ok=True)
        existing = load_vault_json("series_honorific_ledger.json", {})
        payload = dict(existing) if isinstance(existing, dict) else {}
        merged = payload.get("kinship_titles")
        merged = dict(merged) if isinstance(merged, dict) else {}
        for pair, entry in locks.items():
            key = str(pair)
            if key not in merged and isinstance(entry, dict):
                merged[key] = entry
        payload["kinship_titles"] = merged
        if atomic_write_json(vault / "series_honorific_ledger.json", payload):
            status["written"] = True
            status["pairs"] = len(merged)
    except Exception as exc:
        try:
            print(
                f"WARNING: Round-20 kinship title vault update failed "
                f"({type(exc).__name__}: {exc}); local artifacts unaffected.",
                flush=True,
            )
        except Exception:
            pass
    return status


def update_series_vault(
    *,
    voice_map: dict | None = None,
    profiles: dict | None = None,
    prosody_rows: Sequence[dict] | None = None,
    honorific_ledger: dict | None = None,
    phonetic_lexicon: dict | None = None,
) -> dict:
    """Atomically refresh all four vault artifacts at Stage 5 exit (additive,
    first-wins merges so Episode 2+ keeps exact actor voices/registers/names)."""
    status: dict[str, Any] = {"written": []}
    try:
        if not _flag("ENABLE_SERIES_CONTINUITY_VAULT", True):
            status["skipped"] = "flag off"
            return status
        vault = series_vault_dir()
        vault.mkdir(parents=True, exist_ok=True)

        # 1) series_voice_map.json (+ speaker vectors for cosine matching)
        existing_map = load_vault_json("series_voice_map.json", {})
        merged_map = dict(existing_map) if isinstance(existing_map, dict) else {}
        vectors = load_vault_json("series_speaker_vectors.json", {})
        merged_vectors = dict(vectors) if isinstance(vectors, dict) else {}
        profiles = profiles if isinstance(profiles, dict) else {}
        for speaker, profile in profiles.items():
            if not isinstance(profile, dict):
                continue
            voice = profile.get("maya2_voice") or profile.get("series_voice_lock")
            if not voice:
                continue
            key = str(speaker)
            if key not in merged_map:  # first-wins across episodes
                merged_map[key] = {"maya2_voice": str(voice)}
            vector = speaker_feature_vector(profile, prosody_rows, speaker=key)
            if vector is not None and key not in merged_vectors:
                merged_vectors[key] = [round(float(v), 6) for v in vector]
        if voice_map:
            for key, value in voice_map.items():
                merged_map.setdefault(str(key), value)
        # Round-18 engine 5: gender/gravity archetype traits for the strict
        # embedding lock (first-wins so earlier episodes stay authoritative).
        existing_traits = load_vault_json("series_speaker_traits.json", {})
        merged_traits = dict(existing_traits) if isinstance(existing_traits, dict) else {}
        for speaker, profile in profiles.items():
            if not isinstance(profile, dict):
                continue
            key = str(speaker)
            if key in merged_traits:
                continue
            _tr18_gender = str(profile.get("detected_gender", "") or "").lower()
            _tr18_arch = str(profile.get("gravity_archetype", "") or "").lower()
            if _tr18_gender or _tr18_arch:
                merged_traits[key] = {
                    "detected_gender": _tr18_gender,
                    "gravity_archetype": _tr18_arch,
                }
        if atomic_write_json(vault / "series_speaker_traits.json", merged_traits):
            status["written"].append("series_speaker_traits.json")
        if atomic_write_json(vault / "series_voice_map.json", merged_map):
            status["written"].append("series_voice_map.json")
        if atomic_write_json(vault / "series_speaker_vectors.json", merged_vectors):
            status["written"].append("series_speaker_vectors.json")
        # Directive also names an embeddings npz - store the same centroids.
        try:
            import numpy as np

            if merged_vectors:
                names = sorted(merged_vectors.keys())
                matrix = np.asarray(
                    [merged_vectors[name] for name in names], dtype=np.float64
                )
                np.savez_compressed(
                    vault / "series_speaker_embeddings.npz",
                    names=np.asarray(names, dtype=object),
                    vectors=matrix,
                )
                status["written"].append("series_speaker_embeddings.npz")
        except Exception:
            pass

        # 2) series_honorific_ledger.json (first-wins merge)
        existing_ledger = load_vault_json("series_honorific_ledger.json", {})
        merged_ledger = merge_series_ledger(
            honorific_ledger if isinstance(honorific_ledger, dict) else {},
            existing_ledger if isinstance(existing_ledger, dict) else {},
        )
        if atomic_write_json(vault / "series_honorific_ledger.json", merged_ledger):
            status["written"].append("series_honorific_ledger.json")

        # 3) series_phonetic_lexicon.json (first-wins merge)
        existing_lex = load_vault_json("series_phonetic_lexicon.json", {})
        merged_lex = merge_series_ledger(
            phonetic_lexicon if isinstance(phonetic_lexicon, dict) else {},
            existing_lex if isinstance(existing_lex, dict) else {},
        )
        if atomic_write_json(vault / "series_phonetic_lexicon.json", merged_lex):
            status["written"].append("series_phonetic_lexicon.json")
        return status
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        return status


# ==========================================================================
# Engine 3 - scene-aware dynamic loudness
# ==========================================================================
def classify_scene_windows(
    background_audio: Any,
    sample_rate: int,
    *,
    window_sec: float = 10.0,
    quiet_rel_db: float = -10.0,
    action_rel_db: float = 6.0,
) -> list[dict]:
    """Classify 10 s background-stem windows: quiet_intelligent -> -1.5 dB,
    normal_dialogue -> 0 dB, high_action -> +1.0 dB (relative to median RMS)."""
    rows: list[dict] = []
    try:
        import numpy as np

        array = _as_array(background_audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0:
            return rows
        window = max(1, int(_clamp(window_sec, 1.0, 60.0, 10.0) * sr))
        energies: list[float] = []
        spans: list[tuple[int, int]] = []
        for start in range(0, array.size, window):
            end = min(array.size, start + window)
            seg = array[start:end]
            rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
            energies.append(20.0 * math.log10(rms + 1e-9))
            spans.append((start, end))
        if not energies:
            return rows
        median_db = float(np.median(energies))
        for (start, end), db in zip(spans, energies):
            rel = db - median_db
            if rel <= quiet_rel_db:
                label, gain = "quiet_intimate", -1.5
            elif rel >= action_rel_db:
                label, gain = "high_action", 1.0
            else:
                label, gain = "normal_dialogue", 0.0
            rows.append(
                {
                    "start": round(start / sr, 3),
                    "end": round(end / sr, 3),
                    "class": label,
                    "gain_db": gain,
                    "rel_db": round(rel, 2),
                }
            )
        return rows
    except Exception:
        return rows


def apply_scene_gains(audio: Any, sample_rate: int, windows: Sequence[dict]) -> Any:
    """Apply per-window dialogue target gains (-1.5 / 0 / +1.0 dB) with fades."""
    view = _stereo_view(audio)
    if view is None or not windows:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        work = view.copy()
        fade = max(16, sr // 100)  # ~10 ms
        for row in list(windows)[:4096]:
            if not isinstance(row, dict):
                continue
            gain_db = _clamp(row.get("gain_db"), -6.0, 6.0, 0.0)
            if abs(gain_db) < 0.01:
                continue
            try:
                start = max(0, int(float(row.get("start", -1.0)) * sr))
                end = min(work.shape[0], int(float(row.get("end", -1.0)) * sr))
            except (TypeError, ValueError):
                continue
            if end - start < 2 * fade:
                continue
            factor = np.float32(10.0 ** (gain_db / 20.0))
            slice_audio = work[start:end].copy()
            slice_audio *= factor
            _edge_fades(slice_audio, fade)
            work[start:end] = slice_audio
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 4 - vocal effort & spectral tilt conditioning
# ==========================================================================
def spectral_tilt_db(samples: Any, sample_rate: int) -> float:
    """log20(energy_1k_4k / energy_150_600) in dB (finite-safe, 0.0 fallback)."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0 or array.size < 512:
        return 0.0
    try:
        import numpy as np

        window = array[: min(array.size, sr * 8)]
        spectrum = np.abs(np.fft.rfft(window * np.hanning(window.size)))
        freqs = np.fft.rfftfreq(window.size, 1.0 / sr)
        power = np.square(spectrum, dtype=np.float64)

        def band(low: float, high: float) -> float:
            mask = (freqs >= low) & (freqs < high)
            return float(np.sum(power[mask])) + 1e-12

        chest = band(150.0, 600.0)
        upper = band(1000.0, 4000.0)
        return round(10.0 * math.log10(upper / chest), 3)
    except Exception:
        return 0.0


def classify_vocal_effort(tilt_db: Any, baseline_median_db: Any) -> str:
    """whisper_soft / conversational / projected_shout vs speaker median tilt."""
    tilt = _finite(tilt_db, 0.0)
    baseline = _finite(baseline_median_db, tilt)
    rel = tilt - baseline
    if rel < -3.0:
        return "whisper_soft"
    if rel > 3.0:
        return "projected_shout"
    return "conversational"


def effort_eq_spec(tag: str) -> dict | None:
    """Directive DSP per effort tag (None for conversational / unknown)."""
    try:
        label = str(tag or "").strip().lower()
        if label == "projected_shout":
            return {"peaking": [(2800.0, 1.4, 1.4)]}
        if label == "whisper_soft":
            return {"peaking": [(240.0, -2.0, 1.0)], "high_shelf": (5500.0, 1.0)}
        return None
    except Exception:
        return None


def peaking_coefficients(fs: float, f0: float, gain_db: float, q: float) -> tuple | None:
    """RBJ peaking-EQ biquad (A, w0, alpha -> b, a); None when invalid."""
    try:
        fs = _finite(fs, 0.0)
        f0 = _clamp(f0, 20.0, fs / 2.0 - 100.0 if fs > 400.0 else 20.0, 1000.0)
        gain_db = _clamp(gain_db, -24.0, 24.0, 0.0)
        q = _clamp(q, 0.1, 10.0, 1.0)
        if fs <= 0 or abs(gain_db) < 0.01:
            return None
        import math as _math

        a = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * _math.pi * f0 / fs
        cos_w0 = _math.cos(w0)
        sin_w0 = _math.sin(w0)
        alpha = sin_w0 / (2.0 * q)
        b0 = 1.0 + alpha * a
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a
        a0 = 1.0 + alpha / a
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a
        if abs(a0) < 1e-12:
            return None
        return (
            (b0 / a0, b1 / a0, b2 / a0),
            (1.0, a1 / a0, a2 / a0),
        )
    except Exception:
        return None


def high_shelf_coefficients(fs: float, f0: float, gain_db: float, q: float = 0.707) -> tuple | None:
    """RBJ high-shelf biquad; None when invalid."""
    try:
        fs = _finite(fs, 0.0)
        f0 = _clamp(f0, 20.0, fs / 2.0 - 100.0 if fs > 400.0 else 20.0, 4000.0)
        gain_db = _clamp(gain_db, -24.0, 24.0, 0.0)
        q = _clamp(q, 0.1, 10.0, 0.707)
        if fs <= 0 or abs(gain_db) < 0.01:
            return None
        import math as _math

        a = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * _math.pi * f0 / fs
        cos_w0 = _math.cos(w0)
        sin_w0 = _math.sin(w0)
        alpha = sin_w0 / (2.0 * q)
        two_sqrt_a_alpha = 2.0 * _math.sqrt(a) * alpha
        b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
        a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
        if abs(a0) < 1e-12:
            return None
        return (
            (b0 / a0, b1 / a0, b2 / a0),
            (1.0, a1 / a0, a2 / a0),
        )
    except Exception:
        return None


def apply_effort_eq(
    audio: Any,
    sample_rate: int,
    rows: Sequence[dict],
) -> Any:
    """Per-segment effort EQ (Stage 8): peaking + shelf biquads per tag."""
    view = _stereo_view(audio)
    if view is None or not rows:
        return audio
    try:
        import numpy as np
        from scipy.signal import lfilter  # stage8 already depends on scipy

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        work = view.copy()
        fade = max(16, sr // 200)
        applied = 0
        for row in list(rows)[:4096]:
            if not isinstance(row, dict):
                continue
            spec = effort_eq_spec(str(row.get("effort", "")))
            if not spec:
                continue
            try:
                start = max(0, int(float(row.get("start", -1.0)) * sr))
                end = min(work.shape[0], int(float(row.get("end", -1.0)) * sr))
            except (TypeError, ValueError):
                continue
            if end - start < 4 * fade:
                continue
            slice_audio = work[start:end].astype(np.float64, copy=True)
            for channel in range(slice_audio.shape[1]):
                signal = slice_audio[:, channel]
                for f0, gain, q in spec.get("peaking", []):
                    coeffs = peaking_coefficients(float(sr), f0, gain, q)
                    if coeffs:
                        b, a = coeffs
                        signal = lfilter(b, a, signal)
                shelf = spec.get("high_shelf")
                if shelf:
                    coeffs = high_shelf_coefficients(float(sr), shelf[0], shelf[1])
                    if coeffs:
                        b, a = coeffs
                        signal = lfilter(b, a, signal)
                slice_audio[:, channel] = signal
            slice_audio = np.nan_to_num(
                slice_audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32)
            _edge_fades(slice_audio, fade)
            work[start:end] = slice_audio
            applied += 1
        if applied == 0:
            return audio
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 5 - lip-closure plosive & consonant transient alignment
# ==========================================================================
_PLOSIVE_CHARS = set("पफबभमतटकپبتمتک")


def contains_plosive(text: str) -> bool:
    try:
        return any(ch in _PLOSIVE_CHARS for ch in str(text or ""))
    except Exception:
        return False


def detect_burst_shift(
    tts_audio: Any,
    source_window: Any,
    sample_rate: int,
    *,
    max_shift_ms: float = 65.0,
) -> float:
    """Cross-correlate TTS onset envelope against the original actor window ->
    best shift in SECONDS (positive = move TTS later), bounded to +-max_shift_ms.
    0.0 on any degenerate input."""
    tts = _as_array(tts_audio)
    src = _as_array(source_window)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if tts is None or src is None or sr <= 0:
        return 0.0
    try:
        import numpy as np

        max_shift = int(sr * _clamp(max_shift_ms, 0.0, 200.0, 65.0) / 1000.0)
        if max_shift < 1 or tts.size < 64 or src.size < 64:
            return 0.0
        # Envelopes (rectified, decimated to 1 ms) keep the search tiny.
        hop = max(1, sr // 1000)

        def envelope(array):
            frames = array[: (array.size // hop) * hop].reshape(-1, hop)
            return np.abs(frames).mean(axis=1).astype(np.float64)

        env_t = envelope(tts)
        env_s = envelope(src)
        n = min(env_t.size, env_s.size, 4000)
        if n < 16:
            return 0.0
        env_t = env_t[:n] - float(np.mean(env_t[:n]))
        env_s = env_s[:n] - float(np.mean(env_s[:n]))
        if float(np.max(np.abs(env_t))) < 1e-9 or float(np.max(np.abs(env_s))) < 1e-9:
            return 0.0
        corr = np.correlate(env_s, env_t, mode="full")
        mid = n - 1
        lo = max(0, mid - max_shift)
        hi = min(corr.size, mid + max_shift + 1)
        best = int(np.argmax(corr[lo:hi])) + lo - mid  # in ms
        return float(_clamp(best / 1000.0, -max_shift_ms / 1000.0, max_shift_ms / 1000.0, 0.0))
    except Exception:
        return 0.0


def bounded_plosive_shift(
    raw_shift: float,
    *,
    pre_gap_sec: float,
    post_gap_sec: float,
    max_shift_ms: float = 65.0,
    collision_reserve_sec: float = 0.02,
) -> float:
    """Clamp a candidate shift to +-65 ms AND to the available pre/post silence
    (minus a 20 ms collision reserve) so inter-line collisions never occur."""
    try:
        limit = _clamp(max_shift_ms, 0.0, 200.0, 65.0) / 1000.0
        pre = max(0.0, _finite(pre_gap_sec, 0.0)) - max(0.0, collision_reserve_sec)
        post = max(0.0, _finite(post_gap_sec, 0.0)) - max(0.0, collision_reserve_sec)
        shift = _finite(raw_shift, 0.0)
        if shift > 0.0:
            shift = min(shift, limit, max(0.0, post))
        elif shift < 0.0:
            shift = max(shift, -limit, -max(0.0, pre))
        return round(shift, 4)
    except Exception:
        return 0.0


# ==========================================================================
# Engine 6 - translation idiom naturalness critique & polish gate
# ==========================================================================
def idiom_prompt_suffix(target_language: str = "hi") -> str:
    """Additive Stage-5 prompt instruction: self-score naturalness 1-5 and
    polish stiff literal phrasing while preserving meaning/gender/register."""
    try:
        lang = str(target_language or "hi").lower()
        language_name = "Hindi/Urdu (Hindustani)" if lang in {"hi", "ur"} else str(target_language)
        return (
            " Naturalness polish gate: after translating, self-score how natural "
            f"and colloquial the line sounds in spoken {language_name} on a 1-5 "
            "scale (1 = stiff/literal, 5 = native spoken dialogue). If the score "
            "is below 4, rewrite the line once into natural spoken dialogue that "
            "polishes stiff literal phrasing while preserving the exact meaning, "
            "grammatical gender, honorific register, Hindi nuktas, and the "
            "duration budget. Return the final line with an extra integer field "
            '"naturalness_score" (1-5) in the JSON object.'
        )
    except Exception:
        return ""


def parse_naturalness_score(payload: Any) -> int | None:
    """Extract a clamped 1-5 naturalness score from a model response object."""
    try:
        if isinstance(payload, dict):
            for key in ("naturalness_score", "naturalness", "idiom_score"):
                if key in payload:
                    value = int(round(_finite(payload.get(key), 0.0)))
                    if 1 <= value <= 5:
                        return value
        return None
    except Exception:
        return None


# ==========================================================================
# Engine 7 - adaptive split-band de-esser & sibilance limiter
# ==========================================================================
def de_esser_gain_curve(
    audio: Any,
    sample_rate: int,
    *,
    threshold_db: float = -26.0,
    max_reduction_db: float = -3.5,
    attack_ms: float = 4.0,
    release_ms: float = 45.0,
    lo_hz: float = 5500.0,
    hi_hz: float = 8500.0,
) -> Any | None:
    """Per-sample gain curve for the 5.5-8.5 kHz split band (None on failure)."""
    array = _as_array(audio)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0:
        return None
    try:
        import numpy as np

        lo = _clamp(lo_hz, 3000.0, 12000.0, 5500.0)
        hi = _clamp(hi_hz, lo + 500.0, min(18000.0, sr / 2.0 - 100.0 if sr > 400.0 else 16000.0), 8500.0)
        threshold = _clamp(threshold_db, -60.0, -6.0, -26.0)
        max_reduction = -abs(_clamp(max_reduction_db, 0.0, 24.0, 3.5))
        # FFT band extraction (zero-phase, finite-safe).
        spec = np.fft.rfft(array)
        freqs = np.fft.rfftfreq(array.size, 1.0 / sr)
        mask = ((freqs >= lo) & (freqs <= hi)).astype(np.float64)
        band = np.fft.irfft(spec * mask, n=array.size)
        hop = max(1, sr // 1000)  # 1 ms envelope
        frames = band[: (band.size // hop) * hop].reshape(-1, hop)
        band_db = 20.0 * np.log10(np.abs(frames).max(axis=1) + 1e-9)
        over = np.maximum(0.0, band_db - threshold)  # dB above threshold
        reduction = np.minimum(over, -max_reduction)  # capped at max_reduction (negative)
        target_gain_db = np.minimum(0.0, reduction)
        # Attack/release smoothing in the 1 ms domain.
        attack = max(1, int(_clamp(attack_ms, 0.1, 50.0, 4.0)))
        release = max(1, int(_clamp(release_ms, 1.0, 500.0, 45.0)))
        smoothed = np.zeros_like(target_gain_db)
        state = 0.0
        for i, target in enumerate(target_gain_db):
            coeff = attack if target < state else release
            state += (target - state) / coeff
            smoothed[i] = state
        gain_curve = np.repeat(10.0 ** (smoothed / 20.0), hop)
        if gain_curve.size < array.size:
            gain_curve = np.pad(gain_curve, (0, array.size - gain_curve.size), mode="edge")
        gain_curve = gain_curve[: array.size]
        return np.nan_to_num(gain_curve, copy=False, nan=1.0, posinf=1.0, neginf=1.0).astype(
            np.float32
        )
    except Exception:
        return None


def apply_adaptive_deesser(audio: Any, sample_rate: int) -> Any:
    """Split-band sibilance limiter (Stage 8); returns input unchanged on any issue."""
    view = _stereo_view(audio)
    if view is None:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        mono = view.mean(axis=1)
        curve = de_esser_gain_curve(mono, sr)
        if curve is None:
            return audio
        work = view * curve[:, None]
        peak = float(np.max(np.abs(work))) if work.size else 0.0
        if peak > 0.99:
            work *= 0.99 / peak
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 8 - true stereo ambience width & binaural room glue
# ==========================================================================
def ms_ambience_width(
    audio: Any,
    sample_rate: int,
    *,
    side_boost_db: float = 1.0,
    side_hp_hz: float = 300.0,
    mono_below_hz: float = 250.0,
) -> Any:
    """Phase-coherent M/S imager for the background + room-tone bus:
    side energy +12% (+1.0 dB) above 300 Hz, strictly mono below 250 Hz."""
    view = _stereo_view(audio)
    if view is None:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0 or view.shape[0] < 64:
            return audio
        left = view[:, 0].astype(np.float64)
        right = view[:, 1].astype(np.float64)
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        spectrum = np.fft.rfft(side)
        freqs = np.fft.rfftfreq(side.size, 1.0 / sr)
        hp = _clamp(side_hp_hz, 40.0, 4000.0, 300.0)
        mono_below = _clamp(mono_below_hz, 20.0, hp, 250.0)
        boost = 10.0 ** (_clamp(side_boost_db, -6.0, 12.0, 1.0) / 20.0)
        weight = np.full(freqs.shape, boost, dtype=np.float64)
        weight[freqs < hp] = 1.0  # keep low-mid side untouched...
        weight[freqs < mono_below] = 0.0  # ...and strictly mono below 250 Hz
        side_wide = np.fft.irfft(spectrum * weight, n=side.size)
        new_left = np.nan_to_num(mid + side_wide, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        new_right = np.nan_to_num(mid - side_wide, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        out = np.stack([new_left, new_right], axis=1).astype(np.float32)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.99:
            out *= 0.99 / peak
        return out
    except Exception:
        return audio
