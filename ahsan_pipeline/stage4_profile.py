# AUDIT/UPDATE NOTES (2026-12-12): Role, delivery tone and energy are now explicit, safe-defaulted profile fields. Enemy roles carry a sharp/confrontational street-drama tone; ally/lead roles are confident and assertive; everyday/unknown roles keep a natural informal register. These fields guide Stage 5 only; they never override the deterministic named-voice lock or enable cloning. Profile normalization, evidence collection and fallback paths remain guarded and continue to return a neutral profile + named-voice fallback.
# AUDIO-REALISM / CHARACTER-PROFILING AUDIT
# Findings: Stage 3 produced diarized speaker IDs, but Stage 4 had no persisted
# episode-level voice map. Stage 6 used a process-local voice cache and could
# raise on malformed profiles, missing speaker IDs, duplicate character names,
# or more speakers than available voices. Profiling/model failures and malformed
# LLM JSON could also abort the whole run.
# Fallback behavior: every profile parse, acoustic lookup, speaker lookup, and
# per-speaker profiling step is wrapped in try/except Exception. Bad speakers get
# a neutral profile; missing/malformed fields get safe defaults; a supported
# named voice is locked once per episode in audio_realism.py; and voice-pool
# exhaustion logs a deterministic collision/reuse instead of raising. The
# episode map and collision check are written as artifacts even on fallback.
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from config import (
    PROFILE_MODEL,
    STAGE_DIRS,
    TARGET_LANGUAGE,
    ENABLE_PROSODY_CONTOUR_TRANSFER,
    ENABLE_PERSPECTIVE_FILTERING,
    ENABLE_CROWD_PASSTHROUGH,
    ENABLE_SERIES_CONTINUITY_VAULT,
    ENABLE_VOCAL_EFFORT_EQ,
)
from llm_utils import hostile_source_cues, infer_addressee
from utils_gpu import read_audio_cached, release_vram, write_json
import audio_realism
from voice_profiles import (
    _ACOUSTIC_GENDER_FEMALE_MIN_HZ,
    _ACOUSTIC_GENDER_MALE_MAX_HZ,
    _REFERENCE_SIMILARITY_LIMIT,
    _generated_character_name,
    _profile_names,
    acoustic_voice_metrics,
    deterministic_voice_assignment,
    reference_similarity_scores,
)


def _extract_json(text: object) -> dict:
    """Return a JSON object or an empty dict; never raise on malformed model output."""
    try:
        raw = "" if text is None else str(text)
        decoder = json.JSONDecoder()
        for start, character in enumerate(raw):
            if character != "{":
                continue
            try:
                result, _ = decoder.raw_decode(raw, start)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(result, dict):
                return result
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Character profile JSON parse failed: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
    return {}



_ENEMY_ROLE_WORDS = (
    "enemy", "enemies", "antagonist", "villain", "rival", "adversary",
    "opponent", "foe", "bad_guy", "bad guy",
)
_ALLY_ROLE_WORDS = (
    "ally", "allies", "friend", "friends", "hero", "heroes", "protagonist",
    "lead", "leader", "leader_lead", "principal",
)
_DEFAULT_PROFILE_ROLE = "unknown"


def _profile_role(profile) -> str:
    try:
        if not isinstance(profile, dict):
            return _DEFAULT_PROFILE_ROLE
        raw = None
        for key in (
            "role", "character_role", "persona_role", "narrative_role",
            "casting_role", "story_role",
        ):
            value = profile.get(key)
            if isinstance(value, str) and value.strip():
                raw = value.strip().lower()
                break
        if raw is None:
            return _DEFAULT_PROFILE_ROLE
        normalized = raw.replace("-", "_").replace(" ", "_")
        if any(word in normalized for word in _ENEMY_ROLE_WORDS):
            return "enemy"
        if any(word in normalized for word in _ALLY_ROLE_WORDS):
            return "ally"
        return "everyday"
    except Exception:
        return _DEFAULT_PROFILE_ROLE


def _role_delivery_tone(role: str) -> str:
    if role == "enemy":
        return "sharp, confrontational street drama"
    if role == "ally":
        return "confident, assertive"
    return "natural, conversational"


def _role_energy(role: str) -> str:
    if role in {"enemy", "ally"}:
        return "high"
    if role == "everyday":
        return "moderate"
    return "neutral"


def _normalize_profile(profile: object) -> dict:
    """Normalize a profile with safe defaults for every missing/malformed field."""
    try:
        normalized = dict(profile) if isinstance(profile, dict) else {}
        gender = str(normalized.get("gender_presentation", "")).strip().casefold()
        if gender in {"female", "woman", "girl", "feminine"}:
            normalized["gender_presentation"] = "female"
        elif gender in {"male", "man", "boy", "masculine"}:
            normalized["gender_presentation"] = "male"
        elif gender in {"nonbinary", "non-binary"}:
            normalized["gender_presentation"] = "nonbinary"
        else:
            normalized["gender_presentation"] = "unknown"
        try:
            confidence = float(normalized.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        normalized["confidence"] = confidence if 0.0 <= confidence <= 1.0 else 0.0
        for key in ("canonical_name", "display_name"):
            value = normalized.get(key)
            normalized[key] = value.strip() if isinstance(value, str) and value.strip() else "unknown"
        for key in ("voice_style", "emotional_range"):
            value = normalized.get(key)
            normalized[key] = value.strip() if isinstance(value, str) and value.strip() else "unknown"
        aliases = normalized.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        normalized["aliases"] = [
            alias.strip() for alias in aliases if isinstance(alias, str) and alias.strip()
        ] if isinstance(aliases, list) else []
        role = _profile_role(normalized)
        normalized["role"] = role
        normalized["delivery_tone"] = _role_delivery_tone(role)
        normalized["delivery_energy"] = _role_energy(role)
        normalized["aggression_level"] = "sharp" if role == "enemy" else "balanced"
        normalized["voice_cloning"] = False
        return normalized
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Profile normalization failed; using neutral profile: {type(exc).__name__}: {exc}")
        return {
            "canonical_name": "unknown",
            "display_name": "unknown",
            "gender_presentation": "unknown",
            "voice_style": "natural conversational voice",
            "emotional_range": "neutral",
            "confidence": 0.0,
            "aliases": [],
            "role": "unknown",
            "delivery_tone": "natural, conversational",
            "delivery_energy": "neutral",
            "aggression_level": "balanced",
            "voice_cloning": False,
        }


def _format_speaker_evidence(item: dict, items: list[dict], speaker: str) -> str:
    """Build bounded evidence text without KeyError on malformed subtitle rows."""
    try:
        index = max(0, min(len(items) - 1, int(item.get("index", 0))))
        previous = items[max(0, index - 1)] if items else {}
        following = items[min(len(items) - 1, index + 1)] if items else {}
        return (
            f'{float(item.get("start", 0.0)):.2f}-{float(item.get("end", 0.0)):.2f}s | '
            f'previous [{previous.get("speaker_id", "spk1")}]: {previous.get("text", "")} | '
            f'TARGET [{speaker}]: {item.get("text", "")} | '
            f'next [{following.get("speaker_id", "spk1")}]: {following.get("text", "")}'
        )
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Speaker evidence formatting failed: {type(exc).__name__}: {exc}")
        safe_item = item if isinstance(item, dict) else {}
        return f"TARGET [{speaker}]: {str(safe_item.get('text', ''))[:300]}"


def _annotate_scene_registers(items: list[dict]) -> dict[str, dict]:
    profiles: dict[str, dict] = {}
    scene_locks: dict[str, dict] = {}
    previous_end = None
    scene_id = 0
    for index, item in enumerate(items):
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        if previous_end is not None and start - previous_end > 45.0:
            scene_locks.clear()
            scene_id += 1
        previous_end = max(previous_end or end, end)

        speaker = str(item.get("speaker_id") or "spk1")
        addressee = infer_addressee(items, index)
        cues = hostile_source_cues(str(item.get("text", "")))
        try:
            intensity_dbfs = float(item["source_vocal_rms_dbfs"])
        except (KeyError, TypeError, ValueError):
            intensity_dbfs = None
        high_intensity = intensity_dbfs is not None and intensity_dbfs >= -18.0
        pair_key = f"{speaker} -> {addressee}" if addressee else None
        if cues and pair_key:
            scene_locks[pair_key] = {
                "register": "hostile_intimate",
                "locked": True,
                "reason": "hostile source dialogue",
                "source_cues": cues,
                "high_acoustic_intensity": high_intensity,
                "source_vocal_rms_dbfs": intensity_dbfs,
                "urdu_forms": ["تو", "تیری", "تجھے", "تم"],
                "hindi_forms": ["तू", "तेरी", "तुझे", "तुम"],
            }

        item["addressed_speaker_id"] = addressee
        item["hostile_source_cues"] = cues
        item["source_vocal_intensity_dbfs"] = intensity_dbfs
        item["scene_id"] = scene_id
        if cues:
            item["segment_emotion"] = "angry/intense"
        item["pronoun_register_lock"] = dict(scene_locks)
        speaker_profile = profiles.setdefault(
            speaker,
            {
                "speaker_to_speaker_registers": {},
                "hostile_dialogue_indices": [],
                "hostile_source_cues_by_index": {},
            },
        )
        if pair_key and pair_key in scene_locks:
            speaker_profile["speaker_to_speaker_registers"][addressee] = (
                scene_locks[pair_key]
            )
        if cues:
            speaker_profile["hostile_dialogue_indices"].append(int(item["index"]))
            speaker_profile["hostile_source_cues_by_index"][str(item["index"])] = cues
    return profiles


def _assign_generated_character_names(profiles: dict[str, dict]) -> None:
    generated_index = 0
    used_names = {
        name.casefold()
        for profile in profiles.values()
        for name in _profile_names(profile)
    }
    for speaker in sorted(profiles):
        profile = profiles[speaker]
        if _profile_names(profile):
            continue
        label = _generated_character_name(generated_index)
        generated_index += 1
        while label.casefold() in used_names:
            label = _generated_character_name(generated_index)
            generated_index += 1
        used_names.add(label.casefold())
        profile["canonical_name"] = label
        profile["display_name"] = label
        profile["auto_generated_name"] = True


def _voice_style(gender: str, timbre: str) -> str:
    descriptors = {
        ("male", "deep/baritone"): "male, deep warm voice",
        ("male", "mid/neutral"): "male, grounded conversational voice",
        ("male", "bright/young"): "male, bright youthful voice",
        ("female", "deep/baritone"): "female, low warm voice",
        ("female", "mid/neutral"): "female, warm conversational voice",
        ("female", "bright/young"): "female, clear expressive voice",
    }
    return descriptors.get((gender, timbre), "natural target-language voice")


def _estimated_syllables(text: str) -> int:
    devanagari = [
        character
        for character in text
        if 0x0900 <= ord(character) <= 0x097F
        and unicodedata.category(character).startswith("L")
    ]
    if devanagari:
        consonants = sum(
            0x0915 <= ord(character) <= 0x0939
            for character in devanagari
        )
        vowel_marks = sum(
            0x093E <= ord(character) <= 0x094C
            for character in devanagari
        )
        independent_vowels = sum(
            0x0904 <= ord(character) <= 0x0914
            for character in devanagari
        )
        return max(1, consonants + vowel_marks + independent_vowels)

    arabic_vowels = sum(character in "اآأإؤويىے" for character in text)
    if arabic_vowels:
        return max(1, arabic_vowels)
    latin_words = re.findall(r"[A-Za-zÀ-ÿ]+", text.casefold())
    return max(
        1,
        sum(
            max(1, len(re.findall(r"[aeiouy]+", word)))
            for word in latin_words
        ),
    )


def _speaker_speaking_rate(
    speaker: str,
    items: list[dict],
    segments: list[dict],
) -> float | None:
    syllables = 0
    duration = 0.0
    for item in items:
        if item.get("speaker_id") != speaker:
            continue
        text = str(item.get("text", "")).strip()
        line_duration = float(item["end"]) - float(item["start"])
        if text and line_duration > 0:
            syllables += _estimated_syllables(text)
            duration += line_duration
    if duration <= 0:
        duration = sum(
            max(0.0, float(row["end"]) - float(row["start"]))
            for row in segments
            if row.get("speaker") == speaker
        )
    return round(syllables / duration, 3) if duration > 0 and syllables else None


def _gender_from_acoustics(
    f0: float | None,
    centroid: float | None,
    subtitle_text: str,
) -> str:
    if f0 is None:
        return "unknown"
    if f0 < _ACOUSTIC_GENDER_MALE_MAX_HZ:
        return "male"
    if f0 > _ACOUSTIC_GENDER_FEMALE_MIN_HZ:
        return "female"
    text = subtitle_text.casefold()
    female_cues = ("hanım", "hanim", "hatun", "kraliçe", "queen", "madam")
    male_cues = ("bey", "efendi", "ağa", "aga", "lord", "sir")
    female_score = sum(cue in text for cue in female_cues)
    male_score = sum(cue in text for cue in male_cues)
    if female_score != male_score:
        return "female" if female_score > male_score else "male"
    return "female" if centroid is not None and centroid >= 2200 else "male"


def _voice_archetype(
    gender: str,
    f0: float | None,
    centroid: float | None,
) -> str:
    if gender == "male":
        if f0 is not None and f0 < 125 and (centroid is None or centroid < 1900):
            return "male_deep_baritone"
        return "male_mid_warm"
    if gender == "female":
        if f0 is not None and f0 >= 230 or centroid is not None and centroid >= 2500:
            return "female_bright_soprano"
        return "female_warm_alto"
    return "unknown"


def _classify_timbre_bucket(
    gender: str,
    f0: float | None,
    f0_iqr: float | None,
    centroid: float | None,
) -> str:
    """3-D timbre bucket from (f0_median, f0_iqr, spectral centroid).

    Deterministic, additive profile field. ``_wide_range`` suffix marks a
    wide pitch IQR (>= 40 Hz) expressive delivery. Never raises.
    """
    try:
        if f0 is None and centroid is None:
            return "unknown"
        if gender == "female":
            base = (
                "bright_female_high"
                if (f0 is not None and f0 >= 230.0)
                or (centroid is not None and centroid >= 2500.0)
                else "warm_female_mid"
            )
        elif gender == "male":
            base = (
                "warm_male_low"
                if (f0 is not None and f0 < 125.0)
                or (centroid is not None and centroid < 1900.0)
                else "bright_male_mid"
            )
        else:
            if f0 is not None and f0 >= 220.0:
                base = "bright_female_high"
            elif f0 is not None and f0 < 160.0:
                base = "warm_male_low"
            else:
                base = "mid_neutral"
        if f0_iqr is not None and f0_iqr >= 40.0:
            return base + "_wide_range"
        return base
    except Exception:
        return "unknown"


def _acoustic_profiles(
    vocals_path: Path,
    diarization_segments: list[dict],
    speakers: list[str],
    references: dict[str, dict],
    *,
    subtitle_items: list[dict] | None = None,
) -> dict[str, dict]:
    audio, sample_rate = read_audio_cached(vocals_path)
    if sample_rate != 48_000 or audio.shape[1] not in (1, 2):
        raise RuntimeError(
            "Stage 4 requires the separated vocals.wav at 48000 Hz mono or stereo; "
            f"got {sample_rate} Hz and {audio.shape[1]} channels."
        )
    similarity_by_speaker = reference_similarity_scores(references)
    profiles = {}
    occupied_pitch_offsets: set[float] = set()
    occupied_collision_styles: set[str] = set()
    collision_styles = (
        "deep, calm, authoritative voice",
        "crisp, energetic, expressive voice",
        "warm, measured, resonant voice",
        "bright, playful, precise voice",
    )
    for speaker in speakers:
        excerpts = []
        excerpt_samples = 0
        max_samples = 30 * sample_rate
        for segment in sorted(
            (
                row
                for row in diarization_segments
                if row.get("speaker") == speaker
            ),
            key=lambda row: float(row["start"]),
        ):
            start = max(0, int(float(segment["start"]) * sample_rate))
            end = min(len(audio), int(float(segment["end"]) * sample_rate))
            if end <= start or excerpt_samples >= max_samples:
                continue
            excerpt = audio[start : min(end, start + max_samples - excerpt_samples)]
            excerpts.append(excerpt)
            excerpt_samples += len(excerpt)

        measured = (
            acoustic_voice_metrics(np.concatenate(excerpts, axis=0), sample_rate)
            if excerpts
            else {
                "median_f0_hz": None,
                "f0_iqr_hz": None,
                "median_spectral_centroid_hz": None,
                "ref_duration_s": 0.0,
            }
        )
        reference = references.get(speaker, {})
        try:
            reference_duration = float(reference.get("continuous_seconds", 0.0))
        except (TypeError, ValueError):
            reference_duration = 0.0
        has_clean_reference = (
            reference.get("instruct_only") is not True
            and isinstance(reference.get("audio"), str)
            and Path(reference["audio"]).is_file()
            and reference_duration >= 0.5
        )
        similarity = similarity_by_speaker.get(speaker, 0.0)
        needs_distinctiveness_fallback = (
            bool(reference.get("needs_synthetic_differentiation"))
            or not has_clean_reference
            or similarity > _REFERENCE_SIMILARITY_LIMIT
        )
        f0 = measured["median_f0_hz"]
        centroid = measured["median_spectral_centroid_hz"]
        f0_iqr = measured.get("f0_iqr_hz")
        subtitle_text = " ".join(
            str(item.get("text", ""))
            for item in (subtitle_items or [])
            if item.get("speaker_id") == speaker
        )
        gender = _gender_from_acoustics(f0, centroid, subtitle_text)
        if f0 is None:
            timbre = "mid/neutral"
        elif f0 < 125.0 and (centroid is None or centroid < 1900.0):
            timbre = "deep/baritone"
        elif (
            f0 >= 220.0
            or (centroid is not None and centroid >= 2500.0)
        ):
            timbre = "bright/young"
        else:
            timbre = "mid/neutral"
        archetype = _voice_archetype(gender, f0, centroid)
        timbre_bucket = _classify_timbre_bucket(gender, f0, f0_iqr, centroid)
        voice_assignment = deterministic_voice_assignment(
            speaker,
            TARGET_LANGUAGE,
            occupied_pitch_offsets=occupied_pitch_offsets,
        )
        pitch_shift = float(voice_assignment["pitch_shift_semitones"])
        if gender == "male" and f0 is not None:
            safe_positive_limit = max(-1.8, min(1.8, 12.0 * math.log2(158.0 / max(f0, 65.0))))
            pitch_shift = float(np.clip(pitch_shift, -1.8, safe_positive_limit))
        elif gender == "female" and f0 is not None:
            safe_negative_limit = max(-1.8, 12.0 * math.log2(175.0 / max(f0, 175.0)))
            pitch_shift = float(np.clip(pitch_shift, safe_negative_limit, 1.8))
        pitch_shift = float(np.clip(pitch_shift, -1.8, 1.8))
        voice_assignment["pitch_shift_semitones"] = pitch_shift
        occupied_pitch_offsets.add(
            pitch_shift
        )
        style_prompt = ""
        if needs_distinctiveness_fallback:
            style_start = int(voice_assignment["tts_seed"]) % len(collision_styles)
            style_prompt = next(
                (
                    collision_styles[(style_start + offset) % len(collision_styles)]
                    for offset in range(len(collision_styles))
                    if collision_styles[(style_start + offset) % len(collision_styles)]
                    not in occupied_collision_styles
                ),
                (
                    collision_styles[style_start]
                    + f", distinct cadence variant {len(occupied_collision_styles) + 1}"
                ),
            )
            occupied_collision_styles.add(style_prompt)
        profiles[speaker] = {
            "detected_gender": gender,
            "median_f0_hz": f0,
            "f0_iqr_hz": f0_iqr,
            "median_spectral_centroid_hz": centroid,
            "timbre_bucket": timbre_bucket,
            "speaking_rate_sps": _speaker_speaking_rate(
                speaker,
                subtitle_items or [],
                diarization_segments,
            ),
            "ref_duration_s": round(reference_duration, 3),
            "reference_similarity_max": round(similarity, 4),
            "has_clean_reference": has_clean_reference,
            "voice_distinctiveness_fallback": needs_distinctiveness_fallback,
            "needs_synthetic_differentiation": needs_distinctiveness_fallback,
            "voice_timbre": timbre,
            "vocal_archetype": archetype,
            "style_prompt": style_prompt or _voice_style(gender, timbre),
            "acoustic_voice_style": _voice_style(gender, timbre),
            "voice_strategy": (
                "native_tts+speaker_seed+pitch_shift"
                if needs_distinctiveness_fallback
                else "native_tts+speaker_seed"
            ),
            **voice_assignment,
        }
        # Round-16 engine 2 (additive, gated): clone-drift reference
        # embedding (24-band log-mel centroid vector) so Stage 6 can score
        # every synthesized take against this speaker's episode voice.
        try:
            from config import ENABLE_CLONE_DRIFT_GUARD as _tr16_drift_on
            if _tr16_drift_on and excerpts:
                from stage2_9_cinematic_finish import (
                    clone_reference_embedding as _tr16_ref_emb_fn,
                )
                _tr16_ref_emb = _tr16_ref_emb_fn(
                    np.concatenate(excerpts, axis=0), sample_rate
                )
                if _tr16_ref_emb:
                    profiles[speaker]["clone_ref_embedding"] = _tr16_ref_emb
        except Exception as _tr16_exc:
            try:
                audio_realism.warn(
                    f"Round-16 clone reference embedding failed for {speaker} "
                    f"({type(_tr16_exc).__name__}: {_tr16_exc}); drift guard "
                    "will treat takes as unverified."
                )
            except Exception:
                pass
        # Round-17 engines 4 & 8 (additive, gated): gravity archetype
        # (age/authority resonance class from F0 median + formant
        # dispersion) and crest factor (peak - RMS dB) so Stage 8 can apply
        # character gravity EQ and per-speaker adaptive compression.
        try:
            from config import (
                ENABLE_CHARACTER_GRAVITY_EQ as _tr17_grav_on,
                ENABLE_ADAPTIVE_SPEAKER_DYNAMICS as _tr17_dyn_on,
            )
            if (_tr17_grav_on or _tr17_dyn_on) and excerpts:
                from stage2_9_actor_realism import (
                    classify_gravity as _tr17_grav_fn,
                    formant_dispersion as _tr17_disp_fn,
                    measure_crest_factor as _tr17_crest_fn,
                )
                _tr17_src = np.concatenate(excerpts, axis=0)
                if _tr17_grav_on:
                    _tr17_disp = _tr17_disp_fn(_tr17_src, sample_rate)
                    profiles[speaker]["gravity_archetype"] = _tr17_grav_fn(
                        f0, centroid, _tr17_disp
                    )
                    profiles[speaker]["gravity_formant_dispersion_hz"] = _tr17_disp
                if _tr17_dyn_on:
                    profiles[speaker]["crest_factor_db"] = _tr17_crest_fn(
                        _tr17_src, sample_rate
                    )
        except Exception as _tr17_exc:
            try:
                audio_realism.warn(
                    f"Round-17 gravity/dynamics profiling failed for {speaker} "
                    f"({type(_tr17_exc).__name__}: {_tr17_exc}); default class."
                )
            except Exception:
                pass
        # Round-20 engine 2 (additive, gated): per-speaker formant brightness
        # baseline R_src = E(1500-4000 Hz) / E(100-450 Hz) in dB, measured on
        # the clean reference excerpts (Stage 8 compares cloned TTS lines
        # against this baseline and applies the clamped 1600 Hz shelf).
        try:
            from config import ENABLE_FORMANT_BRIGHTNESS_GUARD as _tr20_bright_on
            if _tr20_bright_on:
                from broadcast_polish_realism import (
                    measure_brightness_baseline as _tr20_bright_fn,
                )
                _tr20_rsrc = _tr20_bright_fn(excerpts, sample_rate)
                if _tr20_rsrc is not None and speaker in profiles:
                    profiles[speaker]["brightness_baseline_db"] = round(
                        float(_tr20_rsrc), 3
                    )
        except Exception as _tr20_br_exc:
            try:
                audio_realism.warn(
                    f"Round-20 brightness baseline failed for {speaker} "
                    f"({type(_tr20_br_exc).__name__}: {_tr20_br_exc}); speaker "
                    "keeps no R_src baseline."
                )
            except Exception:
                pass
    return profiles



def _log_profile_samples(profiles: dict[str, dict]) -> None:
    try:
        smoke = (
            os.environ.get("AHSAN_TTS_DRY_RUN", "0").strip().lower() in {"1", "true", "yes", "on"}
            or os.environ.get("AHSAN_RUN_MODE", "0").strip() == "3"
            or os.environ.get("AHSAN_DEBUG", "").strip().lower() in {"1", "true", "yes", "on", "debug"}
        )
        if not smoke:
            return
        for speaker, profile in list((profiles or {}).items())[:5]:
            if not isinstance(profile, dict):
                continue
            print(
                f"Stage 4 sample {speaker}: role={profile.get('role', 'unknown')} "
                f"tone={profile.get('delivery_tone', 'unknown')} "
                f"energy={profile.get('delivery_energy', 'unknown')} "
                f"voice={profile.get('maya2_voice', profile.get('voice_name', 'Ahana'))} "
                f"gender={profile.get('gender_presentation', 'unknown')}",
                flush=True,
            )
    except Exception:
        pass


def _log_voice_assignments(profiles: dict[str, dict]) -> None:
    """Print the assignment table, including the locked named voice."""
    try:
        headings = (
            "speaker_id", "character", "gender", "maya2_voice", "archetype",
            "ref_sec", "pitch_shift", "style_prompt",
        )
        rows = []
        for speaker, raw_profile in sorted((profiles or {}).items(), key=lambda row: str(row[0])):
            profile = raw_profile if isinstance(raw_profile, dict) else {}
            rows.append((
                str(speaker),
                str(profile.get("canonical_name", "unknown")),
                str(profile.get("gender_presentation", profile.get("detected_gender", "unknown"))),
                str(profile.get("maya2_voice", "Ahana")),
                str(profile.get("vocal_archetype", "unknown")),
                f"{float(profile.get('ref_duration_s', 0.0) or 0.0):.2f}",
                f"{float(profile.get('pitch_shift_semitones', 0.0) or 0.0):+.1f}",
                str(profile.get("style_prompt", "")),
            ))
        print("Episode Character Voice Assignment Table", flush=True)
        print(" | ".join(headings), flush=True)
        print("-+-".join("-" * len(value) for value in headings), flush=True)
        for row in rows:
            print(" | ".join(row), flush=True)
        if not rows:
            print("(no diarized speakers; safe spk1 fallback applies)", flush=True)
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Could not print voice assignment table: {type(exc).__name__}: {exc}")



def _character_identity_key(speaker: object, profile: object) -> str:
    """Stable per-character key for voice/seed locking (never per-label)."""
    try:
        identity = audio_realism._profile_identity(profile) if isinstance(profile, dict) else ""
    except Exception:
        identity = ""
    if identity:
        return identity
    return f"speaker:{str(speaker or 'spk1')}"


def _unify_character_voice_parameters(profiles: dict, speakers: list) -> None:
    """One seed/pitch per character identity across the whole episode.

    Diarization may split one character into several speaker labels; every
    label of the same character must keep the same tts_seed and pitch shift
    so the character sounds identical on every line. Distinct characters
    keep distinct seed/pitch pairs (assigned in first-appearance order,
    pitch collisions between different characters are re-rolled).
    """
    if not isinstance(profiles, dict) or not speakers:
        return
    groups: dict[str, dict] = {}
    order: list[str] = []
    for speaker in speakers:
        profile = profiles.get(speaker)
        if not isinstance(profile, dict):
            continue
        identity = _character_identity_key(speaker, profile)
        profile["episode_character_key"] = identity
        if identity not in groups:
            groups[identity] = {"seed": None, "pitch": None}
            order.append(identity)
        slot = groups[identity]
        if slot["seed"] is None and profile.get("tts_seed") is not None:
            try:
                slot["seed"] = int(profile.get("tts_seed"))
            except Exception:
                pass
        if slot["pitch"] is None and profile.get("pitch_shift_semitones") is not None:
            try:
                _pitch = float(profile.get("pitch_shift_semitones"))
                if math.isfinite(_pitch):
                    slot["pitch"] = _pitch
            except Exception:
                pass
    occupied_pitches: set[float] = set()
    for identity in order:
        slot = groups[identity]
        if slot["seed"] is None or slot["pitch"] is None or slot["pitch"] in occupied_pitches:
            assigned = deterministic_voice_assignment(
                identity, TARGET_LANGUAGE, occupied_pitch_offsets=occupied_pitches
            )
            if slot["seed"] is None:
                slot["seed"] = int(assigned["tts_seed"])
            if slot["pitch"] is None or slot["pitch"] in occupied_pitches:
                slot["pitch"] = float(assigned["pitch_shift_semitones"])
        occupied_pitches.add(float(slot["pitch"]))
    for speaker in speakers:
        profile = profiles.get(speaker)
        if not isinstance(profile, dict):
            continue
        slot = groups.get(str(profile.get("episode_character_key") or ""))
        if not slot:
            continue
        profile["tts_seed"] = int(slot["seed"])
        profile["pitch_shift_semitones"] = float(slot["pitch"])

def run(
    items: list[dict],
    *,
    vocals_path: Path | None = None,
    references: dict[str, dict] | None = None,
    diarization_segments: list[dict] | None = None,
) -> dict[str, dict]:
    stage_dir = STAGE_DIRS["profile"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_path = stage_dir / "character_bible.json"
    try:
        interaction_profiles = _annotate_scene_registers(items)
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Scene-register profiling failed; using empty context: {type(exc).__name__}: {exc}")
        interaction_profiles = {}
    try:
        speakers = sorted({
            str(item.get("speaker_id") or "spk1")
            for item in items
            if isinstance(item, dict)
        }) or ["spk1"]
    except Exception:
        speakers = ["spk1"]
    try:
        acoustic = (
            _acoustic_profiles(
                vocals_path,
                diarization_segments or [],
                speakers,
                references or {},
                subtitle_items=items,
            )
            if vocals_path is not None
            else {}
        )
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Acoustic profiling failed; using neutral profiles: {type(exc).__name__}: {exc}")
        acoustic = {}
    from llm_utils import generate, load_model

    try:
        tokenizer, model = load_model(PROFILE_MODEL, device_map="balanced")
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(
            "Character-profile model could not load; using neutral episode profiles: "
            f"{type(exc).__name__}: {exc}"
        )
        tokenizer, model = None, None
    device_map = getattr(model, "hf_device_map", {}) if model is not None else {}
    assigned = set()
    for device in (device_map or {}).values():
        if isinstance(device, int):
            assigned.add(device)
        elif isinstance(device, str) and device.startswith("cuda:"):
            assigned.add(int(device.split(":", 1)[1]))
    if not {0, 1}.issubset(assigned):
        print(
            "WARNING: Character-profile model is not sharded across both GPUs "
            f"(device map: {device_map}); continuing with the available placement.",
            flush=True,
        )
    profiles = {}
    try:
        for speaker in tqdm(
            speakers,
            desc="Profiling characters",
            unit="speaker",
            position=1,
            leave=False,
        ):
            try:
                speaker_items = [item for item in items if item["speaker_id"] == speaker]
                if model is None or tokenizer is None:
                    raise RuntimeError("character profiling model is unavailable")
                lines = [
                    f'{item["start"]:.2f}-{item["end"]:.2f}s: {item["text"]}'
                    for item in speaker_items
                ]
                if not lines:
                    print(
                        f"WARNING: No subtitle evidence for {speaker}; using a neutral profile.",
                        flush=True,
                    )
                    profiles[speaker] = _normalize_profile(
                        {
                            "canonical_name": "unknown",
                            "display_name": "unknown",
                            "gender_presentation": "unknown",
                            "voice_style": "natural conversational voice",
                            "emotional_range": "neutral",
                            "confidence": 0.0,
                        }
                    )
                    continue
                evidence_profiles = []
                chunk_size = 32
                chunk_offsets = range(0, len(speaker_items), chunk_size)
                for offset in tqdm(
                    chunk_offsets,
                    total=(len(speaker_items) + chunk_size - 1) // chunk_size,
                    desc=f"{speaker} evidence",
                    unit="chunk",
                    position=2,
                    leave=False,
                ):
                    chunk = speaker_items[offset : offset + chunk_size]
                    evidence = [
                        _format_speaker_evidence(item, items, speaker)
                        for item in chunk
                    ]
                    prompt = (
                        "Infer a cautious dubbing profile for the TARGET speaker from the ordered dialogue only. "
                        "Use previous/next speakers only to resolve whom the TARGET addresses or refers to; "
                        "never assign the name of a person merely mentioned by the TARGET. Attribute a character "
                        "name only when the TARGET self-identifies or the surrounding dialogue clearly addresses "
                        "the TARGET by that name. Keep canonical_name and display_name as 'unknown' when uncertain; "
                        "do not invent aliases, gender, age, or plot facts. Do not confuse a character with an actor. "
                        "Describe voice_style and emotional_range only as dialogue-based performance guidance; "
                        "do not claim acoustic traits such as measured pitch, accent, or timbre. "
                        "Set gender_presentation to exactly male, female, nonbinary, or unknown, and confidence to "
                        "a number from 0.0 to 1.0 reflecting confidence in the character identity. Preserve name "
                        "spellings from the evidence. Return JSON only with keys: canonical_name, display_name, "
                        "aliases, gender_presentation, age_range, voice_style, personality, relationships, "
                        "formality, emotional_range, confidence.\n\n"
                        f"Speaker ID: {speaker}\nEvidence chunk {offset // chunk_size + 1}:\n"
                        + "\n".join(evidence)
                    )
                    try:
                        generated = generate(
                            tokenizer,
                            model,
                            [
                                {
                                    "role": "system",
                                    "content": "You are a careful dubbing script analyst. Never add unsupported facts.",
                                },
                                {"role": "user", "content": prompt},
                            ],
                            max_new_tokens=384,
                        )
                        evidence_profiles.append(_extract_json(generated))
                    except Exception as exc:
                        print(
                            f"WARNING: Character profiling failed for {speaker}; "
                            f"using a neutral profile ({type(exc).__name__}: {exc}).",
                            flush=True,
                        )
                        evidence_profiles.clear()
                        break
                if not evidence_profiles:
                    profile = _normalize_profile(
                        {
                            "canonical_name": "unknown",
                            "display_name": "unknown",
                            "gender_presentation": "unknown",
                            "voice_style": "natural conversational voice",
                            "emotional_range": "neutral",
                            "confidence": 0.0,
                        }
                    )
                elif len(evidence_profiles) == 1:
                    profile = evidence_profiles[0]
                else:
                    prompt = (
                        "Merge these evidence-based profiles for one diarized speaker. Keep a character name "
                        "only when the evidence consistently supports it; conflicting names or weak evidence mean "
                        "canonical_name='unknown', aliases=[], and low confidence. Do not invent character facts. "
                        "Set gender_presentation to male, female, nonbinary, or unknown and confidence to a number "
                        "from 0.0 to 1.0. Return JSON only.\n\n"
                        f"Speaker ID: {speaker}\n"
                        + json.dumps(evidence_profiles, ensure_ascii=False)
                    )
                    try:
                        profile = _extract_json(
                            generate(
                                tokenizer,
                                model,
                                [
                                    {
                                        "role": "system",
                                        "content": "You consolidate dubbing notes without inventing character facts.",
                                    },
                                    {"role": "user", "content": prompt},
                                ],
                                max_new_tokens=512,
                            )
                        )
                    except Exception as exc:
                        print(
                            f"WARNING: Profile consolidation failed for {speaker}; "
                            "using its first valid evidence profile "
                            f"({type(exc).__name__}: {exc}).",
                            flush=True,
                        )
                        profile = evidence_profiles[0]
                profile = _normalize_profile(profile)
                profile.update(interaction_profiles.get(speaker, {}))
                if speaker in acoustic:
                    profile.update(acoustic[speaker])
                    detected_gender = acoustic[speaker]["detected_gender"]
                    if detected_gender in {"male", "female"}:
                        profile["gender_presentation"] = detected_gender
                    profile["voice_style"] = acoustic[speaker]["acoustic_voice_style"]
                profile["evidence_lines_used"] = len(speaker_items)
                profile["total_subtitle_lines"] = len(lines)
                profiles[speaker] = profile
                print(f"Profiled {speaker} from {len(speaker_items)} dialogue lines.", flush=True)
            except Exception as exc:
                audio_realism.bump("profile_fallbacks")
                audio_realism.warn(
                    f"Character profiling failed for {speaker}; using a neutral profile: "
                    f"{type(exc).__name__}: {exc}"
                )
                profiles[speaker] = _normalize_profile(
                    {
                        "canonical_name": "unknown",
                        "display_name": "unknown",
                        "gender_presentation": "unknown",
                        "voice_style": "natural conversational voice",
                        "emotional_range": "neutral",
                        "confidence": 0.0,
                    }
                )
    finally:
        try:
            del model
            del tokenizer
        except Exception:
            pass
        try:
            release_vram()
        except Exception as exc:
            audio_realism.warn(f"Stage 4 VRAM cleanup skipped: {type(exc).__name__}: {exc}")

    for speaker in speakers:
        try:
            if speaker not in profiles or not isinstance(profiles[speaker], dict):
                raise KeyError(speaker)
            profiles[speaker] = _normalize_profile(profiles[speaker])
        except Exception as exc:
            audio_realism.bump("profile_fallbacks")
            audio_realism.warn(f"Filling missing profile for {speaker}: {type(exc).__name__}: {exc}")
            profiles[speaker] = _normalize_profile({})
    try:
        _assign_generated_character_names(profiles)
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Generated character-name assignment skipped: {type(exc).__name__}: {exc}")

    # Persist one episode-level, collision-checked named-voice map.
    try:
        run_root = STAGE_DIRS["profile"].parent
        audio_realism.configure(
            run_root,
            run_id=os.environ.get("AHSAN_RUN_ID", ""),
            language=TARGET_LANGUAGE,
            default_voice=os.environ.get("AHSAN_MAYA2_VOICE", ""),
        )
        audio_realism.configure_run(
            voice_cloning=False,
            smoke_or_dry_run=(
                os.environ.get("AHSAN_TTS_DRY_RUN", "0").strip().lower()
                in {"1", "true", "yes", "on"}
                or os.environ.get("AHSAN_RUN_MODE", "0").strip() == "3"
            ),
            max_stretch=float(os.environ.get("AHSAN_MAX_TTS_STRETCH", "1.20") or 1.20),
            min_stretch=float(os.environ.get("AHSAN_MIN_TTS_STRETCH", "0.95") or 0.95),
        )
        try:
            raw_overrides = json.loads(os.environ.get("AHSAN_MAYA2_VOICE_OVERRIDES", "{}") or "{}")
            voice_overrides = raw_overrides if isinstance(raw_overrides, dict) else {}
        except Exception:
            voice_overrides = {}
        for speaker in speakers:
            profile = profiles.get(speaker) if isinstance(profiles.get(speaker), dict) else {}
            voice = audio_realism.voice_for_speaker(
                speaker,
                profile,
                overrides=voice_overrides,
                default_voice=os.environ.get("AHSAN_MAYA2_VOICE", ""),
                language=TARGET_LANGUAGE,
                auto_cast=True,
            )
            profile["maya2_voice"] = voice
            profile["voice_name"] = voice
            profile["episode_voice_lock"] = True
            profile["voice_cloning"] = False
            profile["voice_assignment_source"] = "episode_level_named_voice_map"
            profiles[speaker] = profile
        write_json(stage_dir / "episode_voice_map.json", audio_realism.voice_map_snapshot())
        audio_realism.write_report(run_root / "audio_realism_diagnostics.json")
    except Exception as exc:
        audio_realism.bump("profile_fallbacks")
        audio_realism.warn(f"Episode voice-map persistence failed: {type(exc).__name__}: {exc}")
        for speaker in speakers:
            profiles.setdefault(speaker, {})["maya2_voice"] = (
                "Ahana" if TARGET_LANGUAGE == "hi" else ""
            )
    try:
        _unify_character_voice_parameters(profiles, speakers)
    except Exception as exc:
        audio_realism.warn(f"Per-character seed/pitch unification skipped: {type(exc).__name__}: {exc}")
    _log_voice_assignments(profiles)
    _log_profile_samples(profiles)
    # Round-12 post-production hooks (additive, gated): series-voice vault
    # preload (cosine >= 0.72 before assigning new voices) + vocal-effort
    # spectral-tilt map for Stage 8's matched EQ shaping.
    if ENABLE_SERIES_CONTINUITY_VAULT or ENABLE_VOCAL_EFFORT_EQ:
        try:
            if ENABLE_SERIES_CONTINUITY_VAULT:
                from theatrical_postprod import (
                    preload_series_voice_locks as _tr12_preload,
                )

                _tr12_locks = _tr12_preload(profiles, None)
                if _tr12_locks.get("matched"):
                    print(
                        f"[series-vault] applied "
                        f"{len(_tr12_locks['matched'])} cross-episode voice "
                        "lock(s) before Stage 4 exit.",
                        flush=True,
                    )
                try:
                    from config import (
                        ENABLE_STRICT_VAULT_EMBEDDING_LOCK as _tr18_sv_on,
                    )

                    if _tr18_sv_on:
                        from theatrical_postprod import (
                            persist_series_traits as _tr18_traits,
                        )

                        _tr18_trait_status = _tr18_traits(profiles)
                        if _tr18_trait_status.get("written"):
                            print(
                                "[series-vault] strict embedding lock: "
                                "gender/gravity trait snapshot refreshed "
                                "(cosine >= 0.75 + 15% runner-up margin + "
                                "archetype agreement).",
                                flush=True,
                            )
                except Exception as _tr18_trait_exc:
                    audio_realism.warn(
                        "Round-18 strict vault trait snapshot failed "
                        f"({_tr18_trait_exc.__class__.__name__}: "
                        f"{_tr18_trait_exc})."
                    )
            if ENABLE_VOCAL_EFFORT_EQ and vocals_path is not None and Path(vocals_path).is_file():
                from theatrical_postprod import (
                    classify_vocal_effort as _tr12_effort,
                    spectral_tilt_db as _tr12_tilt,
                )

                _tr12_audio, _tr12_rate = read_audio_cached(Path(vocals_path))
                _tr12_rate = int(_tr12_rate) or 48000
                _tr12_flat = None
                try:
                    import numpy as _np12

                    _tr12_flat = _np12.asarray(_tr12_audio, dtype=_np12.float32)
                    if _tr12_flat.ndim > 1:
                        _tr12_flat = _tr12_flat.mean(axis=1)
                except Exception:
                    _tr12_flat = None
                if _tr12_flat is not None:
                    _tr12_rows = []
                    _tr12_by_speaker: dict = {}
                    for _row in (diarization_segments or []):
                        if not isinstance(_row, dict):
                            continue
                        try:
                            _s0 = max(0, int(float(_row["start"]) * _tr12_rate))
                            _s1 = min(
                                _tr12_flat.size, int(float(_row["end"]) * _tr12_rate)
                            )
                        except (KeyError, TypeError, ValueError):
                            continue
                        if _s1 - _s0 < 512:
                            continue
                        _tilt = _tr12_tilt(_tr12_flat[_s0:_s1], _tr12_rate)
                        _spk = str(_row.get("speaker") or "spk1")
                        _tr12_by_speaker.setdefault(_spk, []).append(_tilt)
                        _tr12_rows.append(
                            {
                                "start": float(_row["start"]),
                                "end": float(_row["end"]),
                                "speaker": _spk,
                                "tilt_db": _tilt,
                            }
                        )
                    import statistics as _stat12

                    _tr12_baseline = {
                        spk: float(_stat12.median(values))
                        for spk, values in _tr12_by_speaker.items()
                        if values
                    }
                    for _row in _tr12_rows:
                        _row["effort"] = _tr12_effort(
                            _row["tilt_db"],
                            _tr12_baseline.get(_row["speaker"], _row["tilt_db"]),
                        )
                    write_json(stage_dir / "vocal_effort_map.json", _tr12_rows)
        except Exception as exc:
            print(
                f"WARNING: theatrical stage4 R12 hook failed "
                f"({type(exc).__name__}: {exc}); continuing with "
                "pre-Round-12 behaviour.",
                flush=True,
            )
    # Round-13 perceptual realism hooks (additive, gated): emotional-arc
    # tension curve (Stage 4 -> 5 -> 6 continuity) + source-actor formant map
    # for the named-voice cloning fallback anchor.
    try:
        from config import (
            ENABLE_EMOTIONAL_ARC_MEMORY as _tr13_arc_on,
            ENABLE_FORMANT_ANCHORING as _tr13_formant_on,
        )
        from perceptual_realism import (
            compute_scene_tension_curve,
            estimate_formants as _tr13_estimate_formants,
        )
        _tr13_audio = None
        _tr13_rate = 0
        if vocals_path is not None and Path(vocals_path).is_file():
            try:
                _tr13_audio, _tr13_rate = read_audio_cached(Path(vocals_path))
                _tr13_rate = int(_tr13_rate) or 48000
            except Exception:
                _tr13_audio, _tr13_rate = None, 0
        if _tr13_arc_on:
            try:
                _tr13_curve = compute_scene_tension_curve(
                    items, _tr13_audio, _tr13_rate or 48000
                )
                if _tr13_curve:
                    write_json(stage_dir / "scene_tension_curve.json", _tr13_curve)
            except Exception as exc:
                print(
                    f"WARNING: Round-13 scene tension curve failed "
                    f"({type(exc).__name__}: {exc}); Stage 5/6 run without it.",
                    flush=True,
                )
        if _tr13_formant_on and _tr13_audio is not None and _tr13_rate > 0:
            try:
                _tr13_sorted = sorted(
                    items, key=lambda it: float(it.get("start", 0.0) or 0.0)
                )
                _tr13_map = {}
                for _spk in sorted(
                    {str(it.get("speaker_id") or "spk1") for it in _tr13_sorted}
                ):
                    _spk_segs = [
                        it for it in _tr13_sorted
                        if str(it.get("speaker_id") or "spk1") == _spk
                    ]
                    _pieces = []
                    _collected = 0
                    for it in _spk_segs:
                        try:
                            _a0 = max(0, int(float(it.get("start", 0.0)) * _tr13_rate))
                            _a1 = min(
                                _tr13_audio.shape[0],
                                int(float(it.get("end", 0.0)) * _tr13_rate),
                            )
                        except (TypeError, ValueError):
                            continue
                        if _a1 - _a0 < 2048:
                            continue
                        _seg = _tr13_audio[_a0:_a1]
                        if _seg.ndim > 1:
                            _seg = _seg.mean(axis=1)
                        _pieces.append(_seg)
                        _collected += _seg.size
                        if _collected >= _tr13_rate * 12:
                            break
                    if not _pieces:
                        continue
                    import numpy as _tr13_np
                    _tr13_spk = _tr13_np.concatenate(_pieces)
                    _tr13_map[_spk] = _tr13_estimate_formants(
                        _tr13_spk, _tr13_rate
                    )
                if _tr13_map:
                    write_json(stage_dir / "formant_map.json", _tr13_map)
            except Exception as exc:
                print(
                    f"WARNING: Round-13 formant map failed "
                    f"({type(exc).__name__}: {exc}); cloning fallback keeps "
                    "the pre-Round-13 timbre.",
                    flush=True,
                )
    except Exception as exc:
        print(
            f"WARNING: Round-13 stage4 hook failed "
            f"({type(exc).__name__}: {exc}); continuing with pre-Round-13 "
            "behaviour.",
            flush=True,
        )
    # Round-14 acoustic mastery hooks (additive, gated): source mic-proximity
    # warmth (120-320 vs 500-1500 Hz) for Stage 8 shelf matching + phrase-
    # ending cadence classification (interrogative vs declarative) for the
    # Stage 6 intonation polish.
    try:
        from config import (
            ENABLE_MIC_PROXIMITY_MATCHING as _tr14_prox_on,
            ENABLE_CADENCE_INTONATION_POLISH as _tr14_cad_on,
        )
        if _tr14_prox_on or _tr14_cad_on:
            _tr14_audio = None
            _tr14_rate = 0
            if vocals_path is not None and Path(vocals_path).is_file():
                try:
                    _tr14_audio, _tr14_rate = read_audio_cached(Path(vocals_path))
                    _tr14_rate = int(_tr14_rate) or 48000
                except Exception:
                    _tr14_audio, _tr14_rate = None, 0
        if _tr14_prox_on and _tr14_audio is not None and _tr14_rate > 0:
            try:
                import statistics as _tr14_stats
                from acoustic_mastery import (
                    measure_mic_proximity as _tr14_prox,
                    proximity_shelf_gain_db as _tr14_shelf,
                )
                _tr14_map = {"per_speaker": {}}
                _tr14_ratios = []
                _tr14_sorted = sorted(
                    items, key=lambda it: float(it.get("start", 0.0) or 0.0)
                )
                for _spk in sorted(
                    {str(it.get("speaker_id") or "spk1") for it in _tr14_sorted}
                ):
                    _pieces = []
                    _collected = 0
                    for it in _tr14_sorted:
                        if str(it.get("speaker_id") or "spk1") != _spk:
                            continue
                        try:
                            _a0 = max(
                                0, int(float(it.get("start", 0.0)) * _tr14_rate)
                            )
                            _a1 = min(
                                _tr14_audio.shape[0],
                                int(float(it.get("end", 0.0)) * _tr14_rate),
                            )
                        except (TypeError, ValueError):
                            continue
                        if _a1 - _a0 < 2048:
                            continue
                        _seg = _tr14_audio[_a0:_a1]
                        if getattr(_seg, "ndim", 1) > 1:
                            _seg = _seg.mean(axis=1)
                        _pieces.append(_seg)
                        _collected += _seg.size
                        if _collected >= _tr14_rate * 10:
                            break
                    if not _pieces:
                        continue
                    import numpy as _tr14_np
                    _res = _tr14_prox(
                        _tr14_np.concatenate(_pieces), _tr14_rate
                    )
                    if _res.get("valid"):
                        _tr14_map["per_speaker"][_spk] = _res
                        _tr14_ratios.append(_res["low_mid_ratio_db"])
                if _tr14_ratios:
                    _tr14_global = float(_tr14_stats.median(_tr14_ratios))
                    _tr14_map["global_low_mid_ratio_db"] = round(
                        _tr14_global, 3
                    )
                    _tr14_map["global_shelf_gain_db"] = _tr14_shelf(
                        _tr14_global
                    )
                    write_json(stage_dir / "mic_proximity_map.json", _tr14_map)
            except Exception as exc:
                print(
                    f"WARNING: Round-14 mic-proximity measurement failed "
                    f"({type(exc).__name__}: {exc}); Stage 8 keeps the "
                    "pre-Round-14 flat response.",
                    flush=True,
                )
        if _tr14_cad_on and _tr14_audio is not None and _tr14_rate > 0:
            try:
                from acoustic_mastery import classify_line_ending as _tr14_ending
                _tr14_cad = {}
                for it in items:
                    try:
                        _a0 = max(
                            0, int(float(it.get("start", 0.0)) * _tr14_rate)
                        )
                        _a1 = min(
                            _tr14_audio.shape[0],
                            int(float(it.get("end", 0.0)) * _tr14_rate),
                        )
                    except (TypeError, ValueError):
                        continue
                    if _a1 - _a0 < 2048:
                        continue
                    _seg = _tr14_audio[_a0:_a1]
                    _res = _tr14_ending(
                        str(it.get("text") or it.get("translation") or ""),
                        _seg,
                        _tr14_rate,
                    )
                    try:
                        _tr14_cad[str(int(it.get("index", -1)))] = _res
                    except (TypeError, ValueError):
                        continue
                if _tr14_cad:
                    write_json(stage_dir / "cadence_endings.json", _tr14_cad)
            except Exception as exc:
                print(
                    f"WARNING: Round-14 cadence classification failed "
                    f"({type(exc).__name__}: {exc}); Stage 6 keeps the "
                    "pre-Round-14 ending handling.",
                    flush=True,
                )
    except Exception as exc:
        print(
            f"WARNING: Round-14 stage4 hook failed "
            f"({type(exc).__name__}: {exc}); continuing with pre-Round-14 "
            "behaviour.",
            flush=True,
        )
    # Round-15 engines 4 + 5 + 7 (additive, gated): occluded-source
    # detection (helmet/mask/door), composite emotion detection (tearful
    # 5-9 Hz F0 tremor / speaking-laugh 4-7 Hz AM) and rivalry co-scene
    # pitch contrast for named-voice fallbacks.  Any failure keeps the exact
    # pre-Round-15 behaviour.
    try:
        from config import (
            ENABLE_OCCLUSION_ACOUSTIC_FILTER as _tr15_occ_on,
            ENABLE_MIXED_EMOTION_CONDITIONING as _tr15_me_on,
            ENABLE_RIVAL_VOICE_CONTRAST as _tr15_rival_on,
        )
        _tr15_audio = None
        _tr15_rate = 0
        if (_tr15_occ_on or _tr15_me_on) and vocals_path is not None and Path(vocals_path).is_file():
            try:
                _tr15_audio, _tr15_rate = read_audio_cached(Path(vocals_path))
                _tr15_rate = int(_tr15_rate) or 48000
            except Exception:
                _tr15_audio, _tr15_rate = None, 0
        if _tr15_occ_on and _tr15_audio is not None and _tr15_rate > 0:
            try:
                from stage2_9_theatrical_plus import (
                    _band_energy_db as _tr15_hf,
                    detect_occlusion as _tr15_occ,
                )
                _tr15_hf_base = {}
                for _it in items:
                    try:
                        _a0 = max(0, int(float(_it.get("start", 0.0)) * _tr15_rate))
                        _a1 = min(
                            _tr15_audio.shape[0],
                            int(float(_it.get("end", 0.0)) * _tr15_rate),
                        )
                    except (TypeError, ValueError):
                        continue
                    if _a1 - _a0 < int(0.25 * _tr15_rate):
                        continue
                    _spk = str(_it.get("speaker_id") or "spk1")
                    _hf = _tr15_hf(
                        _tr15_audio[_a0:_a1], _tr15_rate, 3500.0,
                        min(_tr15_rate * 0.45, 16000.0),
                    )
                    _tr15_hf_base.setdefault(_spk, []).append(_hf)
                _tr15_hf_med = {
                    s: float(sorted(v)[len(v) // 2])
                    for s, v in _tr15_hf_base.items()
                    if v
                }
                _tr15_occ_map = {}
                for _it in items:
                    try:
                        _idx = str(int(_it.get("index", -1)))
                        _a0 = max(0, int(float(_it.get("start", 0.0)) * _tr15_rate))
                        _a1 = min(
                            _tr15_audio.shape[0],
                            int(float(_it.get("end", 0.0)) * _tr15_rate),
                        )
                    except (TypeError, ValueError):
                        continue
                    if _a1 - _a0 < int(0.25 * _tr15_rate):
                        continue
                    _spk = str(_it.get("speaker_id") or "spk1")
                    _base = _tr15_hf_med.get(_spk)
                    if _base is None:
                        continue
                    _res = _tr15_occ(
                        _tr15_audio[_a0:_a1], _tr15_rate, _base
                    )
                    _tr15_occ_map[_idx] = {
                        "start": float(_it.get("start", 0.0) or 0.0),
                        "end": float(_it.get("end", 0.0) or 0.0),
                        "speaker_id": _spk,
                        "occluded": bool(_res.get("occluded")),
                        "drop_db": float(_res.get("drop_db", 0.0) or 0.0),
                    }
                write_json(stage_dir / "occlusion_map.json", _tr15_occ_map)
                _n_occ = sum(1 for r in _tr15_occ_map.values() if r["occluded"])
                print(
                    f"Round-15 occlusion map: {_n_occ}/{len(_tr15_occ_map)} "
                    "line(s) muffled.",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"WARNING: Round-15 occlusion detection failed "
                    f"({type(exc).__name__}: {exc}); Stage 8 applies no "
                    "occlusion match.",
                    flush=True,
                )
        if _tr15_me_on and _tr15_audio is not None and _tr15_rate > 0:
            try:
                from stage2_9_theatrical_plus import (
                    detect_mixed_emotion as _tr15_emotion,
                )
                _tr15_em_map = {}
                for _it in items:
                    try:
                        _idx = str(int(_it.get("index", -1)))
                        _a0 = max(0, int(float(_it.get("start", 0.0)) * _tr15_rate))
                        _a1 = min(
                            _tr15_audio.shape[0],
                            int(float(_it.get("end", 0.0)) * _tr15_rate),
                        )
                    except (TypeError, ValueError):
                        continue
                    if _a1 - _a0 < int(0.4 * _tr15_rate):
                        continue
                    _res = _tr15_emotion(
                        _tr15_audio[_a0:_a1], _tr15_rate
                    )
                    if _res.get("tearful_plea") or _res.get("speaking_laugh"):
                        _tr15_em_map[_idx] = _res
                if _tr15_em_map:
                    write_json(stage_dir / "mixed_emotion_map.json", _tr15_em_map)
                print(
                    f"Round-15 mixed-emotion map: {len(_tr15_em_map)} "
                    "composite line(s).",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"WARNING: Round-15 mixed-emotion detection failed "
                    f"({type(exc).__name__}: {exc}); no conditioning tags.",
                    flush=True,
                )
        if _tr15_rival_on:
            try:
                from stage2_9_theatrical_plus import (
                    cooccurrence_matrix as _tr15_cooc,
                    enforce_rival_contrast as _tr15_rival,
                )
                _tr15_pairs = _tr15_cooc(items)
                _tr15_rival_report = _tr15_rival(profiles, _tr15_pairs)
                if _tr15_rival_report.get("adjusted"):
                    print(
                        f"Round-15 rivalry contrast: "
                        f"{len(_tr15_rival_report['adjusted'])} voice(s) "
                        f"separated across "
                        f"{len(_tr15_rival_report.get('rival_pairs', []))} "
                        "rival pair(s).",
                        flush=True,
                    )
                    write_json(
                        stage_dir / "rivalry_contrast_report.json",
                        _tr15_rival_report,
                    )
            except Exception as exc:
                print(
                    f"WARNING: Round-15 rivalry contrast failed "
                    f"({type(exc).__name__}: {exc}); keeping assigned voices.",
                    flush=True,
                )
    except Exception as exc:
        print(
            f"WARNING: Round-15 stage4 hook failed "
            f"({type(exc).__name__}: {exc}); continuing with pre-Round-15 "
            "behaviour.",
            flush=True,
        )
    # Round-17 engines 1/4/5/8 (additive, gated): stage-4->7/8/9 artefacts.
    # Per-segment vocal-strain tags, gravity-EQ rows, dynamics rows and the
    # conspiracy intimacy scene map; any failure keeps Stage 4's own output
    # exactly as before (the maps simply stay absent).
    try:
        from config import (
            ENABLE_VOCAL_STRAIN_SIMULATOR as _tr17_strain_on,
            ENABLE_CHARACTER_GRAVITY_EQ as _tr17_grav_on2,
            ENABLE_CONSPIRACY_INTIMACY_MODE as _tr17_consp_on,
            ENABLE_ADAPTIVE_SPEAKER_DYNAMICS as _tr17_dyn_on2,
        )
        if _tr17_strain_on or _tr17_grav_on2 or _tr17_consp_on or _tr17_dyn_on2:
            _tr17_voc, _tr17_sr = read_audio_cached(vocals_path)
            _tr17_segments = list(diarization_segments or [])
            _tr17_summary: list[str] = []
            if _tr17_strain_on:
                from stage2_9_actor_realism import measure_strain as _tr17_strain_fn
                _tr17_strain_rows = _tr17_strain_fn(
                    _tr17_voc, _tr17_sr, _tr17_segments
                )
                write_json(
                    Path(STAGE_DIRS["profile"]) / "strain_map.json",
                    {"rows": _tr17_strain_rows},
                )
                _tr17_tagged = sum(1 for r in _tr17_strain_rows if r.get("tag"))
                _tr17_summary.append(
                    f"strain {_tr17_tagged}/{len(_tr17_strain_rows)} tagged"
                )
            if _tr17_grav_on2 or _tr17_dyn_on2:
                _tr17_grav_rows: list[dict] = []
                _tr17_dyn_rows: list[dict] = []
                for _tr17_seg in _tr17_segments:
                    try:
                        _tr17_sp = str(
                            _tr17_seg.get("speaker")
                            or _tr17_seg.get("speaker_id")
                            or ""
                        )
                        _tr17_st = float(_tr17_seg.get("start", -1.0))
                        _tr17_en = float(_tr17_seg.get("end", -1.0))
                        if _tr17_st < 0 or _tr17_en <= _tr17_st:
                            continue
                        _tr17_prof = profiles.get(_tr17_sp) or {}
                        if _tr17_grav_on2:
                            _tr17_arch = str(
                                _tr17_prof.get("gravity_archetype")
                                or "warrior_lead"
                            )
                            if _tr17_arch == "elder_authority":
                                _tr17_grav_rows.append({
                                    "start": _tr17_st,
                                    "end": _tr17_en,
                                    "speaker": _tr17_sp,
                                    "archetype": _tr17_arch,
                                    "shelf_hz": 135.0,
                                    "shelf_db": 1.5,
                                    "air_hz": None,
                                    "air_db": None,
                                })
                            elif _tr17_arch == "youth_light":
                                _tr17_grav_rows.append({
                                    "start": _tr17_st,
                                    "end": _tr17_en,
                                    "speaker": _tr17_sp,
                                    "archetype": _tr17_arch,
                                    "shelf_hz": 160.0,
                                    "shelf_db": -1.5,
                                    "air_hz": 4200.0,
                                    "air_db": 1.0,
                                })
                        if _tr17_dyn_on2:
                            _tr17_crest = _tr17_prof.get("crest_factor_db")
                            if _tr17_crest is None:
                                continue
                            from stage2_9_actor_realism import (
                                dynamics_spec_for_crest as _tr17_spec_fn,
                            )
                            _tr17_spec = _tr17_spec_fn(_tr17_crest)
                            _tr17_dyn_rows.append({
                                "start": _tr17_st,
                                "end": _tr17_en,
                                "speaker": _tr17_sp,
                                "crest_factor_db": _tr17_crest,
                                "class": _tr17_spec["class"],
                                "threshold_db": _tr17_spec["threshold_db"],
                                "ratio": _tr17_spec["ratio"],
                            })
                    except Exception:
                        continue
                if _tr17_grav_on2:
                    write_json(
                        Path(STAGE_DIRS["profile"]) / "gravity_eq_map.json",
                        {"rows": _tr17_grav_rows},
                    )
                    _tr17_summary.append(f"gravity {len(_tr17_grav_rows)} rows")
                if _tr17_dyn_on2:
                    write_json(
                        Path(STAGE_DIRS["profile"]) / "dynamics_map.json",
                        {"rows": _tr17_dyn_rows},
                    )
                    _tr17_summary.append(f"dynamics {len(_tr17_dyn_rows)} rows")
            if _tr17_consp_on:
                from stage2_9_actor_realism import (
                    detect_conspiracy_scene as _tr17_consp_fn,
                )
                _tr17_cues = None
                try:
                    from config import OUTPUT_ROOT as _tr17_out_root
                    _tr17_cue_path = Path(_tr17_out_root) / "visual_diarization.json"
                    if _tr17_cue_path.is_file():
                        _tr17_cues = json.loads(
                            _tr17_cue_path.read_text(encoding="utf-8")
                        )
                        if isinstance(_tr17_cues, dict):
                            _tr17_cues = _tr17_cues.get("cues")
                except Exception:
                    _tr17_cues = None
                _tr17_consp_res = _tr17_consp_fn(
                    _tr17_segments, _tr17_voc, _tr17_sr, cues=_tr17_cues
                )
                write_json(
                    Path(STAGE_DIRS["profile"]) / "conspiracy_map.json",
                    _tr17_consp_res,
                )
                _tr17_summary.append(
                    f"conspiracy {_tr17_consp_res.get('count', 0)} rows"
                )
            if _tr17_summary:
                print(
                    "Round-17 stage4 actor-realism maps: "
                    + ", ".join(_tr17_summary)
                    + ".",
                    flush=True,
                )
    except Exception as _tr17_exc:
        print(
            f"WARNING: Round-17 stage4 actor-realism maps failed "
            f"({type(_tr17_exc).__name__}: {_tr17_exc}); Stage 4 output "
            "kept without the new maps.",
            flush=True,
        )
    write_json(output_path, profiles)
    # Round-20 engine 2 (additive, gated): persist the per-speaker brightness
    # baseline alongside the profile JSON so Stage 8 can consume it directly.
    try:
        from config import ENABLE_FORMANT_BRIGHTNESS_GUARD as _tr20_bright_on2
        if _tr20_bright_on2:
            _tr20_br_rows = {
                str(_tr20_sp): float(_tr20_pf.get("brightness_baseline_db"))
                for _tr20_sp, _tr20_pf in (profiles or {}).items()
                if isinstance(_tr20_pf, dict)
                and _tr20_pf.get("brightness_baseline_db") is not None
            }
            if _tr20_br_rows:
                write_json(stage_dir / "vocal_brightness_baseline.json", _tr20_br_rows)
    except Exception as _tr20_br2_exc:
        print(
            f"WARNING: Round-20 brightness baseline write failed "
            f"({type(_tr20_br2_exc).__name__}: {_tr20_br2_exc}); profiles still "
            "carry the values.",
            flush=True,
        )
    # Round-11 theatrical hooks (additive, gated): per-segment prosody
    # contour, perspective classification and crowd/chant intervals.
    if (
        ENABLE_PROSODY_CONTOUR_TRANSFER
        or ENABLE_PERSPECTIVE_FILTERING
        or ENABLE_CROWD_PASSTHROUGH
    ):
        try:
            from theatrical_realism import (
                classify_perspective as _tr_classify_perspective,
                detect_crowd_intervals as _tr_detect_crowd,
                extract_prosody_features as _tr_prosody,
                spectral_roll_off_hz as _tr_roll_off,
            )

            segments_rows = [
                row
                for row in (diarization_segments or [])
                if isinstance(row, dict)
                and float(row.get("start", -1.0) or -1.0) >= 0.0
                and float(row.get("end", -1.0) or -1.0)
                > float(row.get("start", 0.0) or 0.0)
            ]
            vocals_audio = None
            vocals_rate = 48000
            if vocals_path is not None and Path(vocals_path).is_file():
                vocals_audio, vocals_rate = read_audio_cached(Path(vocals_path))
                vocals_rate = int(vocals_rate) or 48000
            if ENABLE_CROWD_PASSTHROUGH:
                write_json(
                    stage_dir / "crowd_intervals.json",
                    _tr_detect_crowd(segments_rows),
                )
            if ENABLE_PROSODY_CONTOUR_TRANSFER and vocals_audio is not None:
                import numpy as _np

                _flat = _np.asarray(vocals_audio, dtype=_np.float32)
                if _flat.ndim > 1:
                    _flat = _flat.mean(axis=1)
                energies = []
                rows = []
                for row in segments_rows:
                    s0 = max(0, int(float(row["start"]) * vocals_rate))
                    s1 = min(_flat.size, int(float(row["end"]) * vocals_rate))
                    slice_audio = _flat[s0:s1] if s1 > s0 else None
                    feats = (
                        _tr_prosody(slice_audio, vocals_rate)
                        if slice_audio is not None
                        else {}
                    )
                    feats["start"] = float(row["start"])
                    feats["end"] = float(row["end"])
                    feats["speaker"] = str(
                        row.get("speaker") or row.get("speaker_id") or "spk1"
                    )
                    rows.append(feats)
                    energies.append(float(feats.get("relative_energy_db", 0.0)))
                baseline = float(_np.median(energies)) if energies else 0.0
                for feats in rows:
                    feats["relative_energy_db"] = round(
                        float(feats.get("relative_energy_db", 0.0)) - baseline, 2
                    )
                write_json(stage_dir / "prosody_contour.json", rows)
            if ENABLE_PERSPECTIVE_FILTERING and vocals_audio is not None:
                import numpy as _np

                _flat = _np.asarray(vocals_audio, dtype=_np.float32)
                if _flat.ndim > 1:
                    _flat = _flat.mean(axis=1)
                pmap = []
                for row in segments_rows:
                    s0 = max(0, int(float(row["start"]) * vocals_rate))
                    s1 = min(_flat.size, int(float(row["end"]) * vocals_rate))
                    roll = _tr_roll_off(_flat[s0:s1], vocals_rate) if s1 > s0 else 0.0
                    face = row.get("face_area_ratio")
                    try:
                        face_val = float(face) if face is not None else None
                    except (TypeError, ValueError):
                        face_val = None
                    pmap.append(
                        {
                            "start": float(row["start"]),
                            "end": float(row["end"]),
                            "face_area_ratio": face_val,
                            "roll_off_hz": round(float(roll), 1),
                            "perspective_class": _tr_classify_perspective(
                                face_val, roll
                            ),
                        }
                    )
                write_json(stage_dir / "perspective_map.json", pmap)
        except Exception as exc:
            print(
                f"WARNING: theatrical stage4 hook failed "
                f"({type(exc).__name__}: {exc}); continuing with "
                "pre-Round-11 behaviour.",
                flush=True,
            )
    # Round-19 engine 4 (additive, gated): measure whether the original
    # actor accelerates or decelerates across each utterance
    # (onset_vs_tail_rate_ratio, first-half vs second-half syllabic energy
    # onset rate) so Stage 7 can mirror the dramatic pacing curve.
    try:
        from config import ENABLE_INTRA_LINE_TEMPO_CURVE as _tr19_tempo_on

        if _tr19_tempo_on:
            from dialogue_acting_realism import (
                measure_onset_tail_rate_ratio as _tr19_ratio_fn,
            )

            _tr19_t_audio = None
            _tr19_t_rate = 48000
            try:
                if vocals_path is not None and Path(vocals_path).is_file():
                    _tr19_t_audio, _tr19_t_rate = read_audio_cached(Path(vocals_path))
                    _tr19_t_rate = int(_tr19_t_rate) or 48000
            except Exception:
                _tr19_t_audio = None
            _tr19_t_flat = None
            if _tr19_t_audio is not None:
                try:
                    import numpy as _np19

                    _tr19_t_flat = _np19.asarray(_tr19_t_audio, dtype=_np19.float32)
                    if _tr19_t_flat.ndim > 1:
                        _tr19_t_flat = _tr19_t_flat.mean(axis=1)
                except Exception:
                    _tr19_t_flat = None
            _tr19_tempo_rows = []
            if _tr19_t_flat is not None:
                for _tr19_seg in (diarization_segments or []):
                    if not isinstance(_tr19_seg, dict):
                        continue
                    try:
                        _tr19_s0 = max(
                            0, int(float(_tr19_seg.get("start", -1.0)) * _tr19_t_rate)
                        )
                        _tr19_s1 = min(
                            _tr19_t_flat.size,
                            int(float(_tr19_seg.get("end", -1.0)) * _tr19_t_rate),
                        )
                    except (TypeError, ValueError, KeyError):
                        continue
                    if _tr19_s1 - _tr19_s0 < int(0.5 * _tr19_t_rate):
                        continue
                    _tr19_ratio = _tr19_ratio_fn(
                        _tr19_t_flat[_tr19_s0:_tr19_s1], _tr19_t_rate
                    )
                    _tr19_tempo_rows.append(
                        {
                            "start": float(_tr19_seg.get("start", 0.0) or 0.0),
                            "end": float(_tr19_seg.get("end", 0.0) or 0.0),
                            "onset_vs_tail_rate_ratio": round(float(_tr19_ratio), 4),
                        }
                    )
                if _tr19_tempo_rows:
                    write_json(stage_dir / "tempo_curve_map.json", _tr19_tempo_rows)
                    print(
                        f"Round-19 engine 4: tempo curve measured for "
                        f"{len(_tr19_tempo_rows)} segment(s).",
                        flush=True,
                    )
    except Exception as exc:
        print(
            f"WARNING: Round-19 tempo-curve measurement failed "
            f"({type(exc).__name__}: {exc}); Stage 7 keeps flat pacing.",
            flush=True,
        )
    # Round-21 engine 4 (additive, gated): dynamic vocal-state timbre
    # adaptation - per-speaker physical state (battle_exhaustion /
    # weeping_grief / calm_court) from line text + scene tone, persisted
    # for Stage 6's subtle pitch/cadence/breathiness shift.
    try:
        from config import ENABLE_VOCAL_STATE_TIMBRE_SHIFT as _tr21_state_on

        if _tr21_state_on:
            from deep_research_realism import (
                build_vocal_state_map as _tr21_state_fn,
            )

            _tr21_states = _tr21_state_fn(items)
            for _tr21_spk, _tr21_info in (_tr21_states or {}).items():
                if _tr21_spk in profiles and isinstance(profiles[_tr21_spk], dict):
                    profiles[_tr21_spk]["vocal_state"] = _tr21_info.get(
                        "vocal_state"
                    )
                    profiles[_tr21_spk]["vocal_state_params"] = _tr21_info.get(
                        "params"
                    )
            if _tr21_states:
                write_json(stage_dir / "vocal_state_map.json", _tr21_states)
                write_json(output_path, profiles)
                print(
                    f"Round-21 vocal-state timbre map: "
                    f"{len(_tr21_states)} speaker(s) tagged "
                    f"({', '.join(sorted({str(v.get('vocal_state')) for v in _tr21_states.values()}))}).",
                    flush=True,
                )
    except Exception as _tr21_state_exc:
        print(
            f"WARNING: Round-21 vocal-state timbre map failed "
            f"({type(_tr21_state_exc).__name__}: {_tr21_state_exc}); "
            "profiles keep base timbre.",
            flush=True,
        )
    return profiles

