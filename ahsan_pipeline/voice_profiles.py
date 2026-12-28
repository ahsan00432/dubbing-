from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from config import (
    CHARACTER_ALIAS_MAP,
    CHARACTER_GLOSSARY,
    OUTPUT_ROOT,
    TTS_SAMPLE_RATE,
)
from utils_gpu import write_json


_REVERSE_GLOSSARY = {
    re.sub(r"[\W_]+", "", target).casefold(): source
    for source, target in CHARACTER_GLOSSARY.items()
}
_ACOUSTIC_MIN_F0_HZ = 65.0
_ACOUSTIC_MAX_F0_HZ = 400.0
_ACOUSTIC_GENDER_MALE_MAX_HZ = 158.0
_ACOUSTIC_GENDER_FEMALE_MIN_HZ = 175.0
_REFERENCE_SIMILARITY_LIMIT = 0.78


def _normalize(value: str) -> str:
    return re.sub(r"[\W_]+", "", value).casefold()


def _profile_names(profile: dict) -> list[str]:
    if profile.get("auto_generated_name") is True:
        return []
    confidence = profile.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            return []
        if not 0.65 <= confidence <= 1.0:
            return []

    values = [profile.get("canonical_name"), profile.get("display_name")]
    aliases = profile.get("aliases", [])
    if isinstance(aliases, str):
        values.append(aliases)
    elif isinstance(aliases, list):
        values.extend(aliases)
    names = []
    seen = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        mapped = CHARACTER_ALIAS_MAP.get(value)
        if mapped is None:
            mapped = next(
                (
                    canonical
                    for alias, canonical in CHARACTER_ALIAS_MAP.items()
                    if _normalize(alias) == _normalize(value)
                ),
                None,
            )
        if mapped:
            value = mapped
        normalized = _normalize(value)
        if not normalized or normalized in {"unknown", "unnamed", "speaker", "character"}:
            continue
        source_name = _REVERSE_GLOSSARY.get(normalized)
        if source_name:
            value = source_name
        normalized = _normalize(value)
        if normalized not in seen:
            names.append(value)
            seen.add(normalized)
    return names


def _identity_id(canonical_name: str) -> str:
    normalized = _normalize(canonical_name)
    if not normalized:
        raise ValueError(f"Cannot create a persistent voice identity from {canonical_name!r}.")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"character_{digest}"


def _audio_rms_dbfs(audio_path: Path) -> str:
    samples, _sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )
    rms = float((samples.astype("float64") ** 2).mean() ** 0.5)
    return f"{20 * math.log10(max(rms, 1e-8)):.2f}"


def acoustic_voice_metrics(
    audio: np.ndarray,
    sample_rate: int,
) -> dict[str, float | int | None]:
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "Acoustic voice profiling requires librosa; install the Kaggle-pinned "
            "librosa dependency."
        ) from exc

    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = np.mean(mono, axis=1)
    if mono.ndim != 1 or sample_rate <= 0 or not np.isfinite(mono).all():
        raise ValueError("Acoustic profiling requires finite mono or stereo audio.")
    if len(mono) < int(sample_rate * 0.4) or float(np.max(np.abs(mono))) < 1e-5:
        return {
            "median_f0_hz": None,
            "f0_iqr_hz": None,
            "median_spectral_centroid_hz": None,
            "ref_duration_s": round(len(mono) / max(sample_rate, 1), 3),
            "ref_embedding": None,
        }

    target_rate = 16_000
    if sample_rate != target_rate:
        mono = librosa.resample(
            mono,
            orig_sr=sample_rate,
            target_sr=target_rate,
        )
    f0 = librosa.yin(
        mono,
        fmin=_ACOUSTIC_MIN_F0_HZ,
        fmax=_ACOUSTIC_MAX_F0_HZ,
        sr=target_rate,
        frame_length=2048,
        hop_length=256,
    )
    valid_f0 = f0[
        np.isfinite(f0)
        & (f0 >= _ACOUSTIC_MIN_F0_HZ)
        & (f0 <= _ACOUSTIC_MAX_F0_HZ)
    ]
    centroid = librosa.feature.spectral_centroid(
        y=mono,
        sr=target_rate,
        n_fft=1024,
        hop_length=256,
    )[0]
    mfcc = librosa.feature.mfcc(
        y=mono,
        sr=target_rate,
        n_mfcc=20,
        n_fft=1024,
        hop_length=256,
    )
    embedding = np.concatenate(
        (
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.asarray(
                [
                    float(np.median(valid_f0)) if valid_f0.size else 0.0,
                    float(np.median(centroid)) if centroid.size else 0.0,
                ],
                dtype=np.float32,
            ),
        )
    ).astype(np.float32)
    norm = float(np.linalg.norm(embedding))
    if norm > 0:
        embedding /= norm
    return {
        "median_f0_hz": (
            round(float(np.median(valid_f0)), 2) if valid_f0.size else None
        ),
        "f0_iqr_hz": (
            round(
                float(
                    np.percentile(valid_f0, 75) - np.percentile(valid_f0, 25)
                ),
                2,
            )
            if valid_f0.size >= 4
            else None
        ),
        "median_spectral_centroid_hz": (
            round(float(np.median(centroid)), 2) if centroid.size else None
        ),
        "ref_duration_s": round(len(mono) / target_rate, 3),
        "ref_embedding": embedding.tolist(),
    }


def reference_similarity_scores(
    references: dict[str, dict],
) -> dict[str, float]:
    import numpy as np

    embeddings = {}
    for speaker, reference in references.items():
        if not isinstance(reference, dict) or reference.get("instruct_only") is True:
            continue
        variants = reference.get("energy_references")
        if isinstance(variants, dict) and variants:
            candidate = variants.get(reference.get("primary_energy"))
            if not isinstance(candidate, dict):
                candidate = next(iter(variants.values()))
        else:
            candidate = reference
        audio_path = candidate.get("audio") if isinstance(candidate, dict) else None
        if not isinstance(audio_path, str) or not Path(audio_path).is_file():
            continue
        audio, sample_rate = sf.read(
            audio_path,
            dtype="float32",
            always_2d=True,
        )
        metrics = acoustic_voice_metrics(audio, sample_rate)
        embedding = metrics["ref_embedding"]
        if isinstance(embedding, list):
            embeddings[speaker] = np.asarray(embedding, dtype=np.float64)

    similarities = {speaker: 0.0 for speaker in references}
    for speaker, embedding in embeddings.items():
        for other_speaker, other_embedding in embeddings.items():
            if speaker == other_speaker:
                continue
            denominator = float(np.linalg.norm(embedding) * np.linalg.norm(other_embedding))
            if denominator <= 0:
                continue
            similarities[speaker] = max(
                similarities[speaker],
                float(np.dot(embedding, other_embedding) / denominator),
            )
    return similarities


def deterministic_voice_assignment(
    speaker_id: str,
    target_language: str,
    *,
    occupied_pitch_offsets: set[float] | None = None,
) -> dict[str, int | float]:
    digest = hashlib.sha256(
        f"{target_language}\0{speaker_id}".encode("utf-8")
    ).digest()
    seed = int(hashlib.sha256(speaker_id.encode("utf-8")).hexdigest(), 16) % 100000
    candidates = (-1.5, -0.8, 0.8, 1.5)
    occupied = occupied_pitch_offsets or set()
    starting_index = digest[4] % len(candidates)
    pitch_shift = next(
        (
            candidates[(starting_index + offset) % len(candidates)]
            for offset in range(len(candidates))
            if candidates[(starting_index + offset) % len(candidates)] not in occupied
        ),
        None,
    )
    if pitch_shift is None:
        pitch_shift = next(
            offset
            for offset in (
                round(value / 10, 1)
                for step in range(1, 16)
                for value in (step, -step)
            )
            if offset not in occupied
        )
    return {"tts_seed": seed, "pitch_shift_semitones": pitch_shift}


def _generated_character_name(index: int) -> str:
    if index < 0:
        raise ValueError(f"Character label index must be non-negative, got {index}.")
    suffix = ""
    while index >= 0:
        index, remainder = divmod(index, 26)
        suffix = chr(ord("A") + remainder) + suffix
        index -= 1
    return f"Character {suffix}"


def _load_library(manifest: Path) -> dict:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or not isinstance(data.get("characters"), dict):
        raise ValueError(f"Unsupported persistent voice library format: {manifest}")
    characters = {}
    for identity, entry in data["characters"].items():
        audio_name = entry.get("reference_audio")
        if not isinstance(audio_name, str):
            raise ValueError(f"Voice library entry {identity!r} has no reference audio path.")
        audio_path = Path(audio_name)
        if not audio_path.is_absolute():
            audio_path = manifest.parent / audio_path
        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Persistent voice reference for {identity!r} is missing: {audio_path}"
            )
        raw_references = entry.get("reference_audios")
        if not isinstance(raw_references, dict) or not raw_references:
            raw_references = {
                "neutral": {
                    "audio": audio_name,
                    "text": entry.get("reference_text", ""),
                }
            }
        resolved_references = {}
        for energy, reference in raw_references.items():
            if isinstance(reference, str):
                reference = {"audio": reference}
            if not isinstance(reference, dict) or not isinstance(reference.get("audio"), str):
                raise ValueError(
                    f"Voice library entry {identity!r} has an invalid {energy!r} reference."
                )
            variant_path = Path(reference["audio"])
            if not variant_path.is_absolute():
                variant_path = manifest.parent / variant_path
            if not variant_path.is_file():
                raise FileNotFoundError(
                    f"Persistent {energy} voice reference for {identity!r} is missing: "
                    f"{variant_path}"
                )
            variant_metadata = dict(reference)
            if not isinstance(variant_metadata.get("rms_dbfs"), (str, int, float)):
                variant_metadata["rms_dbfs"] = _audio_rms_dbfs(variant_path)
            resolved_references[str(energy)] = {
                **variant_metadata,
                "audio": str(variant_path),
            }
        characters[identity] = {
            **entry,
            "_resolved_audio": str(audio_path),
            "_resolved_references": resolved_references,
        }
    return characters


def _tts_reference_path(
    audio_path: Path,
    identity: str,
    output_dir: Path,
    energy: str = "neutral",
) -> Path:
    info = sf.info(str(audio_path))
    if info.samplerate == TTS_SAMPLE_RATE and info.channels == 1:
        return audio_path

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = (
        output_dir
        / f"{identity}_{energy}_reference_{TTS_SAMPLE_RATE}hz_mono.wav"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio_path),
            "-af",
            f"aresample={TTS_SAMPLE_RATE}",
            "-ac",
            "1",
            "-ar",
            str(TTS_SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(normalized_path),
        ],
        check=True,
    )
    if not normalized_path.is_file():
        raise RuntimeError(
            f"FFmpeg did not normalize the saved voice reference: {audio_path}"
        )
    normalized_info = sf.info(str(normalized_path))
    if (
        normalized_info.samplerate != TTS_SAMPLE_RATE
        or normalized_info.channels != 1
    ):
        raise RuntimeError(
            f"Saved voice reference could not be converted to {TTS_SAMPLE_RATE} Hz mono: "
            f"{audio_path}"
        )
    return normalized_path


def _previous_libraries(output_dir: Path) -> dict:
    candidates = []
    explicit = os.environ.get("AHSAN_VOICE_PROFILE_DIR")
    if explicit:
        supplied = Path(explicit)
        manifest = supplied if supplied.is_file() else supplied / "character_voice_library.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"AHSAN_VOICE_PROFILE_DIR has no character voice library: {manifest}")
        candidates.append(manifest)
    else:
        input_root = Path("/kaggle/input")
        if input_root.is_dir():
            candidates.extend(
                path
                for path in input_root.rglob("character_voice_library.json")
                if path.is_file()
            )
    output_manifest = output_dir / "voice_profiles" / "character_voice_library.json"
    if output_manifest.is_file():
        candidates.append(output_manifest)

    characters = {}
    seen_paths = set()
    for manifest in candidates:
        resolved = str(manifest.resolve())
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        for identity, entry in _load_library(manifest).items():
            characters.setdefault(identity, entry)
    return characters


def bind_voice_references(
    profiles: dict[str, dict],
    references: dict[str, dict],
    run_id: str,
) -> tuple[dict[str, dict[str, str]], dict]:
    output_dir = OUTPUT_ROOT / "voice_profiles"
    previous = _previous_libraries(OUTPUT_ROOT)
    previous_aliases = {
        identity: {
            _normalize(str(alias))
            for alias in [entry.get("canonical_name"), *entry.get("aliases", [])]
            if isinstance(alias, str) and _normalize(alias)
        }
        for identity, entry in previous.items()
        if entry.get("auto_generated_name") is not True
    }

    current: dict[str, dict] = {}
    bound_references = dict(references)
    generated_name_index = 0
    generated_name_labels = {
        _normalize(name)
        for profile in profiles.values()
        for name in _profile_names(profile)
    }
    generated_name_labels.update(
        _normalize(profile["display_name"])
        for profile in profiles.values()
        if profile.get("auto_generated_name") is True
        and isinstance(profile.get("display_name"), str)
    )
    normalized_previous: dict[str, dict[str, dict]] = {}

    def reference_variants(reference: dict) -> dict[str, dict]:
        variants = reference.get("energy_references")
        if not isinstance(variants, dict) or not variants:
            variants = {"neutral": reference}
        normalized = {}
        for energy, variant in variants.items():
            if not isinstance(variant, dict):
                raise ValueError(f"Invalid {energy!r} energy reference.")
            audio = variant.get("audio")
            text = variant.get("text", reference.get("text"))
            if not isinstance(audio, str) or not audio:
                raise ValueError(f"Missing audio path for {energy!r} energy reference.")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing transcript for {energy!r} energy reference.")
            normalized[str(energy)] = {**variant, "audio": audio, "text": text}
        return normalized

    def reference_bundle(variants: dict[str, dict], primary_energy: str | None = None) -> dict:
        primary_energy = (
            primary_energy
            if primary_energy in variants
            else "neutral"
            if "neutral" in variants
            else next(iter(variants))
        )
        primary = variants[primary_energy]
        return {
            **primary,
            "energy_references": variants,
            "primary_energy": primary_energy,
        }

    def next_generated_name() -> str:
        nonlocal generated_name_index
        while True:
            label = _generated_character_name(generated_name_index)
            generated_name_index += 1
            normalized_label = _normalize(label)
            if normalized_label not in generated_name_labels:
                generated_name_labels.add(normalized_label)
                return label

    for speaker, profile in profiles.items():
        auto_generated_name = False
        names = _profile_names(profile)
        identity_name = names[0] if names else ""
        alias_set = {_normalize(name) for name in names}
        matched = [
            identity
            for identity, aliases in previous_aliases.items()
            if alias_set.intersection(aliases)
        ]
        ambiguous_match = len(matched) > 1
        if ambiguous_match:
            print(
                f"WARNING: {speaker} matches multiple saved voice profiles {matched}; "
                "none will be reused. Creating an episode-specific voice instead.",
                flush=True,
            )
            identity_name = ""
            names = []
            matched = []
        if matched:
            identity = matched[0]
            saved = previous[identity]
            variants = normalized_previous.get(identity)
            if variants is None:
                saved_variants = saved.get("_resolved_references")
                if not isinstance(saved_variants, dict) or not saved_variants:
                    saved_variants = {
                        "neutral": {
                            "audio": saved["_resolved_audio"],
                            "text": saved["reference_text"],
                        }
                    }
                variants = {}
                for energy, reference in saved_variants.items():
                    normalized_audio = _tts_reference_path(
                        Path(reference["audio"]),
                        identity,
                        output_dir / "voice_profiles",
                        str(energy),
                    )
                    variants[str(energy)] = {
                        **reference,
                        "audio": str(normalized_audio),
                        "text": reference.get("text", saved["reference_text"]),
                    }
                current_reference = references[speaker]
                if current_reference.get("instruct_only") is not True:
                    current_variants = reference_variants(current_reference)
                    for energy, reference in current_variants.items():
                        variants.setdefault(energy, reference)
                normalized_previous[identity] = variants
                saved["_resolved_references"] = variants
            bound_references[speaker] = reference_bundle(
                variants,
                saved.get("primary_energy"),
            )
            saved["_resolved_audio"] = bound_references[speaker]["audio"]
            identity_name = saved["canonical_name"]
            names = list(dict.fromkeys([identity_name, *names, *saved.get("aliases", [])]))
            print(f"Reusing persistent cloned voice for {identity_name} ({speaker}).", flush=True)
        elif identity_name:
            identity = _identity_id(identity_name)
            print(f"New persistent cloned voice identity: {identity_name} ({speaker}).", flush=True)
        else:
            identity = f"episode_{run_id}_{speaker}"
            supplied_generated_name = profile.get("auto_generated_name") is True
            supplied_label = profile.get("display_name")
            if supplied_generated_name and isinstance(supplied_label, str) and supplied_label:
                identity_name = supplied_label
            else:
                identity_name = next_generated_name()
            auto_generated_name = True
            print(
                f"Auto-labeled {speaker} as {identity_name}; this generated label is "
                "episode-specific and will not be reused across episodes.",
                flush=True,
            )

        if identity in current:
            existing = current[identity]
            existing["_speaker_ids"] = list(
                dict.fromkeys([*existing.get("_speaker_ids", []), speaker])
            )
            names = list(
                dict.fromkeys(
                    [existing["canonical_name"], *existing.get("aliases", []), *names]
                )
            )
            bound_references[speaker] = {
                "audio": existing["_resolved_audio"],
                "text": existing["reference_text"],
                "energy_references": existing["_resolved_references"],
                "primary_energy": existing.get("primary_energy", "neutral"),
            }
            profile["canonical_name"] = existing["canonical_name"]
            profile["voice_identity"] = identity
            profile["aliases"] = names
            profile["auto_generated_name"] = existing.get(
                "auto_generated_name", False
            )
            existing["aliases"] = names
            existing["profile"]["aliases"] = names
            continue
        profile["canonical_name"] = identity_name
        profile["voice_identity"] = identity
        profile["auto_generated_name"] = auto_generated_name
        if auto_generated_name:
            profile["display_name"] = identity_name
        profile["aliases"] = list(dict.fromkeys(names))
        if bound_references[speaker].get("instruct_only") is True:
            bound_references[speaker] = {
                **bound_references[speaker],
                "voice_identity": identity,
                "character_name": identity_name,
            }
            print(
                f"WARNING: {speaker} has no usable reference clip; voice design will "
                "use the speaker's gender/age instructions.",
                flush=True,
            )
            continue
        variants = reference_variants(bound_references[speaker])
        primary_energy = bound_references[speaker].get("primary_energy")
        bound_references[speaker] = reference_bundle(variants, primary_energy)
        current[identity] = {
            "canonical_name": identity_name,
            "auto_generated_name": auto_generated_name,
            "aliases": profile["aliases"],
            "profile": profile,
            "_speaker_ids": [speaker],
            "reference_text": bound_references[speaker]["text"],
            "_resolved_audio": bound_references[speaker]["audio"],
            "_resolved_references": variants,
            "primary_energy": bound_references[speaker]["primary_energy"],
        }
    return bound_references, {**previous, **current}


def save_voice_library(characters: dict) -> Path:
    output_dir = OUTPUT_ROOT / "voice_profiles"
    output_dir.mkdir(parents=True, exist_ok=True)
    persisted = {}
    for identity, entry in characters.items():
        variants = entry.get("_resolved_references")
        if not isinstance(variants, dict) or not variants:
            variants = {
                "neutral": {
                    "audio": entry["_resolved_audio"],
                    "text": entry["reference_text"],
                }
            }
        persisted_variants = {}
        for energy, reference in variants.items():
            source = Path(reference["audio"])
            if not source.is_file():
                raise FileNotFoundError(
                    f"{energy} voice reference disappeared before saving: {source}"
                )
            destination_name = f"{identity}_{energy}_reference.wav"
            destination = output_dir / destination_name
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            persisted_variants[energy] = {
                "audio": destination_name,
                "text": reference.get("text", entry["reference_text"]),
                "rms_dbfs": reference.get("rms_dbfs"),
                "snr_score_db": reference.get("snr_score_db"),
                "reference_tier": reference.get("reference_tier"),
                "continuous_seconds": reference.get("continuous_seconds"),
                "source_clip_count": reference.get("source_clip_count"),
            }
        primary_energy = entry.get("primary_energy")
        if primary_energy not in persisted_variants:
            primary_energy = "neutral" if "neutral" in persisted_variants else next(iter(persisted_variants))
        primary_reference = persisted_variants[primary_energy]
        persisted[identity] = {
            "canonical_name": entry["canonical_name"],
            "speaker_ids": list(entry.get("_speaker_ids", [])),
            "auto_generated_name": entry.get("auto_generated_name", False),
            "aliases": entry.get("aliases", []),
            "reference_audio": primary_reference["audio"],
            "reference_text": primary_reference["text"],
            "reference_audios": persisted_variants,
            "primary_energy": primary_energy,
            "profile": entry.get("profile", {}),
        }
    manifest = output_dir / "character_voice_library.json"
    write_json(manifest, {"format_version": 1, "characters": persisted})
    voice_profiles_manifest = output_dir / "voice_profiles.json"
    write_json(
        voice_profiles_manifest,
        {
            "format_version": 1,
            "characters": {
                identity: {
                    "speaker_ids": entry["speaker_ids"],
                    "reference_audio": entry["reference_audio"],
                    "reference_text": entry["reference_text"],
                    "reference_audios": entry["reference_audios"],
                }
                for identity, entry in persisted.items()
            },
        },
    )
    return manifest

