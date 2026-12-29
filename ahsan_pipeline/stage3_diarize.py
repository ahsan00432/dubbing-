from __future__ import annotations

import json
import math
import os
import re
import subprocess
import warnings
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, istft, resample_poly, sosfilt, sosfiltfilt, stft
from tqdm.auto import tqdm

from config import (
    AUDIO_RATE,
    CLONE_ALIGN_REF_WITH_WHISPER,
    CLONE_EMBEDDING_CONSISTENCY_MIN,
    CLONE_FALLBACK_TO_NAMED_VOICE,
    CLONE_MAX_REF_CLIPS,
    CLONE_MODEL_ID,
    CLONE_PURITY_THRESHOLD_DB,
    DIARIZATION_MODEL,
    DIARIZATION_MODEL_REVISION,
    DIARIZATION_COSINE_THRESHOLD,
    DIARIZATION_OVERLAP_SEC,
    DIARIZATION_SAMPLE_RATE,
    MAX_CHARACTER_VOICES,
    STAGE_DIRS,
    TTS_SAMPLE_RATE,
    VOICE_CLONING,
    VOICE_REFERENCE_CROSSFADE_MS,
    VOICE_REFERENCE_BANDPASS_HIGH_HZ,
    VOICE_REFERENCE_BANDPASS_LOW_HZ,
    VOICE_REFERENCE_FALLBACK_MIN_SEC,
    VOICE_REFERENCE_FRAGMENT_MIN_SEC,
    VOICE_REFERENCE_INSTRUCT_FALLBACK_SEC,
    VOICE_REFERENCE_MAX_BACKGROUND_DBFS,
    VOICE_REFERENCE_MAX_SEC,
    VOICE_REFERENCE_MIN_SEC,
    VOICE_REFERENCE_SNR_WARNING_DB,
    VOICE_REFERENCE_STITCH_MAX_SEC,
    VOICE_REFERENCE_PEAK_DBFS,
)
from utils_gpu import (
    read_audio_cached,
    run_gpu_workers,
    safe_cuda_cleanup,
    sanitize_audio_array,
    validate_ffmpeg_output,
    write_json,
    release_stage_resources,
)


_TIMESTAMP = re.compile(
    r"(?P<sh>\d{2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{3})\s*-->\s*"
    r"(?P<eh>\d{2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{3})"
)
_REFERENCE_TURN_GUARD_SEC = 0.25
# Relaxed second-tier gates (used only when the strict pass finds no clip).
VOICE_REFERENCE_RELAXED_BACKGROUND_DBFS = -20.0
VOICE_REFERENCE_RELAXED_PURITY_DB = 6.0
_NON_DIALOGUE_CAPTIONS = {
    "عام",
    "کریڈٹ جاری ہے",
    "açılış jeneriği",
    "jenerik",
    "jenerik devam ediyor",
    "jenerik müziği",
    "kapanış jeneriği",
}
_NON_DIALOGUE_SOUND_CUES = {
    "applause",
    "alkış",
    "bgm",
    "efekt",
    "enstrümantal",
    "instrumental",
    "kahkaha",
    "kahkahalar",
    "laughter",
    "laughing",
    "music",
    "müzik",
    "ses efekti",
    "sfx",
    "sound effect",
    "sound effects",
    "gülme",
    "gülüşme",
    "çığlık",
    "çığlıklar",
    "at sesi",
    "atların sesi",
    "kapı sesi",
    "kılıç sesi",
    "kılıç sesleri",
    "vurma sesi",
    "ہنسی",
    "تالیاں",
    "قہقہہ",
    "قہقہے",
    "موسیقی",
    "میوزک",
}
_CAPTION_WRAPPERS = (("(", ")"), ("[", "]"), ("{", "}"))
_MUSIC_DESCRIPTION = re.compile(
    r"(?:موسیقی|میوزک|music|müzik|jenerik)\s*[-–—:]\s*\S.*",
    re.IGNORECASE,
)
_TURKISH_SOUND_DESCRIPTION = re.compile(
    r"(?:.*\s+)?(?:"
    r"sesi|sesleri|"
    r"citirti(?:si|lari)?|gicirti(?:si|lari)?|hisirti(?:si|lari)?|"
    r"tikirti(?:si|lari)?|patirti(?:si|lari)?|"
    r"ugultu(?:su|lari)?|gurultu(?:su|lari)?|"
    r"civilt(?:isi|ilari)?|cinlama(?:si|lari)?|sirilti(?:si|lari)?"
    r")"
)
_URDU_SOUND_DESCRIPTION = re.compile(r".+\s+(?:کی|کے|کا)\s+آواز(?:یں)?")
_TURKISH_ASCII_TRANSLATION = str.maketrans(
    {
        "ı": "i",
        "İ": "i",
        "ğ": "g",
        "Ğ": "g",
        "ü": "u",
        "Ü": "u",
        "ş": "s",
        "Ş": "s",
        "ö": "o",
        "Ö": "o",
        "ç": "c",
        "Ç": "c",
    }
)


def _normalize_caption(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text).translate(_TURKISH_ASCII_TRANSLATION)
    return "".join(character for character in decomposed if not unicodedata.combining(character)).casefold()


def _seconds(match: re.Match[str], prefix: str) -> float:
    return (
        int(match.group(prefix + "h")) * 3600
        + int(match.group(prefix + "m")) * 60
        + int(match.group(prefix + "s"))
        + int(match.group(prefix + "ms")) / 1000
    )


def _time_to_seconds(value) -> float:
    """Round-21 audit helper: float seconds or SRT-style timestamp -> sec.

    The whisper-boundary snap path referenced this name without a
    definition; keeps the guarded fallback when parsing fails.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        text = str(value or "").strip().replace(",", ".")
        if not text:
            return 0.0
        parts = [float(p) for p in text.split(":")]
        total = 0.0
        for part in parts:
            total = total * 60.0 + part
        return float(total)
    except Exception:
        return 0.0


def _is_non_dialogue_caption(text: str) -> bool:
    caption = text.strip()
    wrapped = False
    for opening, closing in _CAPTION_WRAPPERS:
        if caption.startswith(opening) and caption.endswith(closing):
            caption = caption[1:-1].strip()
            wrapped = True
            break
    caption = re.sub(r"\s+", " ", caption)
    normalized = _normalize_caption(caption)
    normalized_caption_set = {_normalize_caption(value) for value in _NON_DIALOGUE_CAPTIONS}
    normalized_sound_set = {_normalize_caption(value) for value in _NON_DIALOGUE_SOUND_CUES}
    return normalized in normalized_caption_set or (
        wrapped
        and (
            normalized in normalized_sound_set
            or _MUSIC_DESCRIPTION.fullmatch(caption) is not None
            or _TURKISH_SOUND_DESCRIPTION.fullmatch(normalized) is not None
            or _URDU_SOUND_DESCRIPTION.fullmatch(caption) is not None
        )
    )


def parse_srt(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8-sig")
    items = []
    for block in re.split(r"\r?\n\s*\r?\n", content.strip()):
        lines = block.splitlines()
        timing_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            raise ValueError(f"Malformed SRT block has no timing line: {block[:100]!r}")
        match = _TIMESTAMP.search(lines[timing_index])
        if match is None:
            raise ValueError(f"Malformed SRT timing line: {lines[timing_index]!r}")
        text = " ".join(part.strip() for part in lines[timing_index + 1 :] if part.strip())
        if not text:
            continue
        if _is_non_dialogue_caption(text):
            print(f"[subtitle] Skipping non-dialogue caption: {text}", flush=True)
            continue
        start, end = _seconds(match, "s"), _seconds(match, "e")
        if end <= start:
            raise ValueError(f"Subtitle has invalid time range: {lines[timing_index]!r}")
        items.append(
            {
                "index": len(items),
                "start": start,
                "end": end,
                "text": text,
                "speaker_id": None,
            }
        )
    if not items:
        raise ValueError(f"No non-empty subtitle dialogue found in {path}.")
    return items


def parse_srt_intervals(path: Path) -> list[dict[str, float]]:
    content = path.read_text(encoding="utf-8-sig")
    intervals = []
    for block in re.split(r"\r?\n\s*\r?\n", content.strip()):
        lines = block.splitlines()
        timing_index = next((index for index, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            raise ValueError(f"Malformed SRT block has no timing line: {block[:100]!r}")
        match = _TIMESTAMP.search(lines[timing_index])
        if match is None:
            raise ValueError(f"Malformed SRT timing line: {lines[timing_index]!r}")
        start, end = _seconds(match, "s"), _seconds(match, "e")
        if end <= start:
            raise ValueError(f"Subtitle has invalid time range: {lines[timing_index]!r}")
        intervals.append({"start": start, "end": end})
    return intervals


def _diarization_worker(gpu_id: str, wav_path: str, offset: float, output_path: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    warnings.filterwarnings(
        "ignore",
        message=r".*deprecated.*",
        category=Warning,
        module=r"torchaudio(\..*)?",
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*TF32.*",
        category=UserWarning,
        module=r"pyannote(\..*)?",
    )
    import torch
    from pyannote.audio import Pipeline
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from torch.torch_version import TorchVersion

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to download/use pyannote diarization.")

    torch.serialization.add_safe_globals([TorchVersion, Problem, Resolution, Specifications])

    # Round-10 directive: teardown before the pyannote handoff so the prior
    # stage's models/tensors cannot bloat the diarization worker's VRAM.
    release_stage_resources("stage3 pre-diarization -> pyannote")

    segments = []
    try:
        audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        audio = sanitize_audio_array(audio, channels=1)
        if int(sample_rate) != DIARIZATION_SAMPLE_RATE:
            audio = _resample_diarization_audio(audio, int(sample_rate))
        if audio.shape[0] == 0 or not np.isfinite(audio).all():
            raise RuntimeError("empty or non-finite diarization chunk")
        _diar_kwargs = {"token": token}
        if DIARIZATION_MODEL_REVISION:
            _diar_kwargs["revision"] = DIARIZATION_MODEL_REVISION
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, **_diar_kwargs)
        if pipeline is None:
            raise RuntimeError(f"Unable to load diarization pipeline {DIARIZATION_MODEL}.")
        pipeline.instantiate(
            {"clustering": {"threshold": DIARIZATION_COSINE_THRESHOLD}}
        )
        pipeline.to(torch.device("cuda:0"))
        waveform = torch.from_numpy(audio.T.copy())
        result = pipeline({"waveform": waveform, "sample_rate": DIARIZATION_SAMPLE_RATE})
        if hasattr(result, "exclusive_speaker_diarization"):
            result = result.exclusive_speaker_diarization
        elif hasattr(result, "speaker_diarization"):
            result = result.speaker_diarization
        for turn, _, label in result.itertracks(yield_label=True):
            segments.append(
                {
                    "start": float(turn.start) + offset,
                    "end": float(turn.end) + offset,
                    "speaker": str(label) or "spk1",
                }
            )
        del pipeline, waveform, audio
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: Diarization worker failed for one chunk; "
            f"using empty speaker segments and Stage 3 fallback: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        segments = []
    try:
        Path(output_path).write_text(json.dumps(segments), encoding="utf-8")
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Could not write diarization result {output_path}: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
    safe_cuda_cleanup(torch, label=" [stage3 diarization worker]")


def _resample_diarization_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate <= 0 or audio.ndim not in (1, 2):
        raise ValueError("Diarization resampling requires mono or sample-first audio.")
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    if not np.isfinite(mono).all():
        raise ValueError("Diarization audio contains non-finite samples.")
    divisor = math.gcd(sample_rate, DIARIZATION_SAMPLE_RATE)
    resampled = resample_poly(
        mono,
        DIARIZATION_SAMPLE_RATE // divisor,
        sample_rate // divisor,
    )
    return np.asarray(resampled, dtype=np.float32)


def _merge_speaker_labels(
    first: list[dict],
    second: list[dict],
    overlap_start: float,
    overlap_end: float,
) -> list[dict]:
    overlaps: dict[tuple[str, str], float] = {}
    for left in first:
        for right in second:
            start = max(left["start"], right["start"], overlap_start)
            end = min(left["end"], right["end"], overlap_end)
            if end > start:
                key = (left["speaker"], right["speaker"])
                overlaps[key] = overlaps.get(key, 0.0) + end - start

    matches = sorted(overlaps.items(), key=lambda item: item[1], reverse=True)
    first_used, second_map = set(), {}
    for (left_label, right_label), duration in matches:
        if duration < 0.25:
            continue
        if left_label not in first_used and right_label not in second_map:
            first_used.add(left_label)
            second_map[right_label] = left_label

    all_first = sorted({item["speaker"] for item in first})
    next_id = len(all_first)
    for label in sorted({item["speaker"] for item in second}):
        if label not in second_map:
            second_map[label] = f"new_{next_id}"
            next_id += 1
    merged = [dict(item) for item in first]
    merged.extend({**item, "speaker": second_map[item["speaker"]]} for item in second)

    labels = sorted({item["speaker"] for item in merged})
    normalized = {label: f"spk{index + 1}" for index, label in enumerate(labels)}
    unique_segments = {}
    for item in merged:
        item["speaker"] = normalized[item["speaker"]]
        key = (item["speaker"], round(item["start"], 1), round(item["end"], 1))
        unique_segments[key] = item
    return sorted(unique_segments.values(), key=lambda item: item["start"])


def _assign_speakers(items: list[dict], segments: list[dict]) -> None:
    """Assign a safe speaker ID to every subtitle line; never raise."""
    clean_segments = []
    for segment in segments or []:
        try:
            clean_segments.append(
                {
                    "start": float(segment["start"]),
                    "end": float(segment["end"]),
                    "speaker": str(segment.get("speaker") or "spk1").strip() or "spk1",
                }
            )
        except Exception:
            continue
    if not clean_segments:
        print(
            "WARNING: Diarization found no usable speakers; assigning subtitle intervals to spk1.",
            flush=True,
        )
        for item in items:
            try:
                item["speaker_id"] = str(item.get("speaker_id") or "spk1") or "spk1"
            except Exception:
                pass
        return
    for item in tqdm(items, desc="Matching subtitles to speakers", unit="line", position=1, leave=False):
        try:
            start = float(item["start"])
            end = float(item["end"])
            overlap: dict[str, float] = {}
            for segment in clean_segments:
                duration = min(end, segment["end"]) - max(start, segment["start"])
                if duration > 0:
                    speaker = segment["speaker"]
                    overlap[speaker] = overlap.get(speaker, 0.0) + duration
            if overlap:
                item["speaker_id"] = max(overlap.items(), key=lambda row: (row[1], row[0]))[0]
                continue
            midpoint = (start + end) / 2
            nearest = min(
                clean_segments,
                key=lambda segment: min(abs(midpoint - segment["start"]), abs(midpoint - segment["end"])),
            )
            distance = max(nearest["start"] - end, start - nearest["end"], 0.0)
            if distance > 2.0:
                print(
                    f"WARNING: Subtitle has no nearby diarized speech; assigning "
                    f"nearest speaker {nearest['speaker']} ({distance:.2f}s away).",
                    flush=True,
                )
            item["speaker_id"] = nearest["speaker"]
        except Exception as exc:
            try:
                import audio_realism

                audio_realism.bump("profile_fallbacks")
                audio_realism.warn(
                    f"Diarized speaker assignment failed; using spk1: {type(exc).__name__}: {exc}"
                )
            except Exception:
                pass
            item["speaker_id"] = str(item.get("speaker_id") or "spk1") or "spk1"


def _validate_character_voice_limit(items: list[dict]) -> int:
    try:
        speakers = {
            str(item.get("speaker_id") or "spk1")
            for item in items
            if isinstance(item, dict)
        }
    except Exception:
        speakers = {"spk1"}
    if len(speakers) > MAX_CHARACTER_VOICES:
        print(
            f"WARNING: Detected {len(speakers)} speakers, exceeding the configured "
            f"voice-count target of {MAX_CHARACTER_VOICES}; retaining all detected "
            "speakers to avoid merging distinct voices.",
            flush=True,
        )
    return len(speakers)


def _subtitle_texts_for_segment(segment: dict, speaker: str, items: list[dict]) -> list[str]:
    texts = []
    for item in items:
        overlaps = min(item["end"], segment["end"]) - max(
            item["start"], segment["start"]
        )
        if item["speaker_id"] == speaker and overlaps > 0.15:
            texts.append(item["text"])
    return texts


def _validate_reference_duration(
    speaker: str,
    duration: float,
    reference_tier: str = "single_clip",
) -> None:
    if not VOICE_REFERENCE_FALLBACK_MIN_SEC <= duration <= VOICE_REFERENCE_MAX_SEC:
        raise RuntimeError(
            f"Speaker {speaker} has an invalid {reference_tier} reference duration "
            f"of {duration:.2f}s; expected "
            f"{VOICE_REFERENCE_FALLBACK_MIN_SEC:.1f}–"
            f"{VOICE_REFERENCE_MAX_SEC:.1f}s."
        )
    if duration < VOICE_REFERENCE_MIN_SEC:
        print(
            f"[voice-reference] WARNING: {speaker} has only {duration:.2f}s of "
            "usable reference speech.",
            flush=True,
        )


def _select_non_overlapping_candidates(
    candidates: list[dict],
    minimum_duration: float,
    *,
    maximum_duration: float = VOICE_REFERENCE_STITCH_MAX_SEC,
    maximum_segments: int = 4,
) -> list[dict]:
    ranked = sorted(
        (
            candidate
            for candidate in candidates
            if candidate["duration"] >= minimum_duration
        ),
        key=lambda candidate: (
            -candidate["score"][0],
            -candidate["score"][1],
            candidate["segment"]["start"],
        ),
    )
    selected = []
    selected_duration = 0.0
    crossfade_seconds = VOICE_REFERENCE_CROSSFADE_MS / 1000
    for candidate in ranked:
        if len(selected) >= maximum_segments:
            break
        start = candidate["segment"]["start"]
        end = candidate["segment"]["end"]
        if any(
            min(end, other["segment"]["end"])
            - max(start, other["segment"]["start"])
            > 0
            for other in selected
        ):
            continue
        overlap = crossfade_seconds if selected else 0.0
        next_duration = selected_duration + candidate["duration"] - overlap
        if next_duration > maximum_duration:
            continue
        selected.append(candidate)
        selected_duration = next_duration
    return sorted(selected, key=lambda candidate: candidate["segment"]["start"])


def _stitched_reference_duration(candidates: list[dict]) -> float:
    if not candidates:
        return 0.0
    crossfade_seconds = VOICE_REFERENCE_CROSSFADE_MS / 1000
    return sum(candidate["duration"] for candidate in candidates) - (
        len(candidates) - 1
    ) * crossfade_seconds


def _stitch_reference_audio(
    candidates: list[dict],
    sample_rate: int,
) -> np.ndarray:
    stitched = np.zeros(0, dtype=np.float32)
    crossfade_samples = max(
        1,
        round(sample_rate * VOICE_REFERENCE_CROSSFADE_MS / 1000),
    )
    for candidate in candidates:
        piece = candidate["audio"].astype(np.float32, copy=False)
        if stitched.size == 0:
            stitched = piece.copy()
            continue
        overlap = min(crossfade_samples, len(stitched), len(piece))
        phase = np.linspace(0.0, np.pi, overlap, dtype=np.float32)
        fade_in = 0.5 - 0.5 * np.cos(phase)
        fade_out = 1.0 - fade_in
        stitched = np.concatenate(
            (
                stitched[:-overlap],
                stitched[-overlap:] * fade_out + piece[:overlap] * fade_in,
                piece[overlap:],
            )
        )
    return stitched


def _trim_reference_silence(
    audio: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, float, float, float]:
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        return np.zeros(0, dtype=np.float32), 0.0, 0.0, 0.0

    try:
        import librosa
    except ImportError:
        librosa = None

    if librosa is not None:
        trimmed, sample_range = librosa.effects.trim(
            audio,
            top_db=28,
            frame_length=max(2, int(sample_rate * 0.04)),
            hop_length=max(1, int(sample_rate * 0.01)),
        )
        start_sample, end_sample = map(int, sample_range)
    else:
        frame_size = max(1, int(sample_rate * 0.02))
        frame_count = int(np.ceil(len(audio) / frame_size))
        frame_rms = np.empty(frame_count, dtype=np.float32)
        for frame_index in range(frame_count):
            frame = audio[
                frame_index * frame_size : min(
                    len(audio), (frame_index + 1) * frame_size
                )
            ]
            frame_rms[frame_index] = np.sqrt(np.mean(np.square(frame)))
        peak_rms = float(np.max(frame_rms))
        if peak_rms <= 1e-6:
            return np.zeros(0, dtype=np.float32), 0.0, 0.0, 0.0
        active = frame_rms >= peak_rms * 10 ** (-25 / 20)
        active_indices = np.flatnonzero(active)
        if active_indices.size == 0:
            return np.zeros(0, dtype=np.float32), 0.0, 0.0, 0.0
        start_sample = int(active_indices[0]) * frame_size
        end_sample = min(
            len(audio),
            (int(active_indices[-1]) + 1) * frame_size,
        )
        trimmed = audio[start_sample:end_sample]

    if trimmed.size == 0:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0, 0.0
    frame_size = max(1, int(sample_rate * 0.02))
    frame_count = int(np.ceil(len(trimmed) / frame_size))
    frame_rms = np.empty(frame_count, dtype=np.float32)
    for frame_index in range(frame_count):
        frame = trimmed[
            frame_index * frame_size : min(
                len(trimmed), (frame_index + 1) * frame_size
            )
        ]
        frame_rms[frame_index] = np.sqrt(np.mean(np.square(frame)))

    threshold = max(10 ** (-48 / 20), float(np.max(frame_rms)) * 10 ** (-25 / 20))
    selected_active = frame_rms >= threshold
    activity_ratio = float(np.mean(selected_active))
    return (
        trimmed.astype(np.float32, copy=False),
        start_sample / sample_rate,
        end_sample / sample_rate,
        activity_ratio,
    )


def _apply_sos_filter(audio: np.ndarray, sos: np.ndarray) -> np.ndarray:
    if audio.size <= 3 * (2 * len(sos) + 1):
        return np.asarray(sosfilt(sos, audio), dtype=np.float32)
    return np.asarray(sosfiltfilt(sos, audio), dtype=np.float32)


def _bandpass_reference_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Voice reference audio must be a finite mono signal.")
    if sample_rate <= 2 * VOICE_REFERENCE_BANDPASS_HIGH_HZ:
        raise ValueError(
            f"Voice reference sample rate {sample_rate} Hz cannot support the "
            f"{VOICE_REFERENCE_BANDPASS_HIGH_HZ} Hz cleanup filter."
        )
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)

    hp_sos = butter(
        6,
        VOICE_REFERENCE_BANDPASS_LOW_HZ,
        btype="highpass",
        fs=sample_rate,
        output="sos",
    )
    lp_sos = butter(
        4,
        VOICE_REFERENCE_BANDPASS_HIGH_HZ,
        btype="lowpass",
        fs=sample_rate,
        output="sos",
    )
    filtered = _apply_sos_filter(audio, hp_sos)
    filtered = _apply_sos_filter(filtered, lp_sos)
    return np.asarray(filtered, dtype=np.float32)


def _spectral_noise_reduction(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.size < 1024:
        return audio.astype(np.float32, copy=False)
    _, _, spectrum = stft(
        audio,
        fs=sample_rate,
        nperseg=1024,
        noverlap=768,
        boundary="zeros",
    )
    magnitude = np.abs(spectrum)
    noise_floor = np.percentile(magnitude, 25, axis=1, keepdims=True)
    min_gain = 10.0 ** (-18.0 / 20.0)
    raw_gain = np.clip(
        1.0 - (1.0 - min_gain) * noise_floor / np.maximum(magnitude, 1e-8),
        min_gain,
        1.0,
    )
    frame_energy = np.sqrt(np.mean(np.square(magnitude), axis=0))
    p25_energy = float(np.percentile(frame_energy, 25))
    p90_energy = float(np.percentile(frame_energy, 90))
    if p25_energy < 0.92 * max(p90_energy, 1e-8):
        gain = raw_gain
    else:
        # Preserve stationary narrowband carriers while gating fluctuating noise bins.
        p90_bin = np.percentile(magnitude, 90, axis=1, keepdims=True)
        modulated_bins = p90_bin > 1.25 * noise_floor
        gain = np.where(modulated_bins, raw_gain, 1.0)
    _, cleaned = istft(
        spectrum * gain,
        fs=sample_rate,
        nperseg=1024,
        noverlap=768,
        input_onesided=True,
        boundary=True,
    )
    if len(cleaned) < len(audio):
        cleaned = np.pad(cleaned, (0, len(audio) - len(cleaned)))
    return np.asarray(cleaned[: len(audio)], dtype=np.float32)


def _normalize_reference_peak(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-8:
        return np.zeros_like(audio, dtype=np.float32)
    target_peak = 10 ** (VOICE_REFERENCE_PEAK_DBFS / 20.0)
    return (audio * (target_peak / peak)).astype(np.float32)


def _make_reference_audio(
    audio: np.ndarray,
    sample_rate: int,
    items: list[dict],
    segments: list[dict],
    output_dir: Path,
    background_path: Path,
) -> dict[str, dict]:
    references = {}
    speakers = sorted({item["speaker_id"] for item in items})
    output_dir.mkdir(parents=True, exist_ok=True)
    background, background_rate = read_audio_cached(background_path)
    if background_rate != sample_rate or background.shape[1] not in (1, 2):
        raise RuntimeError(
            f"Background stem must match the {sample_rate} Hz source-vocal timeline."
        )
    for speaker in tqdm(
        speakers,
        desc="Creating voice references",
        unit="speaker",
        position=1,
        leave=False,
    ):
        candidates = []
        # Two-tier reference search: strict clone-quality gates first; if no
        # clip survives (short clips, music-bed dramas), retry once with relaxed
        # gates so the speaker is cloned from their best real speech instead of
        # being sent to voice design.  The tier used is logged per speaker.
        _tier_gates = (
            ("strict", VOICE_REFERENCE_MAX_BACKGROUND_DBFS, CLONE_PURITY_THRESHOLD_DB),
            ("relaxed", VOICE_REFERENCE_RELAXED_BACKGROUND_DBFS, VOICE_REFERENCE_RELAXED_PURITY_DB),
        )
        for _tier_name, _bed_limit_db, _purity_limit_db in _tier_gates:
            candidates = []
            for segment in sorted(
                (segment for segment in segments if segment["speaker"] == speaker),
                key=lambda segment: segment["start"],
            ):
                guarded_start = float(segment["start"])
                guarded_end = float(segment["end"])
                has_overlapping_speaker = False
                for other in segments:
                    if other["speaker"] == speaker:
                        continue
                    if (
                        min(segment["end"], other["end"])
                        - max(segment["start"], other["start"])
                        > 0
                    ):
                        has_overlapping_speaker = True
                        break
                    if other["end"] <= segment["start"]:
                        guarded_start = max(
                            guarded_start,
                            float(other["end"]) + _REFERENCE_TURN_GUARD_SEC,
                        )
                    elif other["start"] >= segment["end"]:
                        guarded_end = min(
                            guarded_end,
                            float(other["start"]) - _REFERENCE_TURN_GUARD_SEC,
                        )
                if has_overlapping_speaker or guarded_end <= guarded_start:
                    continue
                if CLONE_ALIGN_REF_WITH_WHISPER:
                    # Snap the guarded window to whisper word boundaries when the
                    # item stream carries word_timestamps (re-clamp to contract).
                    try:
                        word_starts = []
                        word_ends = []
                        for _item in items:
                            _s = _time_to_seconds(_item.get("start"))
                            _e = _time_to_seconds(_item.get("end"))
                            if _e <= guarded_start or _s >= guarded_end:
                                continue
                            for _w in _item.get("word_timestamps") or []:
                                _ws = _w.get("start")
                                _we = _w.get("end")
                                if _ws is None or _we is None:
                                    continue
                                word_starts.append(float(_ws))
                                word_ends.append(float(_we))
                        if word_starts:
                            word_starts.sort()
                            word_ends.sort()
                            import bisect as _bisect

                            _idx = _bisect.bisect_left(word_starts, guarded_start)
                            for _k in range(_idx, len(word_starts)):
                                if word_starts[_k] - guarded_start <= 1.5:
                                    guarded_start = max(word_starts[_k], guarded_start)
                                    break
                            for _k in range(len(word_ends) - 1, -1, -1):
                                if guarded_end - word_ends[_k] <= 1.5:
                                    guarded_end = min(word_ends[_k], guarded_end)
                                    break
                            guarded_start = max(
                                float(segment.get("start", 0.0)), guarded_start
                            )
                            guarded_end = min(
                                float(segment.get("end", guarded_end)), guarded_end
                            )
                            if guarded_end - guarded_start < VOICE_REFERENCE_MIN_SEC:
                                guarded_start = float(segment.get("start", 0.0))
                                guarded_end = float(segment.get("end", guarded_start))
                            guarded_end = max(guarded_end, guarded_start + 1e-3)
                    except (TypeError, ValueError, AttributeError):
                        pass
                start = max(0, int(guarded_start * sample_rate))
                end = min(
                    len(audio),
                    int(
                        min(
                            guarded_end,
                            guarded_start + VOICE_REFERENCE_MAX_SEC,
                        )
                        * sample_rate
                    ),
                )
                piece = audio[start:end]
                if piece.ndim == 2:
                    piece = np.mean(piece, axis=1)
                if len(piece) == 0:
                    continue
                piece = _bandpass_reference_audio(piece, sample_rate)
                piece = _spectral_noise_reduction(piece, sample_rate)
                (
                    trimmed,
                    trim_start,
                    trim_end,
                    activity_ratio,
                ) = _trim_reference_silence(piece, sample_rate)
                piece_duration = len(trimmed) / sample_rate
                if piece_duration <= 0 or activity_ratio < 0.6:
                    continue
                trimmed_start = start + int(round(trim_start * sample_rate))
                trimmed_end = min(
                    len(audio),
                    trimmed_start + len(trimmed),
                )
                background_clip = background[trimmed_start:trimmed_end]
                if len(background_clip) != len(trimmed):
                    raise RuntimeError(
                        f"Background stem ended before the voice-reference window for {speaker}."
                    )
                voice_rms = float(np.sqrt(np.mean(np.square(trimmed))))
                bed_rms = float(
                    np.sqrt(np.mean(np.square(background_clip, dtype=np.float64)))
                )
                bed_dbfs = 20.0 * math.log10(max(bed_rms, 1e-8))
                if bed_dbfs > _bed_limit_db:
                    continue
                measured_snr_db = 20 * np.log10(
                    max(voice_rms, 1e-8) / max(bed_rms, 1e-8)
                )
                # Clone QA gate (cycle 2 stage 6): residual/bed energy must sit
                # at least CLONE_PURITY_THRESHOLD_DB below the target speech.
                # Active under quality-gated cloning (VOICE_CLONING=True).
                if measured_snr_db < _purity_limit_db:
                    continue
                selected_segment = {
                    **segment,
                    "start": start / sample_rate + trim_start,
                    "end": start / sample_rate + trim_end,
                    "clone_model_id": CLONE_MODEL_ID,
                }
                texts = _subtitle_texts_for_segment(selected_segment, speaker, items)
                if not texts:
                    continue
                score = (measured_snr_db, piece_duration)
                rms = float(np.sqrt(np.mean(np.square(trimmed))))
                rms_dbfs = 20 * np.log10(max(rms, 1e-8))
                energy_bucket = (
                    "calm"
                    if rms_dbfs <= -25.0
                    else "neutral"
                    if rms_dbfs <= -16.0
                    else "expressive"
                )
                candidates.append(
                    {
                        "segment": selected_segment,
                        "audio": trimmed,
                        "duration": piece_duration,
                        "snr_db": measured_snr_db,
                        "score": score,
                        "rms_dbfs": rms_dbfs,
                        "energy_bucket": energy_bucket,
                        "texts": texts,
                    }
                )
            if candidates:
                if _tier_name != "strict":
                    print(
                        f"[voice-reference] {speaker}: strict gates found no clip; "
                        f"using relaxed-gate reference ({len(candidates)} candidate(s)).",
                        flush=True,
                    )
                break

        # Clip cap contract: keep at most CLONE_MAX_REF_CLIPS best clips
        # (highest purity score first), then restore timeline order.
        if len(candidates) > CLONE_MAX_REF_CLIPS:
            try:
                ranked = sorted(
                    candidates,
                    key=lambda row: row.get("score", (0.0, 0.0)),
                    reverse=True,
                )
            except (TypeError, ValueError):
                ranked = candidates
            candidates = ranked[:CLONE_MAX_REF_CLIPS]
            candidates.sort(
                key=lambda row: float(row.get("segment", {}).get("start", 0.0))
            )

        if not candidates:
            if not CLONE_FALLBACK_TO_NAMED_VOICE:
                raise RuntimeError(
                    "No quality-gated reference segment survived Stage 3 and "
                    "CLONE_FALLBACK_TO_NAMED_VOICE=False."
                )
            text = " ".join(
                dict.fromkeys(
                    item["text"]
                    for item in items
                    if item.get("speaker_id") == speaker
                    and isinstance(item.get("text"), str)
                    and item["text"].strip()
                )
            )
            print(
                f"[voice-reference] WARNING: {speaker} has no usable clean speech "
                "reference; falling back to OmniVoice voice design.",
                flush=True,
            )
            references[speaker] = {
                "audio": "",
                "text": text or "natural conversational voice",
                "sample_rate": str(TTS_SAMPLE_RATE),
                "snr_score_db": "0.00",
                "continuous_seconds": "0.00",
                "rms_dbfs": "-80.00",
                "reference_tier": "instruct_only",
                "instruct_only": True,
                "use_instruct_fallback": True,
                "primary_energy": "instruct",
                "clone_model_id": CLONE_MODEL_ID,
                "energy_references": {},
            }
            continue

        # Clone QA gate (cycle 2 stage 6): embedding consistency. Each
        # candidate's timbre embedding must reach
        # CLONE_EMBEDDING_CONSISTENCY_MIN against the speaker's longest
        # (anchor) candidate. Failures are dropped; if everything drops, the
        # existing instruct-only fallback below engages. Active under
        # quality-gated cloning (VOICE_CLONING=True).
        try:
            from voice_profiles import acoustic_voice_metrics

            if candidates:
                anchor_candidate = max(candidates, key=lambda row: row["duration"])
                anchor_metrics = acoustic_voice_metrics(
                    anchor_candidate["audio"], sample_rate
                )
                anchor_embedding = anchor_metrics.get("ref_embedding")
                if isinstance(anchor_embedding, list) and anchor_embedding:
                    anchor_vector = np.asarray(anchor_embedding, dtype=np.float64)
                    anchor_norm = float(np.linalg.norm(anchor_vector))
                    consistently_kept = []
                    for candidate in candidates:
                        similarity = 0.0
                        try:
                            candidate_metrics = acoustic_voice_metrics(
                                candidate["audio"], sample_rate
                            )
                            candidate_embedding = candidate_metrics.get(
                                "ref_embedding"
                            )
                            if isinstance(candidate_embedding, list) and candidate_embedding:
                                candidate_vector = np.asarray(
                                    candidate_embedding, dtype=np.float64
                                )
                                denominator = anchor_norm * float(
                                    np.linalg.norm(candidate_vector)
                                )
                                if denominator > 0:
                                    similarity = float(
                                        np.dot(anchor_vector, candidate_vector)
                                        / denominator
                                    )
                        except Exception:
                            similarity = 0.0
                        candidate["embedding_similarity"] = round(similarity, 4)
                        if (
                            candidate is anchor_candidate
                            or similarity >= CLONE_EMBEDDING_CONSISTENCY_MIN
                        ):
                            consistently_kept.append(candidate)
                        else:
                            print(
                                f"[voice-reference] Clone QA: dropping {speaker} "
                                f"candidate (embedding similarity {similarity:.3f} "
                                f"< {CLONE_EMBEDDING_CONSISTENCY_MIN}).",
                                flush=True,
                            )
                    candidates = consistently_kept
        except Exception as exc:
            print(
                f"[voice-reference] Clone embedding QA skipped "
                f"({type(exc).__name__}: {exc}).",
                flush=True,
            )

        single_clip_candidates = [
            candidate
            for candidate in candidates
            if candidate["duration"] >= VOICE_REFERENCE_MIN_SEC
        ]
        reference_tier = "single_clip"
        selected_by_energy = {}
        needs_synthetic_differentiation = False
        if single_clip_candidates:
            for energy_bucket in ("calm", "neutral", "expressive"):
                bucket_candidates = [
                    candidate
                    for candidate in single_clip_candidates
                    if candidate["energy_bucket"] == energy_bucket
                ]
                if bucket_candidates:
                    selected_by_energy[energy_bucket] = max(
                        bucket_candidates,
                        key=lambda candidate: (
                            candidate["score"],
                            candidate["duration"],
                        ),
                    )
        else:
            clean_speech_duration = sum(
                candidate["duration"] for candidate in candidates
            )
            if clean_speech_duration < 1.2:
                selected = sorted(
                    (
                        candidate
                        for candidate in candidates
                        if candidate["duration"] >= VOICE_REFERENCE_FALLBACK_MIN_SEC
                    ),
                    key=lambda candidate: (
                        -candidate["score"][0],
                        -candidate["duration"],
                    ),
                )[:1]
                reference_tier = "minor_speaker_fallback"
                needs_synthetic_differentiation = True
            else:
                selected = _select_non_overlapping_candidates(
                    candidates,
                    VOICE_REFERENCE_FRAGMENT_MIN_SEC,
                    maximum_duration=VOICE_REFERENCE_STITCH_MAX_SEC,
                    maximum_segments=4,
                )
                reference_tier = "multi_clip"
                if len(selected) < 2:
                    selected = []
            if not selected:
                text = " ".join(
                    dict.fromkeys(
                        text
                        for candidate in candidates
                        for text in candidate["texts"]
                    )
                )
                print(
                    f"[voice-reference] WARNING: {speaker} has no reference clips "
                    "long enough for cloning; falling back to OmniVoice voice design.",
                    flush=True,
                )
                references[speaker] = {
                    "audio": "",
                    "text": text or "natural conversational voice",
                    "sample_rate": str(TTS_SAMPLE_RATE),
                    "snr_score_db": "0.00",
                    "continuous_seconds": "0.00",
                    "rms_dbfs": "-80.00",
                    "reference_tier": "instruct_only",
                    "instruct_only": True,
                    "needs_synthetic_differentiation": True,
                    "use_instruct_fallback": True,
                    "primary_energy": "instruct",
                    "energy_references": {},
                }
                continue
            if reference_tier == "minor_speaker_fallback":
                stitched_audio = selected[0]["audio"]
                stitched_duration = len(stitched_audio) / sample_rate
            else:
                stitched_audio = _stitch_reference_audio(selected, sample_rate)
                stitched_duration = len(stitched_audio) / sample_rate
            if stitched_duration < VOICE_REFERENCE_FALLBACK_MIN_SEC:
                raise RuntimeError(
                    f"Speaker {speaker} has only {stitched_duration:.2f}s of "
                    f"non-overlapping speech; at least "
                    f"{VOICE_REFERENCE_FALLBACK_MIN_SEC:.1f}s is required by the "
                    "voice-cloning model."
                )
            rms = float(np.sqrt(np.mean(np.square(stitched_audio, dtype=np.float64))))
            rms_dbfs = 20 * np.log10(max(rms, 1e-8))
            energy_bucket = (
                "calm"
                if rms_dbfs <= -25.0
                else "neutral"
                if rms_dbfs <= -16.0
                else "expressive"
            )
            snr_db = sum(candidate["snr_db"] for candidate in selected) / len(selected)
            score = (snr_db, stitched_duration)
            ordered_texts = (
                text
                for candidate in selected
                for text in candidate["texts"]
            )
            selected_by_energy[energy_bucket] = {
                "score": score,
                "segment": {
                    "speaker": speaker,
                    "start": selected[0]["segment"]["start"],
                    "end": selected[-1]["segment"]["end"],
                },
                "audio": stitched_audio,
                "duration": stitched_duration,
                "snr_db": snr_db,
                "rms_dbfs": rms_dbfs,
                "energy_bucket": energy_bucket,
                "texts": list(dict.fromkeys(ordered_texts)),
                "reference_tier": reference_tier,
                "source_clip_count": len(selected),
            }

        selected_reference = next(iter(selected_by_energy.values()))
        if (
            selected_reference["duration"] < VOICE_REFERENCE_INSTRUCT_FALLBACK_SEC
            and reference_tier != "minor_speaker_fallback"
        ):
            print(
                f"[voice-reference] WARNING: {speaker} has only "
                f"{selected_reference['duration']:.2f}s of usable speech; "
                "using OmniVoice voice-design conditioning instead of voice cloning.",
                flush=True,
            )
            references[speaker] = {
                "audio": "",
                "text": " ".join(dict.fromkeys(selected_reference["texts"])),
                "sample_rate": str(TTS_SAMPLE_RATE),
                "snr_score_db": f"{selected_reference['snr_db']:.2f}",
                "continuous_seconds": f"{selected_reference['duration']:.2f}",
                "rms_dbfs": f"{selected_reference['rms_dbfs']:.2f}",
                "reference_tier": "instruct_only",
                "instruct_only": True,
                "needs_synthetic_differentiation": True,
                "use_instruct_fallback": True,
                "primary_energy": "instruct",
                "energy_references": {},
            }
            continue

        energy_references = {}
        for energy_bucket, candidate in selected_by_energy.items():
            reference_audio = _normalize_reference_peak(candidate["audio"])
            duration = candidate["duration"]
            snr_db = candidate["snr_db"]
            rms_dbfs = candidate["rms_dbfs"]
            reference_tier = candidate.get("reference_tier", "single_clip")
            source_clip_count = candidate.get("source_clip_count", 1)
            _validate_reference_duration(speaker, duration, reference_tier)
            if snr_db < VOICE_REFERENCE_SNR_WARNING_DB:
                print(
                    f"[voice-reference] WARNING: {speaker} selected reference has "
                    f"low vocal-to-background SNR ({snr_db:.1f} dB).",
                    flush=True,
                )
            texts = candidate["texts"]
            ref_path = output_dir / f"ref_{speaker}_{energy_bucket}.wav"
            sf.write(str(ref_path), reference_audio, sample_rate, subtype="PCM_16")
            normalized_path = output_dir / f"ref_{speaker}_{energy_bucket}_24k.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(ref_path),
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
                    f"FFmpeg did not create the normalized reference for {speaker}."
                )
            validate_ffmpeg_output(normalized_path)
            resampled_audio, resampled_rate = sf.read(
                str(normalized_path),
                dtype="float32",
                always_2d=False,
            )
            if resampled_rate == TTS_SAMPLE_RATE and resampled_audio.ndim == 1 and resampled_audio.size:
                cleaned_24k = _bandpass_reference_audio(resampled_audio, TTS_SAMPLE_RATE)
                if float(np.max(np.abs(cleaned_24k))) > 1e-8:
                    cleaned_24k = _normalize_reference_peak(cleaned_24k)
                sf.write(str(normalized_path), cleaned_24k, TTS_SAMPLE_RATE, subtype="PCM_16")
            reference_info = sf.info(str(normalized_path))
            if (
                reference_info.samplerate != TTS_SAMPLE_RATE
                or reference_info.channels != 1
                or not VOICE_REFERENCE_FALLBACK_MIN_SEC
                <= reference_info.duration
                <= VOICE_REFERENCE_MAX_SEC
            ):
                raise RuntimeError(
                    f"Normalized voice reference for {speaker} is invalid "
                    f"(rate={reference_info.samplerate}, channels={reference_info.channels}, "
                    f"duration={reference_info.duration:.2f}s)."
                )
            text = " ".join(dict.fromkeys(texts))
            if not text:
                raise RuntimeError(
                    f"Could not match source subtitle text to reference for {speaker}."
                )
            energy_references[energy_bucket] = {
                "audio": str(normalized_path),
                "text": text,
                "sample_rate": str(TTS_SAMPLE_RATE),
                "clone_purity_threshold_db": CLONE_PURITY_THRESHOLD_DB,
                "clone_embedding_consistency_min": CLONE_EMBEDDING_CONSISTENCY_MIN,
                "clone_embedding_similarity": candidate.get(
                    "embedding_similarity"
                ),
                "snr_score_db": f"{snr_db:.2f}",
                "continuous_seconds": f"{duration:.2f}",
                "rms_dbfs": f"{rms_dbfs:.2f}",
                "reference_tier": reference_tier,
                "source_clip_count": source_clip_count,
                "needs_synthetic_differentiation": needs_synthetic_differentiation,
            }

        primary_bucket = (
            "neutral" if "neutral" in energy_references else next(iter(energy_references))
        )
        primary = energy_references[primary_bucket]
        references[speaker] = {
            **primary,
            "energy_references": energy_references,
            "primary_energy": primary_bucket,
            "needs_synthetic_differentiation": needs_synthetic_differentiation,
        }
    return references


def run(
    srt_path: Path,
    dry_vocals_path: Path,
    *,
    reference_vocals_path: Path | None = None,
    background_path: Path,
) -> tuple[list[dict], dict[str, dict]]:
    stage_dir = STAGE_DIRS["diarization"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Set HF_TOKEN in Kaggle Secrets and accept the pyannote/speaker-diarization-community-1 model terms."
        )
    items = parse_srt(srt_path)
    audio, sample_rate = read_audio_cached(
        dry_vocals_path,
        expected_sample_rate=AUDIO_RATE,
    )
    audio = sanitize_audio_array(audio, channels=2)
    if sample_rate != AUDIO_RATE:
        print(
            f"AUDIO_REALISM_WARNING: Expected {AUDIO_RATE} Hz vocals, got "
            f"{sample_rate} Hz; continuing with the decoded stem.",
            flush=True,
        )
    try:
        diarization_audio = _resample_diarization_audio(audio, sample_rate)
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: Diarization resampling failed; using bounded silence: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        diarization_audio = np.zeros(DIARIZATION_SAMPLE_RATE, dtype=np.float32)
    midpoint = len(diarization_audio) // 2
    overlap_samples = int(DIARIZATION_OVERLAP_SEC * DIARIZATION_SAMPLE_RATE)
    bounds = (
        (0, min(len(diarization_audio), midpoint + overlap_samples)),
        (max(0, midpoint - overlap_samples), len(diarization_audio)),
    )
    chunks = []
    for index, (start, end) in enumerate(
        tqdm(bounds, desc="Preparing diarization chunks", unit="chunk", position=1, leave=False)
    ):
        chunk_path = stage_dir / f"diar_chunk{index}.wav"
        sf.write(
            str(chunk_path),
            diarization_audio[start:end],
            DIARIZATION_SAMPLE_RATE,
            subtype="PCM_16",
        )
        chunks.append((chunk_path, start / DIARIZATION_SAMPLE_RATE))
    output_paths = (stage_dir / "diar0.json", stage_dir / "diar1.json")
    try:
        run_gpu_workers(
            _diarization_worker,
            (
                (0, str(chunks[0][0]), chunks[0][1], str(output_paths[0])),
                (1, str(chunks[1][0]), chunks[1][1], str(output_paths[1])),
            ),
            description="Diarization GPU workers",
        )
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: Diarization GPU workers failed; continuing "
            f"with spk1 fallback: {type(exc).__name__}: {exc}",
            flush=True,
        )
        for output_path in output_paths:
            try:
                output_path.write_text("[]", encoding="utf-8")
            except Exception:
                pass

    def _safe_segments(output_path: Path) -> list[dict]:
        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            return [row for row in loaded if isinstance(row, dict)] if isinstance(loaded, list) else []
        except Exception as exc:
            print(
                f"AUDIO_REALISM_WARNING: Could not load {output_path.name}; using []: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return []

    midpoint_sec = midpoint / DIARIZATION_SAMPLE_RATE
    try:
        segments = _merge_speaker_labels(
            _safe_segments(output_paths[0]),
            _safe_segments(output_paths[1]),
            max(0.0, midpoint_sec - DIARIZATION_OVERLAP_SEC),
            midpoint_sec + DIARIZATION_OVERLAP_SEC,
        )
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Speaker-label merge failed; using []: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        segments = []
    _stage3_turn_report: dict = {"status": "not_run"}
    try:
        from episode_diarization import smooth_micro_turns

        segments, _stage3_turn_report = smooth_micro_turns(segments)
    except Exception as exc:
        _stage3_turn_report = {
            "status": f"fallback:{type(exc).__name__}",
        }
        print(
            f"AUDIO_REALISM_WARNING: Micro-turn smoothing skipped "
            f"({type(exc).__name__}: {exc}); using raw turns.",
            flush=True,
        )
    write_json(stage_dir / "speaker_segments.json", segments)
    _assign_speakers(items, segments)
    _validate_character_voice_limit(items)
    reference_audio = audio
    if reference_vocals_path is not None and not VOICE_CLONING:
        print(
            "AUDIO_REALISM_WARNING: VOICE_CLONING=False; skipping all source-vocal "
            "reference construction and using named TTS voices only.",
            flush=True,
        )
    elif reference_vocals_path is not None:
        try:
            reference_audio, reference_rate = sf.read(
                str(reference_vocals_path),
                dtype="float32",
                always_2d=True,
            )
            reference_audio = sanitize_audio_array(reference_audio, channels=2)
            if reference_rate != sample_rate or len(reference_audio) != len(audio):
                raise RuntimeError("reference stem rate/duration mismatch")
        except Exception as exc:
            print(
                "AUDIO_REALISM_WARNING: Reference vocal stem is unusable; using "
                f"the dry vocal stem: {type(exc).__name__}: {exc}",
                flush=True,
            )
            reference_audio = audio
    for item in items:
        try:
            start = max(0, int(float(item["start"]) * sample_rate))
            end = min(len(reference_audio), int(float(item["end"]) * sample_rate))
            segment_audio = sanitize_audio_array(reference_audio[start:end], channels=2)
            rms = (
                float(np.sqrt(np.mean(np.square(segment_audio, dtype=np.float64))))
                if len(segment_audio)
                else 0.0
            )
            item["source_vocal_rms_dbfs"] = round(20 * np.log10(max(rms, 1e-8)), 2)
        except Exception as exc:
            item["source_vocal_rms_dbfs"] = -80.0
            print(
                f"AUDIO_REALISM_WARNING: Could not measure source-vocal RMS for one line: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    no_clone_references = {
        "voice_cloning_disabled": {
            "reference_tier": "disabled",
            "voice_cloning": False,
            "reason": "VOICE_CLONING=False; named Maya2 voices are used",
        }
    }
    if not VOICE_CLONING:
        references = no_clone_references
    else:
        try:
            references = _make_reference_audio(
                reference_audio,
                sample_rate,
                items,
                segments,
                stage_dir,
                background_path=background_path,
            )
        except Exception as exc:
            print(
                "AUDIO_REALISM_WARNING: Voice-reference construction failed; "
                f"continuing without cloning: {type(exc).__name__}: {exc}",
                flush=True,
            )
            references = no_clone_references


    # Round-15 engine 3 (additive, gated): inner-monologue / off-camera VO
    # tags - source room decay (rt60_proxy < 0.22 s from Stage 1's room
    # reverb profile) AND zero visible talking faces (visual_diarization
    # cues when already present).  Candidates without face evidence stay
    # untagged and are finalized when the visual pass completes (Stage 6
    # entry).  Failure = no tags, exact base behaviour.
    try:
        from config import ENABLE_VOICEOVER_INTIMACY_FILTER as _tr15_vo_on
        if _tr15_vo_on:
            from stage2_9_theatrical_plus import (
                rt60_from_profile as _tr15_rt60,
                tag_inner_monologue as _tr15_tagvo,
            )
            _tr15_rt = None
            try:
                _rp = STAGE_DIRS["separation"] / "room_reverb_profile.json"
                if _rp.is_file():
                    _tr15_rt = _tr15_rt60(json.loads(_rp.read_text(encoding="utf-8")))
            except Exception:
                _tr15_rt = None
            _tr15_faces = None
            try:
                from config import OUTPUT_ROOT as _tr15_out_root
                _vp = Path(_tr15_out_root) / "visual_diarization.json"
                if _vp.is_file():
                    _vdata = json.loads(_vp.read_text(encoding="utf-8"))
                    _cues = (_vdata or {}).get("cues") if isinstance(_vdata, dict) else None
                    _cues = _cues if isinstance(_cues, list) else []
                    _tr15_faces = {
                        int(c.get("index", -1)): c
                        for c in _cues
                        if isinstance(c, dict) and int(c.get("index", -1)) >= 0
                    }
            except Exception:
                _tr15_faces = None
            _tr15_vo_report = _tr15_tagvo(items, _tr15_rt, _tr15_faces)
            _tr15_tag_file = {}
            for _it in items:
                try:
                    _idx = str(int(_it.get("index", -1)))
                except (TypeError, ValueError):
                    continue
                _row = (_tr15_vo_report.get("tags") or {}).get(_idx, {})
                _tr15_tag_file[_idx] = {
                    "start": float(_it.get("start", 0.0) or 0.0),
                    "end": float(_it.get("end", 0.0) or 0.0),
                    "inner_monologue_vo": bool(_row.get("inner_monologue_vo")),
                    "rt60_ok": bool(_row.get("rt60_ok")),
                    "rt60_proxy": _row.get("rt60_proxy"),
                    "face_evidence": bool(_row.get("face_evidence")),
                }
                if _row.get("inner_monologue_vo"):
                    _it["inner_monologue_vo"] = True
            write_json(
                stage_dir / "voiceover_tags.json",
                {"rt60_proxy": _tr15_rt, "tags": _tr15_tag_file},
            )
            print(
                f"Round-15 inner-monologue tags: "
                f"{_tr15_vo_report.get('count', 0)} line(s) "
                f"(rt60_proxy={_tr15_rt}).",
                flush=True,
            )
    except Exception as exc:
        print(
            f"WARNING: Round-15 inner-monologue tagging failed "
            f"({type(exc).__name__}: {exc}); Stage 8 keeps the full room send.",
            flush=True,
        )

    # Round-21 engine 3 (additive, gated): propagate per-cue gaze
    # orientations onto the speaker lines (consumed by Stage 5 prompts;
    # the diarization-dir map also feeds Stage 8's turned-away roll-off).
    try:
        from config import ENABLE_ADDRESSEE_GAZE_TRACKING as _tr21_gaze3_on

        if _tr21_gaze3_on:
            from deep_research_realism import (
                load_gaze_orientation_map as _tr21_gaze_rows3,
            )

            _tr21_gmap3 = {
                str(_r.get("index")): _r for _r in _tr21_gaze_rows3()
            }
            _tr21_tagged3 = 0
            for _tr21_item3 in items or []:
                if not isinstance(_tr21_item3, dict):
                    continue
                _tr21_row3 = _tr21_gmap3.get(str(_tr21_item3.get("index")))
                if _tr21_row3:
                    _tr21_item3["gaze_orientation"] = str(
                        _tr21_row3.get("gaze_orientation") or "unknown"
                    )
                    _tr21_item3["head_yaw_ratio"] = _tr21_row3.get(
                        "head_yaw_ratio", 0.0
                    )
                    _tr21_tagged3 += 1
            if _tr21_tagged3:
                print(
                    f"Round-21 gaze tracking: {_tr21_tagged3} speaker "
                    "line(s) carry a gaze orientation.",
                    flush=True,
                )
    except Exception as _tr21_gaze3_exc:
        print(
            f"WARNING: Round-21 gaze annotation failed "
            f"({type(_tr21_gaze3_exc).__name__}: {_tr21_gaze3_exc}); "
            "lines keep no orientation.",
            flush=True,
        )
    write_json(stage_dir / "speaker_lines.json", items)
    write_json(stage_dir / "speaker_references.json", references)
    # Round-13 crosstalk weaving (additive, gated): persist Stage 3's
    # different-speaker overlap intervals for the Stage 7 bounded-interrupt
    # engine (absent file = engine stays off, exact pre-Round-13 behaviour).
    try:
        from config import ENABLE_CROSSTALK_WEAVING as _tr13_crosstalk_on
        if _tr13_crosstalk_on:
            _tr13_overlaps = []
            _tr13_segs = [s for s in segments if isinstance(s, dict)]
            for _i in range(len(_tr13_segs)):
                for _j in range(_i + 1, len(_tr13_segs)):
                    _a, _b = _tr13_segs[_i], _tr13_segs[_j]
                    _sa = str(_a.get("speaker") or _a.get("speaker_id") or "")
                    _sb = str(_b.get("speaker") or _b.get("speaker_id") or "")
                    if not _sa or not _sb or _sa == _sb:
                        continue
                    try:
                        _s0 = max(float(_a.get("start", -1.0)), float(_b.get("start", -1.0)))
                        _e0 = min(float(_a.get("end", -1.0)), float(_b.get("end", -1.0)))
                    except (TypeError, ValueError):
                        continue
                    if _e0 - _s0 > 0.05:
                        _tr13_overlaps.append(
                            {
                                "start": round(_s0, 3),
                                "end": round(_e0, 3),
                                "speakers": sorted({_sa, _sb}),
                            }
                        )
            _tr13_overlaps.sort(key=lambda r: r["start"])
            write_json(stage_dir / "overlap_intervals.json", _tr13_overlaps)
    except Exception as exc:
        print(
            f"WARNING: Round-13 overlap_intervals writer failed "
            f"({type(exc).__name__}: {exc}); continuing without it.",
            flush=True,
        )
    write_json(stage_dir / "diarization.json", segments)
    try:
        from episode_diarization import (
            compute_overlap_intervals,
            is_interval_overlap_free,
        )

        write_json(
            stage_dir / "stage3_diarization.json",
            {
                "version": 1,
                "turns": segments,
                "overlap_intervals": compute_overlap_intervals(segments),
                "overlap_free": is_interval_overlap_free(segments),
                "smoothing": _stage3_turn_report,
            },
        )
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: stage3_diarization.json not written "
            f"({type(exc).__name__}: {exc}).",
            flush=True,
        )
    for chunk_path, _ in chunks:
        chunk_path.unlink(missing_ok=True)
    return items, references
