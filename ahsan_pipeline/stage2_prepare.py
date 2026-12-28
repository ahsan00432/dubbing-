from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from config import AUDIO_RATE, STAGE_DIRS
from utils_gpu import sanitize_audio_array


def run(vocals_path: Path) -> Path:
    if not vocals_path.is_file() or vocals_path.stat().st_size <= 1024:
        raise RuntimeError(f"Stage 1 vocal stem is missing or empty: {vocals_path}")
    audio, sample_rate = sf.read(
        str(vocals_path),
        dtype="float32",
        always_2d=True,
    )
    if sample_rate != AUDIO_RATE or not len(audio):
        raise RuntimeError(
            f"Stage 1 vocal stem must contain audio at {AUDIO_RATE} Hz "
            f"(rate={sample_rate}, samples={len(audio)})."
        )
    if not np.isfinite(audio).all():
        print(
            f"WARNING: Replacing non-finite samples in Stage 1 vocal stem: {vocals_path}",
            flush=True,
        )
    audio = sanitize_audio_array(audio, channels=2)
    output = STAGE_DIRS["prepare"] / "dry_vocals.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), audio, AUDIO_RATE, subtype="PCM_16")
    if not output.is_file() or output.stat().st_size <= 1024:
        raise RuntimeError(f"Stage 2 did not produce a valid vocal stem: {output}")
    # Round-15 engine 1 (additive, gated): detect sustained harmonic
    # singing / poetry recitation / liturgical chant on the Stage-1 vocal
    # stem and persist preserve ranges for Stage 5/6 (TTS skip) and Stage 9
    # (0 dB original-vocal passthrough).  Failure = no ranges, exact base.
    try:
        from config import ENABLE_CHANT_SINGING_PASSTHROUGH as _tr15_chant_on
        if _tr15_chant_on:
            from stage2_9_theatrical_plus import detect_chant_singing
            from utils_gpu import write_json as _tr15_wj
            _tr15_chant = detect_chant_singing(audio, sample_rate)
            _tr15_wj(STAGE_DIRS["prepare"] / "chant_preserve.json", _tr15_chant)
            print(
                f"Round-15 chant preservation: {_tr15_chant.get('count', 0)} "
                f"melodic span(s) flagged "
                f"({_tr15_chant.get('total_preserved_seconds', 0.0)}s).",
                flush=True,
            )
    except Exception as exc:
        print(
            f"WARNING: Round-15 chant detection failed "
            f"({type(exc).__name__}: {exc}); no chant passthrough ranges.",
            flush=True,
        )
    # Round-18 engine 4 (additive, gated): episode energy calibration -
    # 20th-percentile noise floor + 75th-percentile active vocal RMS
    # feeding the adaptive chant/crowd thresholds downstream.
    try:
        from config import ENABLE_ADAPTIVE_AUDIO_THRESHOLDS as _tr18_cal_on

        if _tr18_cal_on:
            from runtime_stability_plus import (
                episode_energy_calibration as _tr18_ecal,
            )

            _tr18_cal = _tr18_ecal(audio, sample_rate)
            if _tr18_cal:
                from utils_gpu import write_json as _tr18_cal_wj

                _tr18_cal_wj(
                    STAGE_DIRS["prepare"] / "episode_energy_calib.json",
                    _tr18_cal,
                )
                print(
                    f"Round-18 energy calibration: noise floor "
                    f'{_tr18_cal["noise_floor_db"]} dBFS, active RMS '
                    f'{_tr18_cal["active_rms_db"]} dBFS, chant gate '
                    f'{_tr18_cal["chant_gate_db"]} dBFS.',
                    flush=True,
                )
    except Exception as exc:
        print(
            f"WARNING: Round-18 energy calibration failed "
            f"({type(exc).__name__}: {exc}); static thresholds kept.",
            flush=True,
        )
    # Round-16 engines 1+3 (additive, gated): hard acoustic scene cuts
    # (spectral flux > 3.5x rolling median inside >= 1.2 s dialogue
    # pauses) for Stage 8/9 tail fencing, plus bilabial / open-vowel
    # lip anchors for Stage 5's lexical choice.  Failure = exact base.
    try:
        from config import (
            ENABLE_SCENE_CUT_ACOUSTIC_RESET as _tr16_cut_on,
            ENABLE_LIP_ANCHOR_LEXICAL_CHOICE as _tr16_lip_on,
        )
        from utils_gpu import write_json as _tr16_wj
        if _tr16_cut_on:
            from stage2_9_cinematic_finish import (
                detect_dialogue_pauses as _tr16_pauses,
                pair_cuts_with_pauses as _tr16_pair,
                spectral_flux_cut_times as _tr16_flux,
            )
            _tr16_bg_path = STAGE_DIRS["separation"] / "no_vocals.wav"
            if _tr16_bg_path.is_file():
                _tr16_bg, _tr16_bgr = sf.read(
                    str(_tr16_bg_path), dtype="float32", always_2d=True
                )
                _tr16_cuts = _tr16_flux(_tr16_bg, int(_tr16_bgr) or sample_rate)
                _tr16_bounds = _tr16_pair(
                    _tr16_cuts, _tr16_pauses(audio, sample_rate)
                )
                _tr16_wj(
                    STAGE_DIRS["prepare"] / "scene_boundaries.json",
                    {"boundaries": _tr16_bounds, "count": len(_tr16_bounds)},
                )
                print(
                    f"Round-16 scene cuts: {len(_tr16_bounds)} hard boundary(ies) "
                    f"from {len(_tr16_cuts)} flux candidate(s).",
                    flush=True,
                )
        if _tr16_lip_on:
            from stage2_9_cinematic_finish import detect_lip_anchors as _tr16_lips
            _tr16_la = _tr16_lips(audio, sample_rate)
            _tr16_wj(STAGE_DIRS["prepare"] / "lip_anchors.json", _tr16_la)
            print(
                f"Round-16 lip anchors: {_tr16_la.get('count', 0)} visual "
                "anchor point(s) tagged.",
                flush=True,
            )
    except Exception as _tr16_exc:
        print(
            f"WARNING: Round-16 stage2 cinematic detection failed "
            f"({type(_tr16_exc).__name__}: {_tr16_exc}); no scene/lip artifacts.",
            flush=True,
        )
    # Round-17 engine 2 (additive, gated): turn-taking reaction
    # latency & momentum - measure the ORIGINAL inter-turn gaps across
    # speaker changes (exact Stage 3 diarization when present on the
    # resume path, speech-island/timbre proxy on the first pass) so
    # Stage 7 can snap rapid rebuttals (30-80 ms) and protect heavy
    # dramatic silences (0.6-1.4 s).
    try:
        from config import ENABLE_TURN_TAKING_MOMENTUM as _tr17_mom_on
        if _tr17_mom_on:
            from config import STAGE_DIRS as _tr17_dirs
            from stage2_9_actor_realism import measure_turn_taking as _tr17_tt
            from utils_gpu import write_json as _tr17_wj
            _tr17_turns = _tr17_tt(output, 48000)
            _tr17_wj(
                Path(_tr17_dirs["prepare"]) / "turn_taking.json",
                _tr17_turns,
            )
            print(
                f"Round-17 turn-taking momentum: "
                f"{_tr17_turns.get('count', 0)} speaker-change rows "
                f"({_tr17_turns.get('source', 'none')}).",
                flush=True,
            )
    except Exception as _tr17_exc:
        print(
            f"WARNING: Round-17 turn-taking momentum failed "
            f"({type(_tr17_exc).__name__}: {_tr17_exc}); no latency map.",
            flush=True,
        )
    # Round-20 engine 1 (additive, gated): source-side backchannel candidates
    # - reactive micro-turns (<= 0.65 s) that sit right after/overlapping
    # another speaker's >= 2.0 s monologue, from Stage 3 diarization when it
    # is present on the resume path (Stage 5 confirms against the text).
    try:
        from config import ENABLE_BACKCHANNEL_REACTIONS as _tr20_bc2
        if _tr20_bc2:
            import json as _tr20_json2
            from config import STAGE_DIRS as _tr20_dirs2
            from broadcast_polish_realism import (
                detect_backchannel_candidates as _tr20_det2,
            )
            from utils_gpu import write_json as _tr20_wj2
            _tr20_segs2 = []
            _tr20_dia2 = Path(_tr20_dirs2["diarization"]) / "diarization.json"
            if _tr20_dia2.is_file():
                try:
                    _tr20_data2 = _tr20_json2.loads(
                        _tr20_dia2.read_text(encoding="utf-8")
                    )
                    if isinstance(_tr20_data2, list):
                        _tr20_segs2 = [
                            r for r in _tr20_data2 if isinstance(r, dict)
                        ]
                except Exception:
                    _tr20_segs2 = []
            _tr20_cands2 = _tr20_det2(_tr20_segs2)
            _tr20_wj2(
                Path(_tr20_dirs2["prepare"]) / "backchannel_candidates.json",
                {"candidates": _tr20_cands2, "source": "diarization"},
            )
            print(
                f"Round-20 backchannel candidates: {len(_tr20_cands2)} "
                "reactive turn window(s) tagged.",
                flush=True,
            )
    except Exception as _tr20_bc2_exc:
        print(
            f"WARNING: Round-20 backchannel candidate detection failed "
            f"({type(_tr20_bc2_exc).__name__}: {_tr20_bc2_exc}); Stage 5 "
            "self-detects from row timing.",
            flush=True,
        )
    # Round-21 engine 2 (additive, gated): acoustic rhetorical-prosody
    # tagger - F0 pitch-range compression, fall-rise intensity contour
    # and final lengthening tag each utterance (rhetorical_question /
    # bitter_sarcasm / urgent_warning / solemn_oath / neutral) so
    # Stages 5/6 preserve subtext instead of translating sarcasm literally.
    try:
        from config import ENABLE_RHETORICAL_PROSODY_TAGGER as _tr21_rh2
        if _tr21_rh2:
            import json as _tr21_json2
            from deep_research_realism import (
                speech_intervals_from_audio as _tr21_si2,
                tag_rhetorical_prosody_rows as _tr21_tag2,
            )
            from utils_gpu import write_json as _tr21_wj2
            _tr21_segs2 = []
            _tr21_source2 = "speech_islands"
            _tr21_dia2 = Path(STAGE_DIRS["diarization"]) / "diarization.json"
            if _tr21_dia2.is_file():
                try:
                    _tr21_data2 = _tr21_json2.loads(_tr21_dia2.read_text(encoding="utf-8"))
                    if isinstance(_tr21_data2, list):
                        _tr21_segs2 = [r for r in _tr21_data2 if isinstance(r, dict)]
                        _tr21_source2 = "diarization"
                except Exception:
                    _tr21_segs2 = []
            if not _tr21_segs2:
                _tr21_segs2 = _tr21_si2(audio, sample_rate)
            _tr21_tags2 = _tr21_tag2(audio, sample_rate, _tr21_segs2)
            _tr21_wj2(
                STAGE_DIRS["prepare"] / "rhetorical_prosody_tags.json",
                {"tags": _tr21_tags2, "count": len(_tr21_tags2), "source": _tr21_source2},
            )
            print(
                f"Round-21 rhetorical prosody tags: {len(_tr21_tags2)} "
                f"utterance(s) tagged (source={_tr21_source2}).",
                flush=True,
            )
    except Exception as _tr21_rh2_exc:
        print(
            f"WARNING: Round-21 rhetorical prosody tagging failed "
            f"({type(_tr21_rh2_exc).__name__}: {_tr21_rh2_exc}); lines keep "
            "neutral delivery.",
            flush=True,
        )
    return output

