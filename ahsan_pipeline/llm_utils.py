from __future__ import annotations

import unicodedata
import math
import re
import time


_TURKISH_HOSTILE_CUES = (
    "lan",
    "ulan",
    "serefsiz",
    "kopek",
    "geber",
    "defol",
    "haddini bil",
    "alcak",
    "hain",
    "sus",
)


def _normalize_hostile_cue_text(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).casefold()
    folded = folded.translate(str.maketrans({"ı": "i", "ş": "s", "ğ": "g"}))
    return "".join(
        character
        for character in folded
        if not unicodedata.combining(character)
    )


def hostile_source_cues(text: str) -> list[str]:
    normalized = _normalize_hostile_cue_text(text)
    return [
        cue
        for cue in _TURKISH_HOSTILE_CUES
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", normalized)
    ]


def infer_addressee(items: list[dict], index: int) -> str | None:
    item = items[index]
    speaker = str(item.get("speaker_id") or "")
    explicit = item.get("addressed_speaker_id")
    if explicit and str(explicit) != speaker:
        return str(explicit)
    start = float(item.get("start", 0.0))
    for candidate in reversed(items[:index]):
        if start - float(candidate.get("end", start)) > 8.0:
            break
        candidate_speaker = str(candidate.get("speaker_id") or "")
        if candidate_speaker and candidate_speaker != speaker:
            return candidate_speaker
    for candidate in items[index + 1 : index + 4]:
        if float(candidate.get("start", start)) - float(item.get("end", start)) > 8.0:
            break
        candidate_speaker = str(candidate.get("speaker_id") or "")
        if candidate_speaker and candidate_speaker != speaker:
            return candidate_speaker
    return None


def build_rolling_scene_context(
    items: list[dict],
    profiles: dict[str, dict],
    translations_by_id: dict[int, dict | str],
    index: int,
    *,
    pronoun_register_locks: dict[str, dict] | None = None,
) -> dict:
    if not 0 <= index < len(items):
        raise IndexError(f"Dialogue index {index} is outside the scene.")

    def speaker_details(item: dict) -> dict:
        speaker_id = str(item.get("speaker_id") or "spk1")
        profile = profiles.get(speaker_id, {})
        return {
            "speaker_id": speaker_id,
            "gender": profile.get(
                "gender_presentation",
                profile.get("detected_gender", "unknown"),
            ),
            "age_bracket": profile.get(
                "age_bracket",
                profile.get("age_range", profile.get("age", "unknown")),
            ),
        }

    previous_turns = []
    for item in items[max(0, index - 5) : index]:
        turn_id = int(item["index"])
        translated = translations_by_id.get(turn_id)
        if isinstance(translated, dict):
            translated_text = translated.get("translation")
        else:
            translated_text = translated
        if not isinstance(translated_text, str) or not translated_text.strip():
            # Context only: a preceding turn that another worker has not
            # finished yet is passed as source text, never as an error.
            previous_turns.append(
                {
                    "subtitle_id": turn_id,
                    "source_dialogue": item["text"],
                    "translation_pending": True,
                    **speaker_details(item),
                }
            )
            continue
        previous_turns.append(
            {
                "subtitle_id": turn_id,
                "source_dialogue": item["text"],
                "translated_dialogue": translated_text,
                **speaker_details(item),
            }
        )

    upcoming_turns = [
        {
            "subtitle_id": int(item["index"]),
            "source_dialogue": item["text"],
            **speaker_details(item),
        }
        for item in items[index + 1 : index + 3]
    ]

    locks = dict(pronoun_register_locks or {})
    if "scene_id" not in items[index]:
        for speaker_id, profile in profiles.items():
            speaker_locks = profile.get("speaker_to_speaker_registers", {})
            if isinstance(speaker_locks, dict):
                for addressee, lock in speaker_locks.items():
                    if isinstance(lock, dict):
                        locks.setdefault(f"{speaker_id} -> {addressee}", lock)
    item_locks = items[index].get("pronoun_register_lock", {})
    if isinstance(item_locks, dict):
        locks.update(item_locks)
    return {
        "previous_dialogue_turns": previous_turns,
        "upcoming_source_dialogue": upcoming_turns,
        "pronoun_register_lock": locks,
    }


def infer_pronoun_register(text: str, target_language: str) -> str | None:
    language = target_language.casefold()
    if language in {"ur", "urdu"}:
        forms = (
            ("respectful", ("آپ",)),
            ("intimate", ("تو", "تیری", "تجھے")),
            ("familiar", ("تم", "تمہاری", "تمہیں")),
        )
    elif language in {"hi", "hindi"}:
        forms = (
            ("respectful", ("आप",)),
            ("intimate", ("तू", "तेरी", "तुझे")),
            ("familiar", ("तुम", "तुम्हारी", "तुम्हें")),
        )
    else:
        return None
    for register, pronouns in forms:
        if any(pronoun in text for pronoun in pronouns):
            return register
    return None


def estimate_syllables(text: str, language: str) -> int:
    language = language.casefold()
    if language in {"hi", "hindi"}:
        nuclei = sum(
            "DEVANAGARI" in unicodedata.name(character, "")
            and (
                "VOWEL" in unicodedata.name(character, "")
                or "SIGN CANDRABINDU" in unicodedata.name(character, "")
                or "SIGN ANUSVARA" in unicodedata.name(character, "")
            )
            for character in text
        )
    elif language in {"ur", "urdu"}:
        nuclei = sum(character in "اآوؤییے" for character in text)
    else:
        vowels = "aeiouyAEIOUY"
        nuclei = 0
        in_nucleus = False
        for character in text:
            is_vowel = character in vowels
            if is_vowel and not in_nucleus:
                nuclei += 1
            in_nucleus = is_vowel
    return max(1, nuclei)


def translation_character_budget(
    source_text: str,
    duration_seconds: float,
    target_language: str,
) -> dict[str, int | float]:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError(
            f"Dialogue duration must be finite and positive, got {duration_seconds}."
        )
    source_characters = len(source_text)
    return {
        "duration_seconds": duration_seconds,
        "target_chars": source_characters,
        "min_chars": math.ceil(source_characters * 0.90),
        "max_chars": int(source_characters * 1.10),
        "condensation_limit": int(source_characters * 1.12),
        "source_syllable_estimate": estimate_syllables(source_text, target_language),
    }


def _is_revision_not_found(exc: BaseException) -> bool:
    """True when exc is huggingface_hub's RevisionNotFoundError.

    Matched by imported class when available, else by class name, so it
    works without a hard huggingface_hub dependency at import time.
    """
    try:
        from huggingface_hub.errors import RevisionNotFoundError

        if isinstance(exc, RevisionNotFoundError):
            return True
    except Exception:
        pass
    return type(exc).__name__ == "RevisionNotFoundError"


def _load_with_revision_fallback(loader, model_id: str, revision, **kwargs):
    """``loader.from_pretrained`` with one retry at ``revision=None``.

    A pinned Hub commit can vanish when a repo history is rewritten
    (RevisionNotFoundError / HTTP 404); retrying against the default
    branch keeps model loading alive. Re-raises the original error when
    revision is already None or the failure is not a missing revision.
    """
    try:
        return loader.from_pretrained(model_id, revision=revision, **kwargs)
    except Exception as exc:
        if revision is None or not _is_revision_not_found(exc):
            raise
        return loader.from_pretrained(model_id, revision=None, **kwargs)


def load_model(
    model_id: str,
    *,
    device_map: str | dict = "auto",
    revision: str | None = None,
    load_in_4bit: bool = True,
    max_memory: dict | None = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = _load_with_revision_fallback(
        AutoTokenizer,
        model_id,
        revision,
        trust_remote_code=True,
    )
    quantization = None
    if load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    _model_load_kwargs = {
        "device_map": device_map,
        "quantization_config": quantization,
        "torch_dtype": torch.float16,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    _visible_devices = 1
    try:
        _cuda_mod = getattr(torch, "cuda", None)
        if _cuda_mod is not None:
            _visible_devices = max(1, int(_cuda_mod.device_count() or 1))
    except Exception:
        _visible_devices = 1

    def _filter_max_memory(_caps):
        _filtered = {}
        for _k, _v in dict(_caps).items():
            if _k == "cpu" or (
                isinstance(_k, int) and 0 <= _k < _visible_devices
            ):
                _filtered[_k] = _v
        return _filtered

    if device_map == "balanced":
        # VRAM fix: ONE Qwen3-14B sharded across the VISIBLE GPUs with
        # hard caps (~5.5 GiB/GPU at 4-bit) instead of a full copy per
        # worker. Cap keys must only name visible devices: accelerate
        # calls torch.cuda.memory_reserved() per key and raises
        # "Invalid device argument" for a cap on a non-visible GPU
        # (e.g. a single-GPU retry of the "0,1" coordinator worker).
        _balanced_max_memory = {i: "10GiB" for i in range(_visible_devices)}
        _balanced_max_memory["cpu"] = "16GiB"
        if max_memory:
            _balanced_max_memory.update(_filter_max_memory(max_memory))
        _model_load_kwargs["max_memory"] = _balanced_max_memory
    elif max_memory is not None:
        _model_load_kwargs["max_memory"] = _filter_max_memory(max_memory)
    model = _load_with_revision_fallback(
        AutoModelForCausalLM,
        model_id,
        revision,
        **_model_load_kwargs,
    )
    model.eval()
    return tokenizer, model


def generate(
    tokenizer,
    model,
    messages: list[dict],
    *,
    max_new_tokens: int = 384,
    token_cap: int | None = 128,
    do_sample: bool = False,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> str:
    import torch

    # VRAM/speed fix: cap generation at 128 new tokens by default so the
    # 151,936-vocab logit buffer stays compact and subtitle lines (which
    # stop at EOS far earlier) never ramble to a long cap; structured
    # multi-line scene-batch callers pass token_cap=None for their budget.
    max_new_tokens = (
        min(int(max_new_tokens), int(token_cap)) if token_cap else int(max_new_tokens)
    )
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    input_device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(input_device) for key, value in inputs.items()}
    generation_options = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": 1.05,
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        "eos_token_id": getattr(
            model.generation_config,
            "eos_token_id",
            tokenizer.eos_token_id,
        ),
    }
    if do_sample:
        if temperature is not None:
            generation_options["temperature"] = temperature
        if top_k is not None:
            generation_options["top_k"] = top_k
        if top_p is not None:
            generation_options["top_p"] = top_p
    # Prefill only needs the last position's logits; computing all prompt
    # positions allocates prompt_len x 151,936 floats (the 2+ GiB OOM buffer).
    try:
        import inspect as _inspect

        if "logits_to_keep" in _inspect.signature(model.forward).parameters:
            generation_options["logits_to_keep"] = 1
    except Exception:  # optional optimisation: never blocks generation
        pass
    for attempt in range(3):
        try:
            _t0 = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**inputs, **generation_options)
            _elapsed = max(time.perf_counter() - _t0, 1e-6)
            try:  # diagnostic only; must never affect generation
                _new_tokens = int(output.shape[-1] - inputs["input_ids"].shape[1])
                print(
                    f"[llm] generated {_new_tokens} tok in {_elapsed:.1f}s "
                    f"({_new_tokens / _elapsed:.1f} tok/s)",
                    flush=True,
                )
            except Exception:
                pass
            break
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Text generation failed after 3 attempts: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            print(
                f"WARNING: Text generation attempt {attempt + 1}/3 failed "
                f"({type(exc).__name__}: {exc}); retrying after "
                f"{2 ** attempt} second(s).",
                flush=True,
            )
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
            except Exception as cleanup_error:
                print(
                    f"WARNING: Could not clear CUDA cache before retry: {cleanup_error}",
                    flush=True,
                )
            time.sleep(2**attempt)
    generated = output[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not text:
        print(
            f"WARNING: Model generated no visible text from {generated.numel()} token IDs; "
            f"leading IDs: {generated[:8].tolist()}.",
            flush=True,
        )
    return text


# --- Isochronic slot pacing (studio upgrade, cycle 2 stage 5) ---

TARGET_SYLLABLES_PER_SECOND = 13.5
MAX_SLOT_SYLLABLE_RATIO = 1.22

# Whitelist-only droppable fillers/intensifiers (Hindi + spoken English).
# Proper nouns and meaning-bearing words never match this list, so the
# re-compression pass cannot harm them by construction.
DROPPABLE_FILLER_TOKENS = frozenset(
    {
        # Hindi spoken fillers / intensifiers
        "\u092f\u093e\u0930",
        "\u0905\u0930\u0947",
        "\u0905\u091a\u094d\u091b\u094d\u092c\u093e",
        "\u092c\u0938",
        "\u0939\u092e\u094d\u092e",
        "\u092e\u0924\u0932\u092c",
        "\u092e\u093e\u0928\u0947",
        "\u0935\u0948\u0938\u0947",
        "\u092d\u093e\u0908",
        "\u0915\u093f",
        "\u092f\u0942\u0928\u094b",
        # English spoken fillers / intensifiers
        "umm",
        "uh",
        "um",
        "hmm",
        "like",
        "actually",
        "bas",
        "yaar",
        "arre",
        "accha",
        "well",
        "anyway",
        "basically",
        "literally",
    }
)


def _filler_lookup_key(token: str) -> str:
    return token.strip().strip(".,!?\u2026:;\u0964\u0027\"").casefold()


def estimate_target_syllables(
    slot_sec: object,
    syllables_per_second: float = TARGET_SYLLABLES_PER_SECOND,
) -> int:
    """Isochronic budget: round(slot seconds * target syllables/second)."""
    try:
        slot = float(slot_sec)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(slot) or slot <= 0.0:
        return 0
    return int(round(slot * float(syllables_per_second)))


def recompress_to_slot(
    text: object,
    slot_sec: object,
    *,
    language: str = "hi",
    syllables_per_second: float = TARGET_SYLLABLES_PER_SECOND,
    max_ratio: float = MAX_SLOT_SYLLABLE_RATIO,
) -> tuple[str, dict]:
    """Drop whitelisted filler tokens until syllables <= max_ratio * target.

    Pure, deterministic, never raises. Only tokens present in
    DROPPABLE_FILLER_TOKENS are removed (first and last tokens are always
    protected), so proper nouns and meaning-bearing words are preserved.
    Returns (new_text, report).
    """
    original = "" if text is None else str(text)
    try:
        target = estimate_target_syllables(slot_sec, syllables_per_second)
        if target <= 0 or not original.strip():
            return original, {
                "status": "no_target",
                "target_syllables": target,
                "dropped_tokens": [],
            }
        limit = target * float(max_ratio)
        words = original.split()
        dropped: list[str] = []
        while len(words) > 2 and estimate_syllables(" ".join(words), language) > limit:
            drop_index = None
            for index in range(1, len(words) - 1):
                if _filler_lookup_key(words[index]) in DROPPABLE_FILLER_TOKENS:
                    drop_index = index
                    break
            if drop_index is None:
                break
            dropped.append(words.pop(drop_index))
        new_text = " ".join(words)
        return new_text, {
            "status": "ok" if dropped else "unchanged",
            "target_syllables": target,
            "estimated_syllables": estimate_syllables(new_text, language),
            "max_ratio": float(max_ratio),
            "dropped_tokens": dropped,
        }
    except Exception as exc:
        return original, {
            "status": f"fallback:{type(exc).__name__}",
            "target_syllables": 0,
            "dropped_tokens": [],
        }
