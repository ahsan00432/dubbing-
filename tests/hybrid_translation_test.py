#!/usr/bin/env python3
"""Round-9 hybrid translation: TRANSLATION_BACKEND=hybrid, Qwen3-14B refine,
NLLB-200 distilled 600M baseline, dual-GPU + 4-bit + balanced device map,
NLLB-only promotion, and llm_utils.load_in_4bit wiring.

Deterministic; no network, no GPU, no TTS, no ffmpeg. Exits non-zero on
failure.
"""
from __future__ import annotations

import sys
from pathlib import Path


def _engine_dir() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent / "ahsan_pipeline"):
        if (candidate / "config.py").is_file() and (candidate / "main.py").is_file():
            return candidate
    raise SystemExit("engine tree not found")


ENGINE = _engine_dir()
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

def main() -> int:
    import config

    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    check(config.TRANSLATION_BACKEND == "hybrid", "backend == hybrid")
    check(config.TRANSLATION_MODEL == "Qwen/Qwen2.5-7B-Instruct", "model defaults to Qwen2.5-7B-Instruct (fast rollback)")
    check(config.CROSS_CULTURAL_MODEL == config.TRANSLATION_MODEL, "cross-cultural follows selected translation model")
    check(getattr(config, "TRANSLATION_QWEN_SIZE", "") == "7b", "translation Qwen size defaults to 7b")
    check(getattr(config, "QWEN_TRANSLATION_MODEL_14B", "") == "Qwen/Qwen3-14B", "Qwen3-14B kept switchable (not removed)")
    check(config._translation_model_for_size("14b") == "Qwen/Qwen3-14B", "size 14b selects Qwen3-14B")
    check(config._translation_model_for_size("7b") == "Qwen/Qwen2.5-7B-Instruct", "size 7b selects Qwen2.5-7B-Instruct")
    check(config.NLLB_TRANSLATION_MODEL == "facebook/nllb-200-distilled-600M",
          "NLLB distilled 600M")
    check(config.NLLB_MODEL == config.NLLB_TRANSLATION_MODEL, "NLLB_MODEL alias")
    check(config.NLLB_TRANSLATION_REVISION in (None, ""),
          "NLLB revision unpinned (None)")
    check(config.ENABLE_DUAL_GPU_TRANSLATION is True, "dual-GPU translation on")
    check(config.TRANSLATION_LOAD_IN_4BIT is True, "4-bit load on")
    check(config.TRANSLATION_DEVICE_MAP == "balanced", "device_map balanced")
    check(config.HYBRID_BASELINE_BACKEND == "nllb", "hybrid baseline nllb")

    s5 = (ENGINE / "stage5_translate.py").read_text(encoding="utf-8")
    check('TRANSLATION_BACKEND in {"hybrid", "nllb"}' in s5, "draft gate hybrid/nllb")
    check('"translation_cleanup": {"status": "nllb_only_backend"}' in s5,
          "nllb-only promotion rows")
    check("TRANSLATION_DEVICE_MAP" in s5 and "load_in_4bit=TRANSLATION_LOAD_IN_4BIT" in s5,
          "stage5 passes device_map + load_in_4bit")
    check("item[\"index\"] in translated_by_id" in s5, "refine skip guard present")
    check('"cross_cultural_model": CROSS_CULTURAL_MODEL' in s5,
          "prompt carries cross_cultural_model")

    ll = (ENGINE / "llm_utils.py").read_text(encoding="utf-8")
    check("load_in_4bit: bool = True" in ll, "llm_utils.load_model has load_in_4bit")
    check("if load_in_4bit:" in ll, "quantization gated by load_in_4bit")

    cell = Path(__file__).resolve().parent.parent / (
        "refreshed_ahsan_dub_kaggle_cell_stage5_9_updated_IlyEfY.py"
    )
    if cell.is_file():
        src = cell.read_text(encoding="utf-8")
        check("Qwen/Qwen3-14B" in src, "cell pins Qwen3-14B")
        check('TRANSLATION_BACKEND = "hybrid"' in src, "cell pins hybrid backend")
    else:
        check(False, "cell file present")

    # --- Qwen3-14B dead-revision regression (404 RevisionNotFoundError) ---
    check(config.TRANSLATION_MODEL_REVISION is None,
          "Qwen revision unpinned (None, resolves main)")
    _dead_sha = "a09a3545" + "8c702b33eeacc393d103063234e8bc28"
    for _fname in ("config.py", "llm_utils.py", "stage5_translate.py"):
        _txt = (ENGINE / _fname).read_text(encoding="utf-8")
        check(_dead_sha not in _txt, f"dead pinned SHA absent from {_fname}")
    check("RevisionNotFoundError" in ll and "_is_revision_not_found" in ll
          and "_load_with_revision_fallback" in ll,
          "llm_utils RevisionNotFoundError fallback present")
    import llm_utils as _llm_utils

    class RevisionNotFoundError(Exception):
        pass

    class _FakeLoader:
        calls: list = []

        @classmethod
        def from_pretrained(cls, model_id, revision=None, **kwargs):
            cls.calls.append(revision)
            if revision is not None:
                raise RevisionNotFoundError("404 revision gone")
            return ("loaded", model_id)

    _FakeLoader.calls = []
    _res = _llm_utils._load_with_revision_fallback(
        _FakeLoader, "Qwen/Qwen3-14B", "pinned-dead-sha"
    )
    check(_res == ("loaded", "Qwen/Qwen3-14B")
          and _FakeLoader.calls == ["pinned-dead-sha", None],
          "fallback retries with revision=None")
    check(_llm_utils._is_revision_not_found(RevisionNotFoundError("x")),
          "_is_revision_not_found matches by class name")

    class _BoomLoader:
        @classmethod
        def from_pretrained(cls, model_id, revision=None, **kwargs):
            raise ValueError("boom")

    _propagated = False
    try:
        _llm_utils._load_with_revision_fallback(_BoomLoader, "x", "some-rev")
    except ValueError:
        _propagated = True
    check(_propagated, "non-revision errors propagate (no silent swallow)")

    # --- VRAM fix regression: single balanced coordinator + caps ---
    check("_balanced_coordinator" in s5 and "_coordinator_gpus" in s5,
          "stage5 single balanced coordinator worker")
    check("_vram_cuda_count" in s5 and "torch.cuda.device_count()" in s5,
          "coordinator trigger uses torch.cuda.device_count() >= 2")
    check("10GiB" in s5 and "max_memory=" in s5,
          "stage5 passes capped max_memory to load_model")
    check("10GiB" in ll and "max_memory" in ll,
          "llm_utils balanced max_memory caps present")
    check("del nllb_model" in s5 and "del nllb_tokenizer" in s5
          and "empty_cache" in s5,
          "NLLB explicitly unloaded before Qwen load")
    check("TRANSLATION_BATCH_CUES" in s5 and "max_batch=int(_batch_cues)" in s5, "batch size from TRANSLATION_BATCH_CUES (30 cues per request)")
    check("allow_llm=False" in s5, "stage5 cleanup deterministic-only (no extra LLM pass per line)")
    check('loader("translation")' not in s5, "morae worker no longer loads bogus 'translation' model")
    check('TRANSLATION_BACKEND != "nllb"' in s5 and "model is None" in s5, "Qwen load fallback covers llm/skipped-draft path")
    check("min(int(max_new_tokens)" in ll and "token_cap" in ll,
          "generate caps max_new_tokens (default 128)")

    import contextlib as _ctx
    import types as _types

    # functional: load_model(balanced) reaches from_pretrained with caps
    _fake_torch = _types.ModuleType("torch")
    _fake_torch.float16 = "float16"
    _fake_torch.inference_mode = _ctx.nullcontext
    _dev_count = {"n": 2}
    _fake_torch.cuda = _types.SimpleNamespace(
        device_count=lambda: _dev_count["n"]
    )
    _seen: dict = {}

    class _FakeAutoModel:
        generation_config = _types.SimpleNamespace(eos_token_id=2)

        @classmethod
        def from_pretrained(cls, model_id, **kw):
            _seen.update(kw)
            return cls()

        def eval(self):
            return self

    class _FakeAutoTok:
        @classmethod
        def from_pretrained(cls, model_id, **kw):
            return cls()

    class _FakeBNB:
        def __init__(self, **kw):
            pass

    _fake_tf = _types.ModuleType("transformers")
    _fake_tf.AutoModelForCausalLM = _FakeAutoModel
    _fake_tf.AutoTokenizer = _FakeAutoTok
    _fake_tf.BitsAndBytesConfig = _FakeBNB
    _saved_mods = {k: sys.modules.get(k) for k in ("torch", "transformers")}
    sys.modules["torch"] = _fake_torch
    sys.modules["transformers"] = _fake_tf
    try:
        _llm_utils.load_model(
            "Qwen/Qwen3-14B", device_map="balanced", revision=None,
            load_in_4bit=False,
        )
    finally:
        for _k, _v in _saved_mods.items():
            if _v is None:
                sys.modules.pop(_k, None)
            else:
                sys.modules[_k] = _v
    check(_seen.get("max_memory") == {0: "10GiB", 1: "10GiB", "cpu": "16GiB"},
          "load_model balanced max_memory caps reach from_pretrained")
    check(_seen.get("device_map") == "balanced",
          "load_model keeps device_map balanced")
    # single-visible-GPU retry: cap for device 1 must be filtered out
    # (accelerate would raise "Invalid device argument" otherwise)
    _dev_count["n"] = 1
    _seen.clear()
    sys.modules["torch"] = _fake_torch
    sys.modules["transformers"] = _fake_tf
    try:
        _llm_utils.load_model(
            "Qwen/Qwen3-14B", device_map="balanced", revision=None,
            load_in_4bit=False,
            max_memory={0: "10GiB", 1: "10GiB", "cpu": "16GiB"},
        )
    finally:
        for _k, _v in _saved_mods.items():
            if _v is None:
                sys.modules.pop(_k, None)
            else:
                sys.modules[_k] = _v
    check(_seen.get("max_memory") == {0: "10GiB", "cpu": "16GiB"},
          "balanced caps filtered to visible devices (1 GPU)")
    _seen.clear()
    sys.modules["torch"] = _fake_torch
    sys.modules["transformers"] = _fake_tf
    try:
        _llm_utils.load_model(
            "Qwen/Qwen3-14B", device_map={"": 0}, revision=None,
            load_in_4bit=False,
            max_memory={0: "10GiB", 1: "10GiB", "cpu": "16GiB"},
        )
    finally:
        for _k, _v in _saved_mods.items():
            if _v is None:
                sys.modules.pop(_k, None)
            else:
                sys.modules[_k] = _v
    check(_seen.get("max_memory") == {0: "10GiB", "cpu": "16GiB"},
          "non-balanced caps filtered to visible devices (1 GPU)")
    _dev_count["n"] = 2
    check("AHSAN_STAGE5_SINGLE_COORDINATOR" in s5
          and '"," in str(gpu_id)' in s5,
          "dual pinned workers default; coordinator opt-in; balanced only if multi-visible")
    check('int(str(gpu_id).split(",")[0]' in s5,
          "worker tqdm position parses coordinator gpu_id")

    # functional: generate() caps max_new_tokens at 256 by default
    class _FT:
        shape = (1, 3)

        def to(self, device):
            return self

    class _FGen:
        def numel(self):
            return 5

        def tolist(self):
            return [1, 2]

        def __getitem__(self, key):
            return 0

    class _FOut:
        def __getitem__(self, key):
            return _FGen()

    class _FakeTok2:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, prompt, return_tensors="pt"):
            return {"input_ids": _FT()}

        def decode(self, generated, skip_special_tokens=True):
            return "translated text"

    class _FakeModel2:
        generation_config = _types.SimpleNamespace(eos_token_id=2)
        seen: dict = {}

        def get_input_embeddings(self):
            return _types.SimpleNamespace(
                weight=_types.SimpleNamespace(device="cpu")
            )

        def generate(self, **kw):
            type(self).seen = dict(kw)
            return _FOut()

    _saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = _fake_torch
    try:
        _llm_utils.generate(_FakeTok2(), _FakeModel2(), [{"role": "user", "content": "hi"}], max_new_tokens=1024)
        _cap_default = _FakeModel2.seen.get("max_new_tokens")
        _llm_utils.generate(_FakeTok2(), _FakeModel2(), [{"role": "user", "content": "hi"}], max_new_tokens=900, token_cap=None)
        _cap_exempt = _FakeModel2.seen.get("max_new_tokens")
    finally:
        if _saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = _saved_torch
    check(_cap_default == 128, "generate default cap 128")
    check(_cap_exempt == 900, "generate token_cap=None exempt (scene batch)")

    # --- Preflight VRAM-reap regression (leftover workers from prior run) ---
    _cell_path = ENGINE.parent / "kaggle_cell_maya2_full.py"
    _cell_text = _cell_path.read_text(encoding="utf-8") if _cell_path.is_file() else ""
    check("_reap_leftover_gpu_processes" in _cell_text,
          "cell reaps leftover GPU workers before preflight")
    check("_gpu_compute_app_summary" in _cell_text,
          "cell summarises GPU-holding processes on preflight failure")
    check("attempting leftover-process/cache cleanup" in _cell_text,
          "preflight retries VRAM check after cleanup")
    check("for _release_dev in range(torch.cuda.device_count())" in _cell_text,
          "release clears CUDA cache on every GPU")

    # --- SIGTERM (-15) hardening regression ---
    check("_pid_in_our_tree" in _cell_text,
          "reap protects current run process tree")
    check("_read_active_run_marker" in _cell_text
          and "_write_active_run_marker" in _cell_text,
          "active-run marker guards double execution")
    check("previous execution of this cell in the same kernel is" in _cell_text,
          "double-execution launch refusal present")
    check("terminated by signal" in _cell_text,
          "-15/-9 termination explained in console + failure message")

    # --- Tuple-leak regression: batch cleanup (text, report) unpacking ---
    check("_cleaned_result" in s5 and "validate_hindustani_text" not in s5,
          "stage5 batch path unpacks cleanup tuple; no dead validate import")
    check("_script_problem(cleaned, target_language)" in s5,
          "stage5 batch validation uses _script_problem")
    _s6_text = (ENGINE / "stage6_tts.py").read_text(encoding="utf-8")
    check("def _recover_translation_text" in _s6_text,
          "stage6 translation recovery helper present")
    import ast as _ast_mod
    _s6_tree = _ast_mod.parse(_s6_text)
    _helper_node = next(
        n for n in _s6_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_recover_translation_text"
    )
    _helper_ns: dict = {}
    exec(compile(_ast_mod.Module(body=[_helper_node], type_ignores=[]), "s6helper", "exec"), _helper_ns)
    _rec = _helper_ns["_recover_translation_text"]
    check(_rec(["hindi text", {"before": "x"}]) == "hindi text",
          "recover from JSON list [text, report]")
    check(_rec(("hindi text", {"before": "x"})) == "hindi text",
          "recover from tuple (text, report)")
    check(_rec("('hindi text', {'before': 'x'})") == "hindi text",
          "recover from tuple-repr string")
    check(_rec("plain hindi text") == "plain hindi text" and _rec(None) == "",
          "recover passes plain strings / None through safely")

    # --- Auto-QA-fix regression: sanitize items before synthesis/QA retries ---
    check("def _sanitize_tts_item_texts" in _s6_text, "stage6 auto-qa-fix sanitizer present")
    check("_sanitize_tts_item_texts(items)" in _s6_text, "synthesis choke point sanitizes items")
    check('item["translation"] = translated' in _s6_text, "worker writes recovered text back to item")
    check("stage6_auto_qa_fix_report.json" in _s6_text, "stage6 writes auto-qa-fix report")
    check("isinstance(_cleaned_result, (tuple, list))" in s5, "stage5 batch unpacks tuple/list cleanup")
    _san_node = next(
        n for n in _s6_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_sanitize_tts_item_texts"
    )
    _san_ns: dict = {"_recover_translation_text": _rec}
    exec(compile(_ast_mod.Module(body=[_san_node], type_ignores=[]), "s6san", "exec"), _san_ns)
    _san = _san_ns["_sanitize_tts_item_texts"]
    _items = [
        {"index": 0, "translation": ["hindi ek", {"before": "x"}]},
        {"index": 1, "translation": "('hindi do', {'a': 1})", "tts_silence_status": "unresolved_silent"},
        {"index": 2, "translation": "plain hindi teen", "tts_silence_status": "unresolved_silent"},
    ]
    _rep = _san(_items)
    check(_items[0]["translation"] == "hindi ek", "sanitize: JSON-list translation repaired")
    check(_items[1]["translation"] == "hindi do", "sanitize: tuple-repr translation repaired")
    check(_items[2]["translation"] == "plain hindi teen" and _items[2].get("tts_silence_status") == "unresolved_silent",
          "sanitize: plain text + marker untouched")
    check("tts_silence_status" not in _items[1], "sanitize: repaired line re-queued for QA retry")
    check(_rep.get("repaired_count") == 2 and _rep.get("repaired_subtitles") == [1, 2],
          "sanitize: report counts repairs")

    # --- Persistent-resume regression: checkpoints survive cell restart ---
    check('f"/kaggle/working/ahsan_dub_work/{TARGET_LANGUAGE}"' in _cell_text,
          "cell work root is the persistent Kaggle working directory")
    check("RESUME = True" in _cell_text, "cell defaults to resume on restart")
    check("previous checkpoint run(s)" in _cell_text, "cell prints resume probe at launch")
    check("mode{RUN_MODE}" in _cell_text, "cell run id is deterministic (no timestamp/pid)")
    _cfg_text = (ENGINE / "config.py").read_text(encoding="utf-8")
    check("def _default_base_work_root" in _cfg_text and 'Path("/kaggle/working")' in _cfg_text and '"ahsan_dub_work"' in _cfg_text,
          "config default work root prefers persistent Kaggle working dir")
    _main_text = (ENGINE / "main.py").read_text(encoding="utf-8")
    check("os.utime(staged_srt" in _main_text, "staged VTT keeps source mtime (stable signature)")
    check("silent_audio_continued" in _main_text, "stage6 manifest revalidated on resume")
    import json as _json_mod
    import os as _os_mod
    import re as _re_mod
    import tempfile as _tf_mod
    from pathlib import Path as _Path_mod
    _cfg_tree = _ast_mod.parse(_cfg_text)
    _root_node = next(
        n for n in _cfg_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_default_base_work_root"
    )
    _root_ns: dict = {"os": _os_mod, "Path": _Path_mod}
    exec(compile(_ast_mod.Module(body=[_root_node], type_ignores=[]), "cfgroot", "exec"), _root_ns)
    _saved_root_env = _os_mod.environ.get("AHSAN_WORK_ROOT")
    _os_mod.environ["AHSAN_WORK_ROOT"] = "/tmp/resume_probe_root"
    check(str(_root_ns["_default_base_work_root"]()) == "/tmp/resume_probe_root",
          "work-root env override still wins")
    if _saved_root_env is None:
        _os_mod.environ.pop("AHSAN_WORK_ROOT", None)
    else:
        _os_mod.environ["AHSAN_WORK_ROOT"] = _saved_root_env
    _main_tree = _ast_mod.parse(_main_text)
    _val_node = next(
        n for n in _main_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_tts_manifest_is_valid"
    )
    _val_ns: dict = {
        "Path": _Path_mod,
        "re": _re_mod,
        "_load_json": lambda p: _json_mod.loads(_Path_mod(p).read_text(encoding="utf-8")),
    }
    exec(compile(_ast_mod.Module(body=[_val_node], type_ignores=[]), "manifestval", "exec"), _val_ns)
    _manifest_valid = _val_ns["_tts_manifest_is_valid"]
    with _tf_mod.TemporaryDirectory() as _td:
        _wav = _Path_mod(_td) / "line_000000.wav"
        _wav.write_bytes(b"RIFF" + b"0" * 100)
        def _manifest(rows):
            _mp = _Path_mod(_td) / "tts_manifest.json"
            _mp.write_text(_json_mod.dumps(rows), encoding="utf-8")
            return _manifest_valid(_mp, [0])
        check(_manifest([{"index": 0, "tts_audio": str(_wav), "translation": "hindi line",
                          "tts_silence_status": "unresolved_silent"}]) is False,
              "resume validator rejects speakable-but-silent cached clip")
        check(_manifest([{"index": 0, "tts_audio": str(_wav), "translation": "(door opens)",
                          "tts_silence_status": "unresolved_silent"}]) is True,
              "resume validator accepts parenthetical expected silence")
        check(_manifest([{"index": 0, "tts_audio": str(_wav), "translation": ["hindi line", {"before": "x"}],
                          "tts_qa_status": "silent_audio_continued"}]) is False,
              "resume validator rejects corrupt-shape silent clip")
        check(_manifest([{"index": 0, "tts_audio": str(_wav), "translation": "('hindi line', {'a': 1})"}]) is False,
              "resume validator rejects tuple-repr cached translation")
        check(_manifest([{"index": 0, "tts_audio": str(_wav), "translation": "hindi line"}]) is True,
              "resume validator accepts clean cached clip")

    # --- Stage7 first-line regression: previous_end=None must not crash ---
    _s7_text = (ENGINE / "stage7_align.py").read_text(encoding="utf-8")
    check(_s7_text.count("if previous_end is not None\n                else None") == 2,
          "stage7 mix_prev guarded at both placement sites")
    check(_s7_text.count("if _tr17_row and _tr13_mix_prev is not None:") == 2,
          "stage7 round17 momentum guarded against None mix_prev")
    _expr_ns: dict = {"previous_end": None, "_tr13_allow": 0, "sample_rate": 24000}
    exec(
        "_tr13_mix_prev = (previous_end - ((_tr13_allow / float(sample_rate)) if _tr13_allow else 0.0) if previous_end is not None else None)",
        _expr_ns,
    )
    check(_expr_ns["_tr13_mix_prev"] is None, "stage7 first-line mix_prev computes to None without TypeError")
    _expr_ns2: dict = {"previous_end": 48000, "_tr13_allow": 0, "sample_rate": 24000}
    exec(
        "_tr13_mix_prev = (previous_end - ((_tr13_allow / float(sample_rate)) if _tr13_allow else 0.0) if previous_end is not None else None)",
        _expr_ns2,
    )
    check(_expr_ns2["_tr13_mix_prev"] == 48000, "stage7 later-line mix_prev unchanged")
    import numpy as _np_mod
    _s7_tree = _ast_mod.parse(_s7_text)
    _mix_node = next(
        n for n in _s7_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_mix_dialogue_segment"
    )
    _mix_ns: dict = {"np": _np_mod}
    exec(compile(_ast_mod.Module(body=[_mix_node], type_ignores=[]), "s7mix", "exec"), _mix_ns)
    _timeline = _np_mod.zeros((48000, 2), dtype=_np_mod.float32)
    _audio = _np_mod.full((2400, 2), 0.1, dtype=_np_mod.float32)
    _start, _end, _ov = _mix_ns["_mix_dialogue_segment"](_timeline, _audio, 1000, None, 0)
    check(_start == 1000 and _end == 3400, "stage7 mix places first line with previous_end=None")

    # --- Scan regression: pipeline-owned trees are never ambiguity candidates ---
    import sys as _sys_mod2
    if str(ENGINE) not in _sys_mod2.path:
        _sys_mod2.path.insert(0, str(ENGINE))
    import pipeline_ui as _pui_mod
    check(hasattr(_pui_mod, "_pipeline_owned_scan_roots"), "pipeline_ui owns scan exclusion helper")
    with _tf_mod.TemporaryDirectory() as _td2:
        _base = _Path_mod(_td2)
        _working = _base / "working"; _inp = _base / "input" / "ds"
        _working.mkdir(parents=True); _inp.mkdir(parents=True)
        _real = _working / "Episode.mp4"; _real.write_bytes(b"\0" * 4096)
        _inputs = _working / "ahsan_dub_work" / "hi" / "inputs"; _inputs.mkdir(parents=True)
        (_inputs / "Episode.mp4").symlink_to(_real)
        (_inputs / "Episode.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
        _prev = _working / "ahsan_dub_work" / "hi" / "runs" / "abc" / "preview"; _prev.mkdir(parents=True)
        (_prev / "input_random_smoke.mp4").write_bytes(b"\0" * 4096)
        (_inp / "Episode.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
        _saved_env = {k: _os_mod.environ.get(k) for k in ("AHSAN_WORK_ROOT", "AHSAN_OUTPUT_ROOT")}
        _os_mod.environ["AHSAN_WORK_ROOT"] = str(_working / "ahsan_dub_work" / "hi")
        _os_mod.environ["AHSAN_OUTPUT_ROOT"] = str(_working / "ahsan_dub" / "hi")
        try:
            _cfg2 = _pui_mod.prepare_unattended_run_config(
                _base / "run_config.json",
                settings={"output_dir": str(_working / "ahsan_dub")},
                scan_roots=(str(_base / "input"), str(_working)),
            )
            check(_cfg2.get("video_file") == str(_real),
                  "scan: auto-detect ignores staged symlink + preview copy")
            check(_cfg2.get("subtitle_file") == str(_inp / "Episode.srt"),
                  "scan: auto-detect ignores staged srt copy")
            _cfg3 = _pui_mod.prepare_unattended_run_config(
                _base / "run_config2.json",
                video_name="Episode.mp4",
                settings={"output_dir": str(_working / "ahsan_dub")},
                scan_roots=(str(_base / "input"), str(_working)),
            )
            check(_cfg3.get("video_file") == str(_real),
                  "scan: explicit VIDEO_NAME matches real file, not staged symlink")
        except Exception as _scan_exc:
            check(False, f"scan: prepare raised {type(_scan_exc).__name__}: {_scan_exc}")
        finally:
            for _k, _v in _saved_env.items():
                if _v is None:
                    _os_mod.environ.pop(_k, None)
                else:
                    _os_mod.environ[_k] = _v

    # --- Progress-display regression: done stage must not show stale tqdm ---
    check("_tqdm_bar = tqdm(" in s5 and "_tqdm_bar.close()" in s5,
          "stage5 worker bar flushed at loop end")
    check("; {progress['total']:,}/{progress['total']:,}" in _cell_text,
          "dashboard done coverage shows total/total")
    check("; {progress['current']:,}/{progress['total']:,}" not in _cell_text,
          "dashboard no longer shows stale current for done stages")

    # --- Audit-fix regression: loudnorm parse, chant/strain profile defaults ---
    _loud_text = (ENGINE / "loudness_norm.py").read_text(encoding="utf-8")
    _loud_tree = _ast_mod.parse(_loud_text)
    _parse_node = next(
        n for n in _loud_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_parse_ebur128_summary"
    )
    _parse_ns: dict = {"re": _re_mod}
    exec(compile(_ast_mod.Module(body=[_parse_node], type_ignores=[]), "eburparse", "exec"), _parse_ns)
    _ebur_sample = (
        "[Parsed_ebur128_0 @ 0x123] Integrated loudness:\n"
        "[Parsed_ebur128_0 @ 0x123]     I:         -29.8 LUFS\n"
        "[Parsed_ebur128_0 @ 0x123]   Threshold: -39.8 dBFS\n"
        "[Parsed_ebur128_0 @ 0x123] Loudness range:\n"
        "[Parsed_ebur128_0 @ 0x123]     LRA:         18.5 LU\n"
        "[Parsed_ebur128_0 @ 0x123]   Threshold: -49.0 dBFS\n"
        "[Parsed_ebur128_0 @ 0x123] True peak:\n"
        "[Parsed_ebur128_0 @ 0x123]   Peak:        -14.2 dBFS\n"
    )
    _parsed = _parse_ns["_parse_ebur128_summary"](_ebur_sample)
    check(abs(_parsed.get("integrated_loudness", 0) + 29.8) < 0.01,
          "ebur128 parser reads integrated loudness (I: label line)")
    check(abs(_parsed.get("true_peak", 0) + 14.2) < 0.01,
          "ebur128 parser reads true peak (Peak: label line)")
    check(abs(_parsed.get("lra", 0) - 18.5) < 0.01 and abs(_parsed.get("threshold", 0) + 39.8) < 0.01,
          "ebur128 parser reads LRA + threshold")
    _decide_node = next(
        n for n in _loud_tree.body
        if isinstance(n, _ast_mod.FunctionDef) and n.name == "decide_loudness_gain_db"
    )
    _decide_helpers = {}
    for _hn in ("_safe_float",):
        _decide_helpers[_hn] = next(
            n for n in _loud_tree.body
            if isinstance(n, _ast_mod.FunctionDef) and n.name == _hn
        )
    _decide_ns: dict = {"math": __import__("math"), "DEFAULT_MAX_REBOOST_DB": 12.0, "NEAR_SILENT_FLOOR_LUFS": -60.0}
    exec(compile(_ast_mod.Module(body=[_decide_helpers["_safe_float"], _decide_node], type_ignores=[]), "gaindecide", "exec"), _decide_ns)
    _gain12, _why12 = _decide_ns["decide_loudness_gain_db"](-29.8, -16.0, max_reboost_db=12.0)
    check(_gain12 == 12.0 and _why12 == "reboost_capped", "gain decision caps at 12 dB reboost")
    check("DEFAULT_MAX_REBOOST_DB = 12.0" in _loud_text, "loudness_norm default cap 12 dB")
    check('"AHSAN_LOUDNESS_MAX_REBOOST_DB", 12.0' in _cfg_text, "config loudness cap default 12 dB")
    check('_tr15_flag("AHSAN_ENABLE_CHANT_SINGING_PASSTHROUGH", "0")' in _cfg_text,
          "config chant passthrough default OFF")
    check('_tr17_flag("AHSAN_ENABLE_VOCAL_STRAIN_SIMULATOR", "0")' in _cfg_text,
          "config vocal strain flutter default OFF")
    check('_theatrical_flag("ENABLE_CHANT_SINGING_PASSTHROUGH", "0")' in _cell_text,
          "cell chant passthrough default OFF (synced)")
    check('_theatrical_flag("ENABLE_VOCAL_STRAIN_SIMULATOR", "0")' in _cell_text,
          "cell vocal strain default OFF (synced)")

    # --- Maya2 raw hum/tremor fix regression ---
    import math as _math_fix
    import numpy as _np_fix

    _ltp_text = (ENGINE / "local_tts_providers.py").read_text(encoding="utf-8")
    _ltp_tree = _ast_mod.parse(_ltp_text)

    def _extract_fn_fix(tree, name):
        return next(
            n for n in tree.body
            if isinstance(n, _ast_mod.FunctionDef) and n.name == name
        )

    _clean_ns: dict = {"np": _np_fix, "math": _math_fix, "Any": object}
    exec(
        compile(
            _ast_mod.Module(
                body=[
                    _extract_fn_fix(_ltp_tree, "_clean_raw_tts_samples"),
                    _extract_fn_fix(_ltp_tree, "_maya2_raw_quality_penalty"),
                ],
                type_ignores=[],
            ),
            "rawclean",
            "exec",
        ),
        _clean_ns,
    )
    _sr_fix = 24000
    _t_fix = _np_fix.arange(_sr_fix * 2) / _sr_fix
    _speech_fix = (
        0.28 * _np_fix.sin(2 * _np_fix.pi * 180 * _t_fix)
        + 0.12 * _np_fix.sin(2 * _np_fix.pi * 360 * _t_fix)
    ).astype(_np_fix.float32)
    _dirty_fix = (
        _speech_fix + 0.07 * _np_fix.sin(2 * _np_fix.pi * 50 * _t_fix) + 0.04
    ).astype(_np_fix.float32)
    _cleaned_fix = _clean_ns["_clean_raw_tts_samples"](_dirty_fix, _sr_fix, label="test_raw")

    def _band_energy_fix(x, lo, hi):
        _spec = _np_fix.abs(_np_fix.fft.rfft(x * _np_fix.hanning(len(x)))) ** 2
        _freqs = _np_fix.fft.rfftfreq(len(x), 1.0 / _sr_fix)
        _mask = (_freqs >= lo) & (_freqs <= hi)
        return float(_spec[_mask].sum())

    check(abs(float(_np_fix.mean(_cleaned_fix))) < 1e-3, "raw cleanup removes DC offset")
    check(
        _band_energy_fix(_cleaned_fix, 45, 55) < 0.25 * _band_energy_fix(_dirty_fix, 45, 55),
        "raw cleanup cuts 50 Hz hum by >= 6 dB",
    )
    check(
        _band_energy_fix(_cleaned_fix, 170, 190) > 0.6 * _band_energy_fix(_dirty_fix, 170, 190),
        "raw cleanup retains speech fundamental",
    )
    check(
        bool(_np_fix.isfinite(_cleaned_fix).all())
        and float(_np_fix.max(_np_fix.abs(_cleaned_fix))) <= 0.99 + 1e-6,
        "raw cleanup finite + peak guarded",
    )
    _pen_fix = _clean_ns["_maya2_raw_quality_penalty"]
    check(
        _pen_fix({"flags": ["f0_tremor_instability", "amp_tremor_instability"], "f0_tremor_ratio": 0.3, "amp_tremor_ratio": 0.5})
        > _pen_fix({"flags": [], "f0_tremor_ratio": 0.01, "amp_tremor_ratio": 0.02}),
        "tremor penalty orders bad take above clean take",
    )
    check('_env_flag("AHSAN_ENABLE_MAYA2_RAW_CLEANUP", True)' in _ltp_text, "provider raw cleanup env default ON")
    check('_env_flag("AHSAN_MAYA2_ENABLE_PITCH_SHIFT", False)' in _ltp_text, "provider maya2 pitch env default OFF")
    check('"AHSAN_ENABLE_MAYA2_RAW_CLEANUP", "1"' in _cfg_text, "config raw cleanup default ON")
    check('"AHSAN_MAYA2_ENABLE_PITCH_SHIFT", "0"' in _cfg_text, "config maya2 pitch default OFF")
    check("ENABLE_MAYA2_RAW_CLEANUP = True" in _cell_text, "cell raw cleanup default ON (synced)")
    check("MAYA2_ENABLE_PITCH_SHIFT = False" in _cell_text, "cell maya2 pitch default OFF (synced)")
    check('"enable_maya2_raw_cleanup": ENABLE_MAYA2_RAW_CLEANUP' in _cell_text, "cell run-config raw cleanup key")
    check('"maya2_enable_pitch_shift": MAYA2_ENABLE_PITCH_SHIFT' in _cell_text, "cell run-config maya2 pitch key")
    check('os.environ["AHSAN_ENABLE_MAYA2_RAW_CLEANUP"]' in _cell_text, "cell env export raw cleanup")
    check('os.environ["AHSAN_MAYA2_ENABLE_PITCH_SHIFT"]' in _cell_text, "cell env export maya2 pitch")
    # Pitch backend preference: rubberband first, never raises (AST-exec with stubs).
    _s6t_tree = _ast_mod.parse(_s6_text)
    _max_node_fix = next(
        n for n in _s6t_tree.body
        if isinstance(n, _ast_mod.Assign)
        and any(isinstance(t, _ast_mod.Name) and t.id == "_MAX_PITCH_SHIFT_SEMITONES" for t in n.targets)
    )

    class _StubARFix:
        def record(self, *a, **k):
            pass

        def bump(self, *a, **k):
            pass

        def warn(self, *a, **k):
            pass

    _pitch_ns: dict = {
        "np": _np_fix,
        "math": _math_fix,
        "audio_realism": _StubARFix(),
        "soft_limit_audio": lambda a, ceiling=0.95, knee=0.85, label="x": (a, {"applied": False}),
        "_TTS_PEAK_CEILING": 0.98,
        "_TTS_LIMIT_KNEE": 0.90,
        "shutil": __import__("shutil"),
        "Path": Path,
        "sf": __import__("soundfile"),
    }
    exec(
        compile(
            _ast_mod.Module(
                body=[
                    _max_node_fix,
                    _extract_fn_fix(_s6t_tree, "_finite_pitch_shift"),
                    _extract_fn_fix(_s6t_tree, "_rubberband_pitch_shift"),
                    _extract_fn_fix(_s6t_tree, "_apply_voice_pitch_shift"),
                ],
                type_ignores=[],
            ),
            "pitchfix",
            "exec",
        ),
        _pitch_ns,
    )
    _rb_out_fix, _rb_backend_fix = _pitch_ns["_rubberband_pitch_shift"](_speech_fix, _sr_fix, 1.0)
    check(
        _rb_out_fix is None and str(_rb_backend_fix).startswith("rubberband"),
        "rubberband pitch helper falls back cleanly without binary",
    )
    _pitch_ns["_rubberband_pitch_shift"] = lambda a, sr_, st: (a * 0.25, "rubberband_cli_stub")
    _shifted_fix = _pitch_ns["_apply_voice_pitch_shift"](_speech_fix, _sr_fix, 1.0)
    check(
        abs(float(_np_fix.max(_np_fix.abs(_shifted_fix))) - 0.25 * float(_np_fix.max(_np_fix.abs(_speech_fix)))) < 1e-5,
        "pitch shift prefers rubberband backend",
    )
    _pitch_ns["_rubberband_pitch_shift"] = lambda a, sr_, st: (None, "rubberband_unavailable")
    _saved_librosa_fix = sys.modules.get("librosa")
    def _boom_pitch_fix(*a, **k):
        raise RuntimeError("stub librosa failure")

    sys.modules["librosa"] = _ast_mod and __import__("types").SimpleNamespace(
        effects=__import__("types").SimpleNamespace(pitch_shift=_boom_pitch_fix)
    )
    try:
        _unshifted_fix = _pitch_ns["_apply_voice_pitch_shift"](_speech_fix, _sr_fix, 1.0)
    finally:
        if _saved_librosa_fix is None:
            sys.modules.pop("librosa", None)
        else:
            sys.modules["librosa"] = _saved_librosa_fix
    check(
        bool(_np_fix.allclose(_unshifted_fix, _speech_fix)),
        "pitch shift never raises; falls back to original audio",
    )
    check("maya2_pitch_shift_skipped" in _s6_text, "unified batch skips pitch shift for maya2 by default")
    # Provider best-take retry with a fake maya3 engine (trembling take 1).
    try:
        import local_tts_providers as _ltp_fix

        _os_fix = __import__("os")
        _os_fix.environ.setdefault("AHSAN_TTS_PROVIDER", "maya2")
        _os_fix.environ.setdefault("AHSAN_TTS_LANGUAGE", "hi")
        _prov_cfg_fix = _ltp_fix.LocalTTSConfig.from_env()
        check(_prov_cfg_fix.maya2_raw_cleanup is True, "provider config: raw cleanup default ON")
        check(_prov_cfg_fix.maya2_enable_pitch_shift is False, "provider config: maya2 pitch default OFF")

        class _FakeTTSFix:
            def __init__(self):
                self.calls = 0

            def generate(self, **kwargs):
                self.calls += 1
                _tt = _np_fix.arange(_sr_fix * 2) / _sr_fix
                if self.calls == 1:
                    _env = 0.08 + 0.92 * (0.5 + 0.5 * _np_fix.sin(2 * _np_fix.pi * 4.0 * _tt))
                    return (0.3 * _env * _np_fix.sin(2 * _np_fix.pi * 180 * _tt)).astype(_np_fix.float32)
                return (
                    0.28 * _np_fix.sin(2 * _np_fix.pi * 180 * _tt)
                    + 0.12 * _np_fix.sin(2 * _np_fix.pi * 360 * _tt)
                ).astype(_np_fix.float32)

        _prov_fix = object.__new__(_ltp_fix.Maya2Provider)
        _prov_fix.config = _prov_cfg_fix
        _prov_fix.sample_rate = 24000
        _prov_fix._warned_normalize = False
        _prov_fix.tts = _FakeTTSFix()
        _item_fix = {"index": 0, "speaker_id": "spk1", "tts_seed": 4242, "locked_voice": "Ahana"}
        _samples_fix, _rate_fix = _prov_fix.synthesize("नमस्ते, यह जांच है।", _item_fix, attempt=0)
        check(_prov_fix.tts.calls >= 2, "trembling first take triggers re-render")
        check(
            int((_item_fix.get("maya2_raw_quality") or {}).get("attempts", 0)) >= 2,
            "raw quality attempts recorded on item",
        )
        check(
            bool(_np_fix.isfinite(_samples_fix).all()) and _rate_fix == 24000,
            "provider returns finite 24 kHz cleaned samples",
        )
    except Exception as _exc_fix:
        check(False, f"provider best-take retry test raised {_exc_fix!r}")

    # --- Perfect-dub regression: TP-aware loudness + duration fit ---
    _loud_text2 = (ENGINE / "loudness_norm.py").read_text(encoding="utf-8")
    _loud_tree2 = _ast_mod.parse(_loud_text2)

    def _extract_fn_perf(tree, name):
        return next(
            n for n in tree.body
            if isinstance(n, _ast_mod.FunctionDef) and n.name == name
        )

    _perf_ns: dict = {"math": __import__("math"), "Any": object}
    exec(
        compile(
            _ast_mod.Module(
                body=[
                    _extract_fn_perf(_loud_tree2, "_safe_float"),
                    _extract_fn_perf(_loud_tree2, "_loudnorm_linear_ok"),
                    _extract_fn_perf(_loud_tree2, "_corrective_step_db"),
                    _extract_fn_perf(_loud_tree2, "build_loudnorm_filter"),
                ],
                type_ignores=[],
            ),
            "perfpath",
            "exec",
        ),
        _perf_ns,
    )
    _lin_ok = _perf_ns["_loudnorm_linear_ok"]
    check(_lin_ok(-28.0, -14.0, -16.0, -1.5) is True, "linear loudnorm allowed when gain fits TP headroom")
    check(_lin_ok(-38.0, -8.0, -16.0, -1.5) is False, "linear loudnorm refused when TP headroom too small")
    check(_lin_ok(-28.0, None, -16.0, -1.5) is False, "linear loudnorm refused without measured TP")
    _step_db = _perf_ns["_corrective_step_db"]
    check(abs(_step_db(10.0, -8.0, -1.5) - 8.5) < 1e-9, "corrective boost bounded by TP headroom + 2 dB")
    check(abs(_step_db(-5.0, -8.0, -1.5) + 5.0) < 1e-9, "corrective cut unrestricted")
    check(abs(_step_db(3.0, None, -1.5) - 3.0) < 1e-9, "corrective boost without TP measurement capped at 6 dB step")
    check(_step_db(0.0, -8.0, -1.5) == 0.0, "corrective step zero on target")
    _filt_dyn = _perf_ns["build_loudnorm_filter"](-16.0, -1.5, measured_i=-38.0, measured_tp=-8.0, linear=False)
    check("linear=false" in _filt_dyn, "dynamic loudnorm filter states linear=false explicitly")
    _filt_lin = _perf_ns["build_loudnorm_filter"](-16.0, -1.5, measured_i=-28.0, measured_tp=-14.0, linear=True)
    check("linear=true" in _filt_lin, "linear loudnorm filter states linear=true")
    check("_corrective_step_db" in _loud_text2 and ".corr" in _loud_text2, "corrective loop wired in normalize")
    check("_QUALITY_CHUNK_RMS_TARGET = 0.045" in _s6_text, "stage6 dialogue RMS target raised to 0.045")
    check("duration_fit_rate" in _s6_text and "max_rate=1.45" in _s6_text, "stage6 duration fit wired (rate recorded, bound 1.45)")
    # Cadence bound passthrough via AST-exec with a capturing stretch stub.
    _s6t_tree2 = _ast_mod.parse(_s6_text)
    _cad_calls: list = []

    def _fake_stretch_fix(audio, sr, rate, label="", min_rate=0.94, max_rate=1.30):
        _cad_calls.append((float(rate), float(min_rate), float(max_rate)))
        return audio, "stub_backend", float(rate)

    class _StubARFix2:
        def record(self, *a, **k):
            pass

        def bump(self, *a, **k):
            pass

        def warn(self, *a, **k):
            pass

    _cad_ns: dict = {
        "np": __import__("numpy"),
        "math": __import__("math"),
        "safe_time_stretch": _fake_stretch_fix,
        "audio_realism": _StubARFix2(),
        "_SOURCE_CADENCE_MIN_RATE": 0.95,
        "_SOURCE_CADENCE_MAX_RATE": 1.20,
    }
    exec(
        compile(
            _ast_mod.Module(
                body=[_extract_fn_perf(_s6t_tree2, "_apply_cadence_tts_rate")],
                type_ignores=[],
            ),
            "cadfix",
            "exec",
        ),
        _cad_ns,
    )
    _sig_fix = __import__("numpy").zeros(2400, dtype="float32")
    _cad_ns["_apply_cadence_tts_rate"](_sig_fix, 24000, 1.35, max_rate=1.45)
    check(_cad_calls and abs(_cad_calls[-1][2] - 1.45) < 1e-9, "duration-fit max_rate passthrough reaches stretcher")
    _cad_ns["_apply_cadence_tts_rate"](_sig_fix, 24000, 1.10)
    check(_cad_calls and abs(_cad_calls[-1][2] - 1.20) < 1e-9, "cadence default bound unchanged (1.20)")

    # --- Maya2 amp-tremor AGC regression (from tremor_report (1).json) ---
    _ltp_tree3 = _ast_mod.parse((ENGINE / "local_tts_providers.py").read_text(encoding="utf-8"))
    _agc_ns: dict = {"np": _np_fix, "math": _math_fix, "Any": object}
    exec(
        compile(
            _ast_mod.Module(
                body=[
                    next(
                        n for n in _ltp_tree3.body
                        if isinstance(n, _ast_mod.FunctionDef) and n.name == "_stabilize_tts_envelope"
                    )
                ],
                type_ignores=[],
            ),
            "agcfix",
            "exec",
        ),
        _agc_ns,
    )
    import audio_quality_checks as _aqc_fix3

    _agc_sr = 24000
    _agc_t = _np_fix.arange(_agc_sr * 3) / _agc_sr
    _agc_env = 0.08 + 0.92 * (0.5 + 0.5 * _np_fix.sin(2 * _np_fix.pi * 4.0 * _agc_t))
    _agc_am = (
        0.3 * _agc_env * (_np_fix.sin(2 * _np_fix.pi * 180 * _agc_t) + 0.4 * _np_fix.sin(2 * _np_fix.pi * 360 * _agc_t))
    ).astype(_np_fix.float32)
    _agc_am[:2000] = 0
    _agc_am[-2000:] = 0
    _agc_before = _aqc_fix3.measure_audio_quality(_agc_am, _agc_sr, label="am_before")
    check(
        float(_agc_before.get("amp_tremor_ratio") or 0) > 0.30,
        "synthetic AM reproduces severe amp tremor (>0.30)",
    )
    _agc_after_x = _agc_ns["_stabilize_tts_envelope"](_agc_am, _agc_sr)
    _agc_after = _aqc_fix3.measure_audio_quality(_agc_after_x, _agc_sr, label="am_after")
    check(
        float(_agc_after.get("amp_tremor_ratio") or 0) < 0.30,
        "envelope AGC pushes worst-case amp tremor below 0.30 threshold",
    )
    check(
        float(_agc_after.get("amp_tremor_ratio") or 0) < 0.6 * float(_agc_before.get("amp_tremor_ratio") or 0),
        "envelope AGC at least halves amp tremor ratio",
    )
    check(
        bool(_np_fix.isfinite(_agc_after_x).all()),
        "envelope AGC output finite",
    )
    check("_retry_index < 5" in (ENGINE / "local_tts_providers.py").read_text(encoding="utf-8"), "best-take retries raised to 5 extra takes")
    try:
        import local_tts_providers as _ltp_agc

        class _FakeStubbornFix:
            def __init__(self):
                self.calls = 0

            def generate(self, **kwargs):
                self.calls += 1
                return _agc_am.copy()

        _prov_agc = object.__new__(_ltp_agc.Maya2Provider)
        _prov_agc.config = _ltp_agc.LocalTTSConfig.from_env()
        _prov_agc.sample_rate = 24000
        _prov_agc._warned_normalize = False
        _prov_agc.tts = _FakeStubbornFix()
        _item_agc = {"index": 0, "speaker_id": "spk1", "tts_seed": 139, "locked_voice": "Ahana"}
        _samples_agc, _rate_agc = _prov_agc.synthesize("परीक्षण पंक्ति है।", _item_agc, attempt=0)
        _rq_agc = _item_agc.get("maya2_raw_quality") or {}
        check(_prov_agc.tts.calls == 6, "stubborn trembling take uses all 6 attempts")
        check(_rq_agc.get("envelope_stabilized") is True, "envelope stabilization applied to stubborn take")
        check(
            float(_rq_agc.get("amp_tremor_ratio") or 1.0) < 0.30,
            "stubborn take final amp tremor below threshold",
        )
        check(bool(_np_fix.isfinite(_samples_agc).all()), "stubborn-take output finite")
    except Exception as _exc_agc:
        check(False, f"AGC stubborn-provider test raised {_exc_agc!r}")

    if FAILURES:
        print(f"hybrid_translation_test: {len(FAILURES)} FAILURES")
        return 1
    print("hybrid_translation_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
