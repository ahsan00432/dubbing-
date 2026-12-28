from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import traceback
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable
import shutil

from tqdm.auto import tqdm


class GPUWorkerError(RuntimeError):
    def __init__(
        self,
        failures: list[tuple[str, int, int]],
        terminated_workers: list[tuple[str, int]],
        worker_errors: list[dict[str, Any]] | None = None,
    ) -> None:
        self.failures = tuple(failures)
        self.failed_gpu_ids = tuple(gpu_id for gpu_id, _, _ in failures)
        self.terminated_gpu_ids = tuple(
            gpu_id for gpu_id, _ in terminated_workers
        )
        self.worker_errors = tuple(worker_errors or ())
        details = (
            "GPU worker process(es) failed: "
            f"{[(pid, exitcode) for _, pid, exitcode in failures]} "
            f"on GPU(s) {list(self.failed_gpu_ids)}"
        )
        if terminated_workers:
            details += (
                "; terminated remaining worker(s): "
                f"{[pid for _, pid in terminated_workers]} "
                f"on GPU(s) {list(self.terminated_gpu_ids)}"
            )
        for error in self.worker_errors:
            details += (
                f"\nWorker error on GPU {error['gpu_id']} "
                f"({error['error_type']}): {error['message']}"
            )
            worker_traceback = error.get("traceback")
            if worker_traceback:
                details += f"\n{worker_traceback}"
        super().__init__(details)


def available_cuda_device_ids(maximum: int | None = None) -> tuple[str, ...]:
    """Return visible CUDA device IDs, or an empty tuple on any CUDA error."""
    try:
        import torch

        device_count = int(torch.cuda.device_count())
        if device_count < 0:
            print(
                f"AUDIO_REALISM_WARNING: CUDA reported invalid device count {device_count}.",
                flush=True,
            )
            return ()
        selected_count = device_count if maximum is None else min(device_count, int(maximum))
        if selected_count < 0:
            return ()
        return tuple(str(index) for index in range(selected_count))
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: CUDA device enumeration failed; continuing "
            f"without GPU worker IDs: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return ()


def run_command(args: list[str], *, env: dict[str, str] | None = None, cwd: str | None = None) -> None:
    print("+", subprocess.list2cmdline(args), flush=True)
    subprocess.run(args, check=True, env=env, cwd=cwd)


def _ffmpeg_args(args: Iterable[str]) -> list[str]:
    cleaned = []
    skip_loglevel_value = False
    for arg in map(str, args):
        if skip_loglevel_value:
            skip_loglevel_value = False
            continue
        if arg == "-loglevel":
            skip_loglevel_value = True
        elif arg not in {"-hide_banner", "-y"}:
            cleaned.append(arg)
    if skip_loglevel_value:
        raise ValueError("FFmpeg -loglevel option is missing its value.")
    return ["-hide_banner", "-loglevel", "error", "-y", *cleaned]


def validate_ffmpeg_output(path: str | Path) -> None:
    output = str(path)
    if output == "-" or output.startswith("pipe:"):
        return
    destination = Path(output)
    if not destination.is_file() or destination.stat().st_size <= 1024:
        raise RuntimeError(
            f"FFmpeg output is missing or incomplete (expected >1024 bytes): {destination}"
        )


def ffmpeg(*args: str) -> None:
    command_args = _ffmpeg_args(args)
    run_command(["ffmpeg", *command_args])
    if command_args:
        validate_ffmpeg_output(command_args[-1])


def run_ffmpeg_with_progress(
    args: list[str],
    *,
    duration_seconds: float,
    description: str,
) -> None:
    if duration_seconds <= 0:
        raise ValueError(f"FFmpeg progress duration must be positive, got {duration_seconds}.")
    normalized_args = _ffmpeg_args(args)
    command = [
        "ffmpeg",
        *normalized_args[:4],
        "-nostats",
        "-progress",
        "pipe:1",
        *normalized_args[4:],
    ]
    print("+", subprocess.list2cmdline(command), flush=True)
    errors = []
    with tqdm(
        total=duration_seconds,
        desc=description,
        unit="s",
        position=1,
        leave=False,
        dynamic_ncols=True,
    ) as progress:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        if process.stdout is None:
            raise RuntimeError("Unable to read FFmpeg progress output.")
        for line in process.stdout:
            line = line.strip()
            if line.startswith("out_time="):
                timestamp = line.partition("=")[2]
                try:
                    hours, minutes, seconds = timestamp.split(":")
                    elapsed = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
                except (ValueError, TypeError):
                    continue
                progress.n = min(progress.total or elapsed, max(progress.n, elapsed))
                progress.refresh()
            elif line and not line.startswith(
                (
                    "frame=",
                    "fps=",
                    "stream_",
                    "bitrate=",
                    "total_size=",
                    "out_time_",
                    "dup_frames=",
                    "drop_frames=",
                    "speed=",
                    "progress=",
                )
            ):
                errors.append(line)
        return_code = process.wait()
        if return_code:
            detail = "\n".join(errors[-20:])
            raise RuntimeError(
                f"FFmpeg failed with exit code {return_code} while {description}."
                + (f"\n{detail}" if detail else "")
            )
        if progress.total is not None and progress.n < progress.total:
            progress.update(progress.total - progress.n)
    if normalized_args:
        validate_ffmpeg_output(normalized_args[-1])


def require_binary(name: str) -> str:
    import shutil

    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Required executable {name!r} is not on PATH.")
    return path


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _free_vram_gib_per_gpu() -> dict[int, float] | None:
    """Best-effort per-GPU free VRAM (GiB) via nvidia-smi; None when unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None
        free: dict[int, float] = {}
        for line in (result.stdout or "").splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == 2:
                free[int(parts[0])] = float(parts[1]) / 1024.0
        return free or None
    except Exception:
        return None


def parallel_worker_capacity(requested_jobs: int) -> int:
    """Round-10 directive thresholds for dual-T4 parallel workers.

    2 concurrent workers require >= 14.0 GiB cgroup-available system RAM AND
    >= 6.0 GiB free VRAM on BOTH cuda:0 and cuda:1. RAM in [9.0, 14.0) GiB or
    any T4 below 6.0 GiB free degrades gracefully to 1 worker with a structured
    warning instead of an OOM/SIGKILL crash."""
    if requested_jobs <= 1:
        return 1
    available_ram = _available_ram_gib()
    ram_ok = available_ram is None or available_ram >= 14.0
    vram = _free_vram_gib_per_gpu()
    vram_ok = True
    vram_note = "VRAM availability unknown"
    if vram:
        required = float(os.environ.get("AHSAN_WORKER_MIN_FREE_VRAM_GIB", "6.0"))
        vram_note = ", ".join(
            f"cuda:{idx}={gib:.1f} GiB free" for idx, gib in sorted(vram.items())
        )
        if len(vram) >= 2:
            vram_ok = all(gib >= required for gib in vram.values())
        else:
            vram_ok = all(gib >= required for gib in vram.values())
    if ram_ok and vram_ok:
        return requested_jobs
    reasons = []
    if not ram_ok:
        if available_ram is None:
            reasons.append("cgroup RAM availability unknown")
        else:
            reasons.append(f"cgroup RAM {available_ram:.1f} GiB < 14.0 GiB")
    if not vram_ok:
        reasons.append(f"free VRAM < 6.0 GiB on at least one T4 ({vram_note})")
    print(
        "GPU_WORKER_THROTTLE: degrading to 1 concurrent worker: "
        + "; ".join(reasons)
        + f" (requested {requested_jobs}). Thresholds: 2 workers need "
        ">= 14.0 GiB cgroup RAM and >= 6.0 GiB free VRAM on both T4s; "
        "RAM 9.0-14.0 GiB also runs a single worker.",
        flush=True,
    )
    return 1


def run_gpu_workers(
    worker: Callable[..., None],
    gpu_jobs: Iterable[tuple[Any, ...]],
    *,
    description: str = "GPU workers",
    max_retries: int = 0,
    ram_reserve_gib: float | None = None,
    worker_ram_gib: float | None = None,
) -> None:
    import torch.multiprocessing as mp

    if max_retries < 0:
        raise ValueError("GPU worker retry count must not be negative.")
    gpu_jobs = tuple(gpu_jobs)
    if not gpu_jobs:
        return
    worker_cap = parallel_worker_capacity(len(gpu_jobs))
    if worker_cap < len(gpu_jobs):
        for start in range(0, len(gpu_jobs), worker_cap):
            run_gpu_workers(
                worker,
                gpu_jobs[start : start + worker_cap],
                description=description,
                max_retries=max_retries,
                ram_reserve_gib=ram_reserve_gib,
                worker_ram_gib=worker_ram_gib,
            )
        return
    available_ram = _available_ram_gib()
    worker_limit = _ram_safe_worker_limit(
        len(gpu_jobs),
        available_ram_gib=available_ram,
        reserve_gib=ram_reserve_gib,
        worker_ram_gib=worker_ram_gib,
    )
    if worker_limit < len(gpu_jobs):
        worker_memory = (
            worker_ram_gib
            if worker_ram_gib is not None
            else float(os.environ.get("AHSAN_GPU_WORKER_RAM_GB", "8"))
        )
        ram_reserve = (
            ram_reserve_gib
            if ram_reserve_gib is not None
            else float(os.environ.get("AHSAN_RAM_RESERVE_GB", "6"))
        )
        ram_text = (
            f"{available_ram:.1f} GiB available"
            if available_ram is not None
            else "RAM availability unknown"
        )
        print(
            f"RAM guard: {ram_text}; limiting this batch to "
            f"{worker_limit} concurrent GPU worker(s) to stay within the "
            f"{os.environ.get('AHSAN_MAX_RAM_GB', '30')} GiB budget "
            f"({worker_memory:.1f} GiB per worker plus "
            f"{ram_reserve:.1f} GiB reserved).",
            flush=True,
        )
        for start in range(0, len(gpu_jobs), worker_limit):
            run_gpu_workers(
                worker,
                gpu_jobs[start : start + worker_limit],
                description=description,
                max_retries=max_retries,
                ram_reserve_gib=ram_reserve_gib,
                worker_ram_gib=worker_ram_gib,
            )
        return
    if len(gpu_jobs) > 1:
            worker_memory = (
                worker_ram_gib
                if worker_ram_gib is not None
                else float(os.environ.get("AHSAN_GPU_WORKER_RAM_GB", "8"))
            )
            ram_reserve = (
                ram_reserve_gib
                if ram_reserve_gib is not None
                else float(os.environ.get("AHSAN_RAM_RESERVE_GB", "6"))
            )
            ram_text = (
                f"{available_ram:.1f} GiB available"
                if available_ram is not None
                else "RAM availability unknown"
            )
            print(
                f"Starting {len(gpu_jobs)} GPU workers concurrently: {ram_text}, "
                f"{worker_memory:.1f} GiB estimated per worker and "
                f"{ram_reserve:.1f} GiB reserved.",
                flush=True,
            )
    context = mp.get_context("spawn")
    error_dir = Path(tempfile.mkdtemp(prefix="ahsan_gpu_worker_errors_"))
    processes = []
    worker_gpu_ids = []
    worker_error_paths = []
    try:
        for index, (gpu_id, *job_args) in enumerate(gpu_jobs):
            gpu_label = str(gpu_id)
            error_path = error_dir / f"worker-{index}.json"
            process = context.Process(
                target=_gpu_worker_entry,
                args=(worker, gpu_label, str(error_path), *job_args),
            )
            process.start()
            processes.append(process)
            worker_gpu_ids.append(gpu_label)
            worker_error_paths.append(error_path)
    except BaseException:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        shutil.rmtree(error_dir, ignore_errors=True)
        raise

    completed = set()
    failures: list[tuple[str, int, int]] = []
    terminated_workers: list[tuple[str, int]] = []
    worker_errors: list[dict[str, Any]] = []
    gpu_job_rows = tuple(gpu_jobs)

    def stop_workers() -> None:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()

    try:
        with tqdm(
            total=len(processes),
            desc=description,
            unit="worker",
            position=1,
            leave=False,
            dynamic_ncols=True,
        ) as progress:
            while len(completed) < len(processes):
                for index, process in enumerate(processes):
                    if index in completed or process.is_alive():
                        continue
                    process.join()
                    completed.add(index)
                    progress.update(1)
                    if process.exitcode != 0:
                        failures.append(
                            (index, worker_gpu_ids[index], process.pid, process.exitcode)
                        )
                        worker_error = _read_gpu_worker_error(
                            worker_error_paths[index]
                        )
                        if worker_error is not None:
                            worker_errors.append(worker_error)
                if failures:
                    if max_retries > 0:
                        failed_indices = {
                            _findex for _findex, _gpu_id, _pid, _exitcode in failures
                        }
                        recovery_indices = sorted(
                            failed_indices
                            | (set(range(len(processes))) - completed)
                        )
                        terminated_workers = [
                            (worker_gpu_ids[index], processes[index].pid)
                            for index in recovery_indices
                            if processes[index].is_alive()
                        ]
                        stop_workers()
                        failures.clear()
                        alternate_gpu_ids = sorted(
                            set(worker_gpu_ids) | {"0", "1"}
                        )
                        for index in recovery_indices:
                            original_gpu_id, *job_args = gpu_job_rows[index]
                            original_gpu_id = str(original_gpu_id)
                            candidates = [
                                gpu_id for gpu_id in alternate_gpu_ids
                                if gpu_id != original_gpu_id
                            ]
                            recovered = False
                            last_failure = None
                            for retry_index in range(max_retries):
                                retry_gpu_id = candidates[
                                    retry_index % len(candidates)
                                ]
                                retry_error_path = (
                                    error_dir
                                    / f"retry-{index}-{retry_index}.json"
                                )
                                retry_process = context.Process(
                                    target=_gpu_worker_entry,
                                    args=(
                                        worker,
                                        retry_gpu_id,
                                        str(retry_error_path),
                                        *job_args,
                                    ),
                                )
                                retry_process.start()
                                retry_process.join()
                                if retry_process.exitcode == 0:
                                    if index not in completed:
                                        completed.add(index)
                                        progress.update(1)
                                    if len(job_args) >= 2:
                                        retry_output_dir = Path(str(job_args[1]))
                                        retry_manifest = (
                                            retry_output_dir / f"manifest_gpu{retry_gpu_id}.json"
                                        )
                                        failed_manifest = (
                                            retry_output_dir / f"manifest_gpu{original_gpu_id}.json"
                                        )
                                        if (
                                            retry_output_dir.is_dir()
                                            and retry_manifest.is_file()
                                        ):
                                            shutil.copy2(retry_manifest, failed_manifest)
                                    print(
                                        f"WARNING: GPU {original_gpu_id} worker failed; "
                                        f"recovered its job on GPU {retry_gpu_id}.",
                                        flush=True,
                                    )
                                    recovered = True
                                    break
                                last_failure = (
                                    index,
                                    retry_gpu_id,
                                    retry_process.pid,
                                    retry_process.exitcode,
                                )
                                worker_error = _read_gpu_worker_error(
                                    retry_error_path
                                )
                                if worker_error is not None:
                                    worker_errors.append(worker_error)
                            if not recovered and last_failure is not None:
                                failures.append(last_failure)
                        break
                    terminated_workers = [
                        (worker_gpu_ids[index], process.pid)
                        for index, process in enumerate(processes)
                        if process.is_alive()
                    ]
                    stop_workers()
                    break
                if len(completed) < len(processes):
                    import time

                    time.sleep(0.5)
    except BaseException:
        stop_workers()
        shutil.rmtree(error_dir, ignore_errors=True)
        raise
    shutil.rmtree(error_dir, ignore_errors=True)
    if failures:
        _error_failures = [
            (entry[1], entry[2], entry[3]) if len(entry) == 4 else entry
            for entry in failures
        ]
        raise GPUWorkerError(_error_failures, terminated_workers, worker_errors)


def _read_gpu_worker_error(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"WARNING: Could not read GPU worker error details from {path}: {exc}",
            flush=True,
        )
        return None
    if not isinstance(payload, dict):
        print(
            f"WARNING: GPU worker error details are malformed: {path}",
            flush=True,
        )
        return None
    return payload


def _gpu_worker_entry(
    worker: Callable[..., None],
    gpu_id: str,
    error_path: str,
    *job_args,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    try:
        import torch

        torch.set_num_threads(2)
        try:
            # Pin the (single visible) device context so cuda:1 workers never
            # leave a default context on cuda:0 (~0.8-1.2 GiB context bloat).
            torch.cuda.set_device(0)
        except Exception:
            pass
        worker(gpu_id, *job_args)
    except BaseException as exc:
        error = {
            "gpu_id": gpu_id,
            "pid": os.getpid(),
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc()[-8000:],
        }
        try:
            Path(error_path).write_text(
                json.dumps(error, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as write_error:
            print(
                f"WARNING: Could not persist GPU worker error details: "
                f"{write_error}",
                flush=True,
            )
        raise


def balanced_text_midpoint(items: list[dict], text_key: str) -> int:
    if len(items) < 2:
        raise ValueError("At least two items are required for a two-GPU split.")
    weights = [max(1, len(str(item.get(text_key, "")).strip())) for item in items]
    total_weight = sum(weights)
    cumulative = 0
    best_midpoint = 1
    best_difference = float("inf")
    for midpoint in range(1, len(items)):
        cumulative += weights[midpoint - 1]
        difference = abs(total_weight - 2 * cumulative)
        if difference < best_difference:
            best_midpoint = midpoint
            best_difference = difference
    return best_midpoint


def balanced_speaker_partitions(
    items: list[dict],
    worker_count: int,
    *,
    speaker_key: str = "speaker_id",
    text_key: str = "translation",
) -> list[list[dict]]:
    if worker_count < 1:
        raise ValueError(f"Worker count must be positive, got {worker_count}.")
    partitions: list[list[dict]] = [[] for _ in range(worker_count)]
    if not items:
        return partitions
    groups: dict[str, list[dict]] = {}
    for item in items:
        speaker_id = str(item.get(speaker_key) or "spk1")
        groups.setdefault(speaker_id, []).append(item)
    if len(groups) == 1 and worker_count > 1 and len(items) > 1:
        midpoint = balanced_text_midpoint(items, text_key)
        partitions[0].extend(items[:midpoint])
        partitions[1].extend(items[midpoint:])
        return partitions

    loads = [0] * worker_count
    ordered_groups = sorted(
        groups.values(),
        key=lambda group: (
            -sum(max(1, len(str(item.get(text_key, "")).strip())) for item in group),
            str(group[0].get(speaker_key) or "spk1"),
        ),
    )
    for group in ordered_groups:
        worker_index = min(range(worker_count), key=lambda index: (loads[index], index))
        partitions[worker_index].extend(group)
        loads[worker_index] += sum(
            max(1, len(str(item.get(text_key, "")).strip())) for item in group
        )
    for partition in partitions:
        partition.sort(key=lambda item: int(item.get("index", 0)))
    return partitions


def configure_t4_inference(torch, *, device: int = 0) -> bool:
    """Best-effort T4 memory fraction; never raises on CUDA/driver errors.

    Round-10 directive: enforce AHSAN_LLM_GPU_RESERVE_GIB (default 2.2 GiB)
    reserved on each 15.0 GiB T4 -> ~12.8 GiB usable per GPU, so Qwen3-14B
    (4-bit balanced) + Maya2/OmniVoice/Whisper QA never cross into OOM during
    KV-cache or batch-synthesis spikes."""
    try:
        if not bool(torch.cuda.is_available()):
            return False
        get_device_properties = getattr(torch.cuda, "get_device_properties", None)
        set_memory_fraction = getattr(
            torch.cuda, "set_per_process_memory_fraction", None
        )
        if not callable(get_device_properties) or not callable(set_memory_fraction):
            return False
        properties = get_device_properties(device)
        if (properties.major, properties.minor) != (7, 5):
            return False
        total_gib = float(getattr(properties, "total_memory", 0) or 0) / (1024 ** 3)
        reserve_gib = float(os.environ.get("AHSAN_LLM_GPU_RESERVE_GIB", "2.2"))
        reserve_gib = max(0.0, min(reserve_gib, total_gib * 0.5))
        if total_gib > 0:
            fraction = (total_gib - reserve_gib) / total_gib
        else:
            fraction = 0.85
        fraction = max(0.30, min(0.98, fraction))
        set_memory_fraction(fraction, device=device)
        return True
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: T4 inference memory tuning skipped: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return False


def release_gpu_memory(tag: str = "") -> None:
    """Collect Python objects and clear CUDA caches without ever raising."""
    label = f" [{tag}]" if tag else ""
    safe_cuda_cleanup(label=label)


def release_vram() -> None:
    release_gpu_memory()


def sanitize_audio_array(audio, *, channels: int | None = None):
    import numpy as np

    try:
        samples = np.array(audio, dtype=np.float32, copy=True)
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Could not convert audio array; using silence: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        samples = np.zeros((1, max(1, channels or 1)), dtype=np.float32)
    if samples.ndim == 0:
        samples = samples.reshape(1, 1)
    elif samples.ndim == 1:
        samples = samples[:, None]
    elif samples.ndim > 2:
        samples = samples.reshape(samples.shape[0], -1)
    samples = np.nan_to_num(
        samples,
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if channels is not None:
        try:
            channels = max(1, int(channels))
        except Exception:
            channels = 1
        if samples.shape[1] == 1 and channels > 1:
            samples = np.repeat(samples, channels, axis=1)
        elif samples.shape[1] > channels:
            samples = samples[:, :channels]
        elif samples.shape[1] < channels:
            padding = np.zeros(
                (len(samples), channels - samples.shape[1]),
                dtype=np.float32,
            )
            samples = np.concatenate((samples, padding), axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _audio_cache_limit_bytes() -> int:
    try:
        limit_gib = float(os.environ.get("AHSAN_AUDIO_CACHE_GB", "3"))
        if not 0 < limit_gib <= 30:
            raise ValueError(limit_gib)
        return int(limit_gib * (1024**3))
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: Invalid AHSAN_AUDIO_CACHE_GB; using 3 GiB: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return 3 * (1024**3)


def _decoded_audio_nbytes(path: str | Path) -> int:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return max(0, int(info.frames) * int(info.channels) * 4)
    except Exception:
        return 0


def _load_audio(filename: str) -> tuple[Any, int]:
    import numpy as np

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(
            filename,
            dtype="float32",
            always_2d=True,
        )
        audio = sanitize_audio_array(audio)
        if audio.shape[0] == 0:
            raise RuntimeError(f"Audio file contains no samples: {filename}")
        rate = max(1, int(sample_rate))
        audio.setflags(write=False)
        return audio, rate
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Could not read {filename!r}; using bounded "
            f"silence: {type(exc).__name__}: {exc}",
            flush=True,
        )
        rate = 48_000
        audio = np.zeros((rate, 2), dtype=np.float32)
        audio.setflags(write=False)
        return audio, rate


@lru_cache(maxsize=2)
def _read_audio_cached(
    filename: str,
    size_bytes: int,
    modified_ns: int,
) -> tuple[Any, int]:
    return _load_audio(filename)


def clear_audio_cache() -> int:
    import gc

    cached_entries = _read_audio_cached.cache_info().currsize
    _read_audio_cached.cache_clear()
    gc.collect()
    return cached_entries


def _malloc_trim() -> bool:
    """Return freed glibc heap pages to the OS (Linux cgroup health). Best-effort."""
    try:
        import ctypes
        import sys

        if sys.platform != "linux":
            return False
        ctypes.CDLL(None).malloc_trim(0)
        return True
    except Exception:
        return False


def release_stage_resources(tag: str = "") -> int:
    """Strict leak-free teardown (applies at every stage exit via _run_stage
    and at heavy sub-phase handoffs):
      1. clear the decoded-audio cache,
      2. gc.collect() twice,
      3. empty_cache + ipc_collect on EVERY visible CUDA device,
      4. malloc_trim(0) so _available_ram_gib() stays healthy on long runs.
    Never raises; returns the number of cached audio entries released."""
    import gc

    cached_entries = clear_audio_cache()
    if cached_entries:
        label = f" after {tag}" if tag else ""
        print(
            f"Released {cached_entries} cached audio entr"
            f"{'y' if cached_entries == 1 else 'ies'}{label}.",
            flush=True,
        )
    gc.collect()
    gc.collect()
    release_gpu_memory(tag)
    _malloc_trim()
    return cached_entries


def read_audio_cached(
    path: str | Path,
    *,
    expected_sample_rate: int | None = None,
) -> tuple[Any, int]:
    try:
        import numpy as np

        source = Path(path).resolve()
        stat = source.stat()
        cache_limit = _audio_cache_limit_bytes()
        decoded_size = _decoded_audio_nbytes(source)
        if decoded_size > cache_limit // 2:
            audio, sample_rate = _load_audio(str(source))
        else:
            audio, sample_rate = _read_audio_cached(
                str(source),
                stat.st_size,
                stat.st_mtime_ns,
            )
        if expected_sample_rate is not None and sample_rate != expected_sample_rate:
            print(
                f"AUDIO_REALISM_WARNING: Expected {expected_sample_rate} Hz at "
                f"{source}; got {sample_rate} Hz. Using the decoded rate.",
                flush=True,
            )
        return sanitize_audio_array(audio), max(1, int(sample_rate))
    except Exception as exc:
        import numpy as np

        rate = max(1, int(expected_sample_rate or os.environ.get("AHSAN_AUDIO_RATE", 48_000) or 48_000))
        print(
            f"AUDIO_REALISM_WARNING: Missing or unreadable audio stem {path!r}; "
            f"using one second of finite stereo silence: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return np.zeros((rate, 2), dtype=np.float32), rate


def pin_audio_cache(paths: Iterable[str | Path]) -> tuple[tuple[Any, int], ...]:
    sources = tuple(Path(path).resolve() for path in paths)
    cache_limit = _audio_cache_limit_bytes()
    decoded_sizes = tuple(_decoded_audio_nbytes(path) for path in sources)
    if (
        sum(decoded_sizes) > cache_limit
        or any(size > cache_limit // 2 for size in decoded_sizes)
    ):
        print(
            "RAM guard: separated audio stems exceed the "
            f"{cache_limit / (1024**3):.1f} GiB in-memory cache budget; "
            "using bounded per-stage reads instead.",
            flush=True,
        )
        return ()
    return tuple(read_audio_cached(path) for path in sources)


def _available_ram_gib() -> float | None:
    max_ram_gib = float(os.environ.get("AHSAN_MAX_RAM_GB", "30"))
    if not 0 < max_ram_gib <= 30:
        raise ValueError(
            f"AHSAN_MAX_RAM_GB must be in (0, 30], got {max_ram_gib}."
        )
    configured_limit_bytes = int(max_ram_gib * (1024**3))

    cgroup_files = (
        (
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory.current"),
            Path("/sys/fs/cgroup/memory.stat"),
            ("inactive_file",),
            "file",
            "shmem",
        ),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.stat"),
            ("total_inactive_file", "inactive_file"),
            "total_cache",
            "total_shmem",
        ),
    )
    for (
        limit_path,
        usage_path,
        stat_path,
        inactive_file_keys,
        file_cache_key,
        shmem_key,
    ) in cgroup_files:
        try:
            limit_value = limit_path.read_text(encoding="utf-8").strip()
            usage_bytes = int(usage_path.read_text(encoding="utf-8").strip())
            if limit_value == "max":
                continue
            limit_bytes = int(limit_value)
        except (OSError, ValueError):
            continue
        if limit_bytes >= 1 << 60:
            continue
        stat_values = {}
        try:
            for line in stat_path.read_text(encoding="utf-8").splitlines():
                key, value = line.split(maxsplit=1)
                stat_values[key] = int(value)
        except (OSError, ValueError):
            pass
        inactive_file_bytes = max(
            (stat_values.get(key, 0) for key in inactive_file_keys),
            default=0,
        )
        file_cache_bytes = max(
            stat_values.get(file_cache_key, 0)
            - stat_values.get(shmem_key, 0),
            0,
        )
        reclaimable_bytes = min(
            usage_bytes,
            max(inactive_file_bytes, file_cache_bytes),
        )
        usage_bytes = max(0, usage_bytes - reclaimable_bytes)
        effective_limit = min(configured_limit_bytes, limit_bytes)
        return max(
            0,
            min(
                limit_bytes - usage_bytes,
                effective_limit - usage_bytes,
            ),
        ) / (1024**3)

    try:
        memory = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            memory[key] = int(value.strip().split()[0]) * 1024
        total_bytes = memory["MemTotal"]
        available_bytes = memory["MemAvailable"]
    except (OSError, KeyError, ValueError):
        return None
    used_bytes = total_bytes - available_bytes
    return max(
        0,
        min(
            available_bytes,
            min(total_bytes, configured_limit_bytes) - used_bytes,
        ),
    ) / (1024**3)


def _ram_safe_worker_limit(
    job_count: int,
    *,
    available_ram_gib: float | None,
    reserve_gib: float | None = None,
    worker_ram_gib: float | None = None,
) -> int:
    if job_count < 1:
        raise ValueError(f"GPU job count must be positive, got {job_count}.")
    if available_ram_gib is None:
        return job_count
    if worker_ram_gib is None:
        worker_ram_gib = float(os.environ.get("AHSAN_GPU_WORKER_RAM_GB", "8"))
    if reserve_gib is None:
        reserve_gib = float(os.environ.get("AHSAN_RAM_RESERVE_GB", "6"))
    if worker_ram_gib <= 0 or reserve_gib < 0:
        raise ValueError(
            "GPU worker RAM must be positive and RAM reserve must be non-negative."
        )
    if available_ram_gib < worker_ram_gib:
        raise MemoryError(
            f"Only {available_ram_gib:.1f} GiB RAM is available; refusing to start "
            f"a GPU worker that requires an estimated {worker_ram_gib:.1f} GiB."
        )
    usable_gib = max(0.0, available_ram_gib - reserve_gib)
    safe_count = max(1, int(usable_gib // worker_ram_gib))
    return min(job_count, safe_count)


def input_signature(files: Iterable[Path]) -> str:
    entries = []
    for path in sorted(files):
        stat = path.stat()
        entries.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def checkpoint_path(root: Path, run_id: str, stage: str) -> Path:
    return root / run_id / f"{stage}.json"


def checkpoint_is_done(path: Path, signature: str, outputs: Iterable[Path]) -> bool:
    output_paths = list(outputs)
    if not path.is_file() or not all(
        _is_valid_stage_output(item, minimum_size=1024)
        for item in output_paths
    ):
        print(
            f"WARNING: Checkpoint {path} has missing, undersized, or invalid outputs; "
            "rerunning the stage.",
            flush=True,
        )
        return False
    try:
        state = read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"WARNING: Cannot read checkpoint {path}; rerunning the stage: {exc}",
            flush=True,
        )
        return False
    if not isinstance(state, dict):
        print(
            f"WARNING: Checkpoint {path} is not a JSON object; rerunning the stage.",
            flush=True,
        )
        return False
    return state.get("status") == "done" and state.get("input_signature") == signature


def _is_valid_stage_output(path: Path, *, minimum_size: int = 0) -> bool:
    if not path.is_file():
        return False
    try:
        suffix = path.suffix.casefold()
        # Text artifacts (JSON/SRT/etc.) are validated by content below,
        # not by the media-oriented size floor checkpoint_is_done applies:
        # a one-line profile JSON or SRT is legitimately far below 1024
        # bytes and must not make its stage permanently un-resumable.
        effective_minimum = (
            0 if suffix in {".json", ".srt", ".vtt", ".txt", ".md"} else minimum_size
        )
        if path.stat().st_size <= effective_minimum:
            return False
        if suffix == ".json":
            read_json(path)
        elif suffix == ".wav":
            with path.open("rb") as audio_file:
                header = audio_file.read(12)
            if (
                len(header) < 12
                or header[:4] not in (b"RIFF", b"RF64")
                or header[8:12] != b"WAVE"
            ):
                return False
            import soundfile as sf

            info = sf.info(str(path))
            if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                return False
        elif suffix == ".mp4":
            with path.open("rb") as video_file:
                header = video_file.read(12)
            if len(header) < 12 or header[4:8] != b"ftyp":
                return False
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
        print(
            f"WARNING: Invalid stage output {path}; rerunning the stage: {exc}",
            flush=True,
        )
        return False
    return True


def save_checkpoint(
    path: Path,
    stage: str,
    signature: str,
    outputs: Iterable[Path],
    details: dict[str, Any] | None = None,
) -> None:
    output_paths = list(outputs)
    invalid_outputs = [
        item for item in output_paths if not _is_valid_stage_output(item)
    ]
    if invalid_outputs:
        raise RuntimeError(f"Cannot checkpoint missing or empty stage outputs: {invalid_outputs}")
    write_json(
        path,
        {
            "stage": stage,
            "status": "done",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "input_signature": signature,
            "outputs": [str(item) for item in output_paths],
            "details": details or {},
        },
    )


def gpu_preflight() -> None:
    """Fatal, clearly reported dual-GPU requirement with guarded device reads."""
    import torch

    try:
        available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if available else 0
    except Exception as exc:
        raise RuntimeError(
            "CUDA device preflight failed. Enable a dual-T4 accelerator in Kaggle "
            f"and restart the runtime. Details: {type(exc).__name__}: {exc}"
        ) from exc
    if not available or device_count < 2:
        raise RuntimeError(
            "This pipeline requires two visible CUDA GPUs. In Kaggle, enable a dual-T4 accelerator."
        )
    for index in (0, 1):
        try:
            props = torch.cuda.get_device_properties(index)
            print(
                f"GPU {index}: {props.name}, {props.total_memory / (1024**3):.1f} GiB",
                flush=True,
            )
        except Exception as exc:
            print(
                f"AUDIO_REALISM_WARNING: Could not read properties for GPU {index}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )



def safe_cuda_cleanup(torch_module: Any = None, *, label: str = "") -> bool:
    """Best-effort CUDA empty_cache/ipc_collect; catches every Exception."""
    try:
        import gc

        gc.collect()
        if torch_module is None:
            try:
                import torch as torch_module
            except Exception as exc:
                print(
                    f"AUDIO_REALISM_WARNING: CUDA cleanup skipped{label}: "
                    f"PyTorch unavailable ({type(exc).__name__}: {exc}).",
                    flush=True,
                )
                return False
        cuda = getattr(torch_module, "cuda", None)
        if cuda is None:
            return False
        try:
            available = bool(cuda.is_available())
        except Exception as exc:
            print(
                f"AUDIO_REALISM_WARNING: CUDA availability check failed{label}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return False
        if not available:
            return False
        try:
            device_count = int(cuda.device_count() or 0)
        except Exception:
            device_count = 0
        if device_count < 1:
            device_count = 1
        for dev_id in range(device_count):
            try:
                with cuda.device(dev_id):
                    cuda.empty_cache()
                    ipc_collect = getattr(cuda, "ipc_collect", None)
                    if callable(ipc_collect):
                        ipc_collect()
            except Exception as exc:
                print(
                    f"AUDIO_REALISM_WARNING: CUDA cleanup on device {dev_id} "
                    f"failed{label}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        return True
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Unexpected CUDA cleanup failure{label}: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return False


def _safe_atempo_chain(rate: float) -> str:
    filters = []
    remaining = float(rate)
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.8f}")
    return ",".join(filters)


def _safe_stretched_result(candidate, original, rate, sample_rate, backend):
    import numpy as np

    try:
        stretched = sanitize_audio_array(candidate, channels=original.shape[1])
        if stretched.shape[0] < 8 or not np.isfinite(stretched).all():
            return None
        expected = original.shape[0] / max(1e-6, float(rate))
        if expected > 0 and abs(stretched.shape[0] - expected) / expected > 0.35:
            return None
        peak = float(np.max(np.abs(stretched)))
        if peak > 0.999:
            stretched = stretched * (0.999 / peak)
        return np.ascontiguousarray(stretched, dtype=np.float32), backend
    except Exception:
        return None


def safe_time_stretch(
    audio,
    sample_rate: int,
    rate: float,
    *,
    label: str = "audio",
    min_rate: float = 0.94,
    max_rate: float = 1.30,
) -> tuple[Any, str, float]:
    """Guarded pitch-preserving stretch chain; returns unstretched audio on failure.

    Returns ``(samples, backend, effective_rate)``. It checks the rubberband CLI
    before importing pyrubberband and checks ffmpeg availability before invoking
    a subprocess. Every backend is wrapped in ``try ... except Exception``.
    """
    import numpy as np

    original = sanitize_audio_array(audio)
    try:
        sr = max(1, int(sample_rate))
        low = max(0.5, float(min_rate))
        high = min(2.0, max(low + 0.01, float(max_rate)))
        requested = float(np.clip(float(rate), low, high))
        if not math.isfinite(requested) or abs(requested - 1.0) < 0.01:
            return original, "none", 1.0
        if original.shape[0] < 16:
            return original, "too_short", 1.0
        backends = []

        # Direct rubberband CLI backend first (cycle 2 stage 7): explicit
        # --crisp 5 transient definition and --formant preservation.
        rubberband_binary = shutil.which("rubberband")
        if rubberband_binary:
            try:
                import soundfile as sf

                with tempfile.TemporaryDirectory(
                    prefix="safe_stretch_rb_"
                ) as temporary_directory:
                    input_path = Path(temporary_directory) / "input.wav"
                    output_path = Path(temporary_directory) / "output.wav"
                    sf.write(str(input_path), original, sr, subtype="PCM_16")
                    # rubberband -t is a TIME ratio (output = input x t);
                    # pyrubberband's rate is a SPEED ratio, so t = 1 / rate.
                    completed = subprocess.run(
                        [
                            rubberband_binary,
                            "-t",
                            f"{1.0 / requested:.6f}",
                            "--crisp",
                            "5",
                            "--formant",
                            "-o",
                            str(output_path),
                            str(input_path),
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    if completed.returncode == 0 and output_path.is_file():
                        stretched, stretched_rate = sf.read(
                            str(output_path),
                            dtype="float32",
                            always_2d=True,
                        )
                        if stretched_rate == sr and len(stretched):
                            if (
                                stretched.shape[1] != original.shape[1]
                                and original.shape[1] == 1
                            ):
                                stretched = np.mean(stretched, axis=1, keepdims=True)
                            elif (
                                stretched.shape[1] != original.shape[1]
                                and stretched.shape[1] == 1
                            ):
                                stretched = np.repeat(
                                    stretched, original.shape[1], axis=1
                                )
                            result = _safe_stretched_result(
                                stretched, original, requested, sr, "rubberband_cli"
                            )
                            if result is not None:
                                return result[0], result[1], requested
                    backends.append("rubberband_cli:invalid_output")
            except Exception as exc:
                backends.append(f"rubberband_cli:{type(exc).__name__}")
        else:
            backends.append("rubberband_cli:missing")

        if shutil.which("rubberband"):
            try:
                import pyrubberband as pyrb

                channels = [
                    np.asarray(
                        pyrb.time_stretch(original[:, channel], sr, requested),
                        dtype=np.float32,
                    ).reshape(-1)
                    for channel in range(original.shape[1])
                ]
                minimum = min(len(channel) for channel in channels)
                candidate = np.stack([channel[:minimum] for channel in channels], axis=1)
                result = _safe_stretched_result(candidate, original, requested, sr, "pyrubberband")
                if result is not None:
                    return result[0], result[1], requested
                backends.append("pyrubberband:invalid_output")
            except Exception as exc:
                backends.append(f"pyrubberband:{type(exc).__name__}")
        else:
            backends.append("pyrubberband:rubberband_cli_missing")

        ffmpeg_binary = shutil.which("ffmpeg")
        if ffmpeg_binary:
            try:
                import soundfile as sf

                with tempfile.TemporaryDirectory(prefix="safe_stretch_") as temporary_directory:
                    input_path = Path(temporary_directory) / "input.wav"
                    output_path = Path(temporary_directory) / "stretched.wav"
                    clipped = np.clip(original, -0.999, 0.999)
                    sf.write(str(input_path), clipped, sr, subtype="PCM_16")
                    completed = subprocess.run(
                        [
                            ffmpeg_binary,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(input_path),
                            "-af",
                            _safe_atempo_chain(requested),
                            "-ar",
                            str(sr),
                            "-ac",
                            str(original.shape[1]),
                            "-c:a",
                            "pcm_f32le",
                            str(output_path),
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if completed.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 1024:
                        stretched, stretched_rate = sf.read(
                            str(output_path), dtype="float32", always_2d=True
                        )
                        if int(stretched_rate) == sr:
                            result = _safe_stretched_result(
                                stretched, original, requested, sr, "ffmpeg_atempo"
                            )
                            if result is not None:
                                return result[0], result[1], requested
                    backends.append("ffmpeg_atempo:invalid_output")
            except Exception as exc:
                backends.append(f"ffmpeg_atempo:{type(exc).__name__}")
        else:
            backends.append("ffmpeg_atempo:ffmpeg_missing")

        try:
            import librosa

            stretched = librosa.effects.time_stretch(original.T, rate=requested)
            result = _safe_stretched_result(
                np.asarray(stretched.T, dtype=np.float32),
                original,
                requested,
                sr,
                "librosa_phase_vocoder",
            )
            if result is not None:
                print(
                    "AUDIO_REALISM_WARNING: librosa phase vocoder used as the last "
                    "stretch backend; inspect this clip for metallic artifacts.",
                    flush=True,
                )
                return result[0], result[1], requested
            backends.append("librosa:invalid_output")
        except Exception as exc:
            backends.append(f"librosa:{type(exc).__name__}")

        try:
            import audio_realism

            audio_realism.bump("stretch_fallbacks")
            audio_realism.warn(
                f"{label}: all time-stretch backends failed ({', '.join(backends)}); "
                "using the unstretched finite clip."
            )
        except Exception:
            print(
                "AUDIO_REALISM_WARNING: all time-stretch backends failed; "
                f"using unstretched clip ({', '.join(backends)}).",
                flush=True,
            )
        return original, "unstretched_fallback", 1.0
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Unexpected stretch failure for {label}: "
            f"{type(exc).__name__}: {exc}; using unstretched audio.",
            flush=True,
        )
        return original, "unstretched_fallback", 1.0


def safe_highpass_audio(
    audio,
    sample_rate: int,
    *,
    cutoff_hz: float = 80.0,
    order: int = 1,
    label: str = "audio",
):
    """Gently remove sub-rumble/hum without thinning speech or boosting noise.

    Returns ``(finite_samples, status)``. The filter is a low-order Butterworth
    applied zero-phase when the clip is long enough. Short/silent clips, missing
    SciPy, invalid coefficients, and outputs that lose most of their energy all
    fall back to the original finite samples. No make-up gain is applied.
    """
    import numpy as np

    try:
        original = sanitize_audio_array(audio)
    except Exception as exc:
        print(
            f"AUDIO_CLEANUP_WARNING: {label} could not be sanitized for high-pass; "
            f"using silence: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return np.zeros((1, 1), dtype=np.float32), {
            "label": label,
            "applied": False,
            "reason": "input_conversion_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    status = {
        "label": label,
        "applied": False,
        "cutoff_hz": None,
        "order": None,
        "backend": None,
        "zero_phase": False,
        "before_rms": None,
        "after_rms": None,
        "before_peak": None,
        "after_peak": None,
        "reason": "skipped",
    }
    if original.size == 0 or original.shape[0] < 16:
        status["reason"] = "skipped_short_or_empty"
        return original, status
    try:
        before_rms = float(np.sqrt(np.mean(np.square(original, dtype=np.float64))))
        before_peak = float(np.max(np.abs(original)))
        status.update(
            before_rms=round(before_rms, 8),
            before_peak=round(before_peak, 6),
        )
        if before_peak <= 1e-6 or before_rms <= 1e-8:
            status["reason"] = "skipped_silent"
            return original, status
        sr = max(1, int(sample_rate))
        cutoff = float(cutoff_hz)
        filter_order = max(1, min(2, int(order)))
        if sr < 1000 or not math.isfinite(cutoff) or not 20.0 <= cutoff < sr / 2.0:
            status["reason"] = "invalid_cutoff_or_sample_rate"
            return original, status
        # Availability check: SciPy is optional at runtime.
        try:
            from scipy.signal import butter, sosfilt, sosfiltfilt
        except Exception as exc:
            status["reason"] = "scipy_unavailable"
            status["error"] = f"{type(exc).__name__}: {exc}"
            print(
                f"AUDIO_CLEANUP_WARNING: {label} high-pass skipped because SciPy "
                f"is unavailable: {type(exc).__name__}: {exc}",
                flush=True,
            )
            return original, status
        sos = butter(
            filter_order,
            cutoff,
            btype="highpass",
            fs=sr,
            output="sos",
        )
        minimum_zero_phase_frames = 3 * (2 * len(sos) + 1)
        if original.shape[0] <= minimum_zero_phase_frames:
            filtered = sosfilt(sos, original, axis=0)
            backend = "scipy_sosfilt"
            zero_phase = False
        else:
            filtered = sosfiltfilt(sos, original, axis=0)
            backend = "scipy_sosfiltfilt"
            zero_phase = True
        filtered = sanitize_audio_array(filtered, channels=original.shape[1])
        after_rms = float(np.sqrt(np.mean(np.square(filtered, dtype=np.float64))))
        after_peak = float(np.max(np.abs(filtered)))
        status.update(
            cutoff_hz=round(cutoff, 3),
            order=filter_order,
            backend=backend,
            zero_phase=zero_phase,
            after_rms=round(after_rms, 8),
            after_peak=round(after_peak, 6),
        )
        if (
            not np.isfinite(filtered).all()
            or after_rms < before_rms * 0.20
            or after_peak > before_peak * 1.50
            or after_peak <= 1e-8
        ):
            status["reason"] = "filtered_output_unusable"
            print(
                f"AUDIO_CLEANUP_WARNING: {label} high-pass output rejected; "
                "using unfiltered finite audio.",
                flush=True,
            )
            return original, status
        status["applied"] = True
        status["reason"] = "applied"
        return filtered, status
    except Exception as exc:
        status["reason"] = "filter_exception"
        status["error"] = f"{type(exc).__name__}: {exc}"
        print(
            f"AUDIO_CLEANUP_WARNING: {label} high-pass failed; using unfiltered "
            f"finite audio: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return original, status


def soft_limit_audio(
    audio,
    *,
    ceiling: float = 0.95,
    knee: float = 0.85,
    label: str = "audio",
):
    """Apply a no-make-up-gain soft peak limiter; never raises or clips.

    Only peaks above ``ceiling`` are compressed using a linear soft knee; quiet
    and silent audio is returned unchanged. Any failure falls back to a simple
    finite peak scale or the original finite samples.
    """
    import numpy as np

    try:
        original = sanitize_audio_array(audio)
    except Exception as exc:
        print(
            f"AUDIO_CLEANUP_WARNING: {label} could not be sanitized for limiting; "
            f"using silence: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return np.zeros((1, 1), dtype=np.float32), {
            "label": label,
            "applied": False,
            "reason": "input_conversion_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        safe_ceiling = float(np.clip(float(ceiling), 0.5, 0.999))
        safe_knee = float(np.clip(float(knee), 0.1, safe_ceiling * 0.95))
    except Exception:
        safe_ceiling, safe_knee = 0.95, 0.85
    status = {
        "label": label,
        "applied": False,
        "ceiling": round(safe_ceiling, 4),
        "knee": round(safe_knee, 4),
        "before_peak": None,
        "after_peak": None,
        "before_rms": None,
        "after_rms": None,
        "clipped_before": False,
        "clipped_after": False,
        "reason": "skipped",
    }
    if original.size == 0:
        status["reason"] = "skipped_empty"
        return original, status
    try:
        before_peak = float(np.max(np.abs(original)))
        before_rms = float(np.sqrt(np.mean(np.square(original, dtype=np.float64))))
        status.update(
            before_peak=round(before_peak, 6),
            before_rms=round(before_rms, 8),
            clipped_before=bool(before_peak >= 0.999),
        )
        if before_peak <= safe_ceiling or before_peak <= 1e-8:
            status["reason"] = "below_ceiling"
            return original, status
        magnitude = np.abs(original)
        excess = np.maximum(magnitude - safe_knee, 0.0)
        # No upward expansion: the excess slope is never greater than one.
        scale = min(1.0, (safe_ceiling - safe_knee) / max(before_peak - safe_knee, 1e-9))
        limited = np.sign(original) * (
            np.minimum(magnitude, safe_knee) + excess * scale
        )
        limited = sanitize_audio_array(limited, channels=original.shape[1])
        after_peak = float(np.max(np.abs(limited)))
        if after_peak > safe_ceiling * 1.001:
            limited = limited * (safe_ceiling / after_peak)
            limited = sanitize_audio_array(limited, channels=original.shape[1])
            after_peak = float(np.max(np.abs(limited)))
        after_rms = float(np.sqrt(np.mean(np.square(limited, dtype=np.float64))))
        status.update(
            applied=True,
            reason="soft_knee_limited",
            after_peak=round(after_peak, 6),
            after_rms=round(after_rms, 8),
            clipped_after=bool(after_peak >= 0.999),
        )
        if not np.isfinite(limited).all() or after_peak > safe_ceiling * 1.01:
            raise RuntimeError("soft limiter produced invalid output")
        return limited, status
    except Exception as exc:
        status["reason"] = "limiter_exception_hard_scaled"
        status["error"] = f"{type(exc).__name__}: {exc}"
        try:
            fallback_peak = float(np.max(np.abs(original)))
            if fallback_peak > safe_ceiling:
                fallback = original * (safe_ceiling / fallback_peak)
            else:
                fallback = original
            fallback = sanitize_audio_array(fallback, channels=original.shape[1])
            status["after_peak"] = round(float(np.max(np.abs(fallback))), 6)
            status["after_rms"] = round(
                float(np.sqrt(np.mean(np.square(fallback, dtype=np.float64)))), 8
            )
        except Exception:
            fallback = np.zeros_like(original, dtype=np.float32)
            status["reason"] = "limiter_exception_silence"
        print(
            f"AUDIO_CLEANUP_WARNING: {label} soft limiter failed; using finite "
            f"hard-scaled fallback: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return fallback, status


def disk_free_gib(path) -> float:
    """Round-14: free space of the filesystem hosting ``path`` in GiB
    (delegates to acoustic_mastery; 0.0 on any issue; never raises)."""
    try:
        from acoustic_mastery import disk_free_gib as _core
        return _core(path)
    except Exception:
        return 0.0


def disk_watermark_self_heal(
    stage_name, *, run_mode=None, min_free_gib: float = 6.0
) -> dict:
    """Round-14 disk-watermark guard: when free space under /tmp or the
    work root falls below 6.0 GiB during a full-episode render, purge
    superseded intermediate stage WAV scratch from already-checkpointed
    earlier stages (Stages 1..N-2, never Stage 1 separated stems, never
    JSON checkpoints/diagnostics/voice map/series_vault).  Delegates to
    acoustic_mastery; never raises; returns a status dict."""
    try:
        from acoustic_mastery import disk_watermark_self_heal as _core
        return _core(
            stage_name, run_mode=run_mode, min_free_gib=min_free_gib
        )
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
