from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import traceback
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from statistics import pstdev
from tempfile import TemporaryDirectory

from config import (
    ENABLE_VISUAL_LIPSYNC,
    ENABLE_GFPGAN_RESTORATION,
    GPU_EXECUTION_MODE,
    LIPSYNC_ENGINE,
    MUSE_TALK_ACTIVE_SPEAKER_GATING,
    FINAL_AUDIO_BITRATE,
    MUSE_TALK_MODELS_DIR,
    MUSE_TALK_PYTHON,
    MUSE_TALK_REPO,
    OUTPUT_ROOT,
    PREVIEW_10_MIN,
    RANDOM_SMOKE_TEST,
    STAGE_DIRS,
    TARGET_LANGUAGE,
    TARGET_LANGUAGE_NAME,
    ACTIVE_SPEAKER_APERTURE_STD_MIN,
    ACTIVE_SPEAKER_SCORE_MARGIN,
    GFPGAN_MODEL_PATH,
    GFPGAN_RESTORE_WEIGHT,
    MUSE_TALK_FACE_EMA_ALPHA,
    MUSE_TALK_LOWER_FACE_MASK_SIGMA,
    MUSE_TALK_SPEECH_FADE_FRAMES,
    MUSE_TALK_SPEECH_PADDING_FRAMES,
    MUSE_TALK_SPEECH_THRESHOLD_DBFS,
)
from utils_gpu import (
    available_cuda_device_ids,
    configure_t4_inference,
    run_ffmpeg_with_progress,
    run_gpu_workers,
    safe_cuda_cleanup,
    validate_ffmpeg_output,
    write_json,
)


_SUBTITLE_LANGUAGE_CODE = {"ur": "urd", "hi": "hin"}
_FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)
_LOWER_FACE_MASK_POINTS = (
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377,
    400, 378, 379, 365, 397, 288, 361, 323, 454, 327, 2, 97,
)


def _video_info(video_path: Path) -> tuple[float, str, int, int]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate,width,height",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Unable to read video stream details from {video_path}.")
    stream = streams[0]
    rate = None
    fps = 0.0
    for candidate in (stream.get("avg_frame_rate"), stream.get("r_frame_rate")):
        try:
            candidate_fps = float(Fraction(candidate))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if math.isfinite(candidate_fps) and candidate_fps > 0:
            rate, fps = candidate, candidate_fps
            break
    try:
        width, height = int(stream["width"]), int(stream["height"])
    except (TypeError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Invalid frame rate or resolution in {video_path}.") from exc
    if rate is None or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid frame rate or resolution in {video_path}.")
    return fps, rate, width, height


def _detect_faces(face_mesh, frame, cv2, np):
    height, width = frame.shape[:2]
    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    detections = []
    for face in result.multi_face_landmarks or []:
        points = np.asarray(
            [(point.x * width, point.y * height) for point in face.landmark],
            dtype=np.float32,
        )
        head_pose = _estimate_head_pose(face.landmark, width, height, cv2, np)
        oval = points[list(_FACE_OVAL)]
        x1, y1 = np.floor(oval.min(axis=0)).astype(int)
        x2, y2 = np.ceil(oval.max(axis=0)).astype(int)
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        lower_face_points = np.concatenate(
            (points[list(_LOWER_FACE_MASK_POINTS)], points[1:2]),
            axis=0,
        )
        mouth_width = max(
            1.0,
            float(np.linalg.norm(points[61] - points[291])),
        )
        aperture = float(np.linalg.norm(points[13] - points[14]) / mouth_width)
        if x2 <= x1 or y2 <= y1 or not math.isfinite(aperture):
            continue
        mouth_confidence = _mouth_confidence(
            frame,
            face.landmark,
            points,
            np,
        )
        detections.append(
            {
                "bbox": (x1, y1, x2, y2),
                "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                "aperture": aperture,
                "mouth_confidence": mouth_confidence,
                "lower_face_points": lower_face_points,
                **head_pose,
            }
        )
    return detections


def _estimate_head_pose(face_landmarks, width: int, height: int, cv2, np) -> dict:
    landmark_indices = (1, 152, 33, 263, 61, 291)
    image_points = np.asarray(
        [
            (
                float(face_landmarks[index].x) * width,
                float(face_landmarks[index].y) * height,
            )
            for index in landmark_indices
        ],
        dtype=np.float64,
    )
    model_points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ),
        dtype=np.float64,
    )
    confidence_values = []
    for index in landmark_indices:
        point = face_landmarks[index]
        for attribute in ("presence", "visibility"):
            value = getattr(point, attribute, None)
            if value is not None and 0.0 < float(value) <= 1.0:
                confidence_values.append(float(value))
    detection_confidence = (
        float(np.mean(confidence_values)) if confidence_values else 1.0
    )
    camera_matrix = np.asarray(
        (
            (float(width), 0.0, width / 2.0),
            (0.0, float(width), height / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)
    cv_error = getattr(cv2, "error", RuntimeError)
    try:
        success, rotation_vector, _translation = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise RuntimeError("solvePnP did not converge.")
        rotation, _jacobian = cv2.Rodrigues(rotation_vector)
        singular = math.sqrt(
            rotation[0, 0] ** 2 + rotation[1, 0] ** 2
        )
        if singular < 1e-6:
            pitch = math.atan2(-rotation[1, 2], rotation[1, 1])
            yaw = math.atan2(-rotation[2, 0], singular)
            roll = 0.0
        else:
            pitch = math.atan2(rotation[2, 1], rotation[2, 2])
            yaw = math.atan2(-rotation[2, 0], singular)
            roll = math.atan2(rotation[1, 0], rotation[0, 0])
        yaw_degrees, pitch_degrees, roll_degrees = (
            math.degrees(value) for value in (yaw, pitch, roll)
        )
        asymmetry_yaw = _yaw_from_landmark_asymmetry(
            face_landmarks,
            width,
            height,
            np,
        )
        if math.isfinite(asymmetry_yaw):
            yaw_degrees = asymmetry_yaw
    except (AttributeError, cv_error, TypeError, ValueError, RuntimeError):
        return {
            "yaw_degrees": math.inf,
            "pitch_degrees": 0.0,
            "roll_degrees": 0.0,
            "detection_confidence": 0.0,
        }
    return {
        "yaw_degrees": float(yaw_degrees),
        "pitch_degrees": float(pitch_degrees),
        "roll_degrees": float(roll_degrees),
        "detection_confidence": detection_confidence,
    }


def _yaw_from_landmark_asymmetry(face_landmarks, width: int, height: int, np) -> float:
    del width, height
    left_eye = (
        np.asarray((face_landmarks[33].x, face_landmarks[33].y), dtype=np.float64)
        + np.asarray((face_landmarks[133].x, face_landmarks[133].y), dtype=np.float64)
    ) / 2.0
    right_eye = (
        np.asarray((face_landmarks[362].x, face_landmarks[362].y), dtype=np.float64)
        + np.asarray((face_landmarks[263].x, face_landmarks[263].y), dtype=np.float64)
    ) / 2.0
    nose = np.asarray((face_landmarks[1].x, face_landmarks[1].y), dtype=np.float64)
    left_distance = float(np.linalg.norm(nose - left_eye))
    right_distance = float(np.linalg.norm(nose - right_eye))
    total_distance = left_distance + right_distance
    if not math.isfinite(total_distance) or total_distance <= 1e-8:
        return math.inf
    asymmetry = (left_distance - right_distance) / total_distance
    return math.degrees(
        math.asin(float(np.clip(2.0 * asymmetry, -1.0, 1.0)))
    )


def _mouth_confidence(frame, face_landmarks, points, np) -> float:
    confidence_values = []
    for index in (61, 291, 13, 14, 78, 308, 87, 317):
        point = face_landmarks[index]
        for attribute in ("presence", "visibility"):
            value = getattr(point, attribute, None)
            if value is not None and math.isfinite(float(value)):
                confidence_values.append(float(np.clip(value, 0.0, 1.0)))
    landmark_confidence = (
        float(np.mean(confidence_values)) if confidence_values else 1.0
    )
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] < 3 or image.size == 0:
        return 0.0
    height, width = image.shape[:2]
    mouth_width = max(2.0, float(np.linalg.norm(points[61] - points[291])))
    mouth_center = (points[61] + points[291]) / 2.0
    horizontal_radius = max(2, int(round(mouth_width * 0.42)))
    vertical_radius = max(2, int(round(mouth_width * 0.24)))

    def patch(x: float, y: float, radius: int):
        center_x, center_y = int(round(x)), int(round(y))
        return image[
            max(0, center_y - radius) : min(height, center_y + radius + 1),
            max(0, center_x - radius) : min(width, center_x + radius + 1),
            :3,
        ].astype(np.float32)

    cheek_radius = max(2, int(round(mouth_width * 0.10)))
    cheek_samples = [
        patch(points[index][0], points[index][1], cheek_radius)
        for index in (234, 454)
    ]
    cheek_pixels = [
        sample.reshape(-1, 3)
        for sample in cheek_samples
        if sample.size
    ]
    mouth_pixels = patch(
        mouth_center[0],
        mouth_center[1],
        max(horizontal_radius, vertical_radius),
    ).reshape(-1, 3)
    if not cheek_pixels or len(mouth_pixels) < 8:
        return min(landmark_confidence, 0.0)

    cheek = np.concatenate(cheek_pixels, axis=0)
    cheek = cheek[np.mean(cheek, axis=1) >= 30.0]
    visible_mouth = mouth_pixels[np.mean(mouth_pixels, axis=1) >= 30.0]
    if len(cheek) < 4 or len(visible_mouth) < 8:
        return min(landmark_confidence, 0.0)
    cheek_rgb = cheek[:, ::-1]
    mouth_rgb = visible_mouth[:, ::-1]
    cheek_chroma = cheek_rgb / np.maximum(np.sum(cheek_rgb, axis=1, keepdims=True), 1.0)
    mouth_chroma = mouth_rgb / np.maximum(np.sum(mouth_rgb, axis=1, keepdims=True), 1.0)
    chroma_distance = float(
        np.linalg.norm(
            np.median(mouth_chroma, axis=0) - np.median(cheek_chroma, axis=0)
        )
    )
    skin_consistency = float(np.clip(1.0 - chroma_distance / 0.5, 0.0, 1.0))
    return min(landmark_confidence, skin_consistency)


def _bbox_velocity_pixels_per_frame(bounding_boxes) -> np.ndarray:
    import numpy as np

    boxes = list(bounding_boxes or [])
    centers = []
    for box in boxes:
        if box is None:
            centers.append(None)
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in box)
            centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
        except (TypeError, ValueError):
            centers.append(None)
    velocities = np.zeros(len(centers), dtype=np.float32)
    previous = None
    for index, center in enumerate(centers):
        if center is None:
            previous = None
            continue
        if previous is not None:
            velocities[index] = float(np.hypot(
                center[0] - previous[0],
                center[1] - previous[1],
            ))
        previous = center
    return velocities


def _yaw_guard_weights(
    yaw_degrees,
    *,
    detection_confidences=None,
    mouth_confidences=None,
    bounding_boxes=None,
    bboxes=None,
    bbox_velocities=None,
    threshold_degrees: float = 55.0,
    minimum_confidence: float = 0.65,
    full_alpha_degrees: float = 42.0,
    minimum_mouth_confidence: float = 0.5,
    full_mouth_confidence: float = 0.7,
    fade_frames: int = 3,
):
    import numpy as np

    yaws = np.asarray(
        [np.inf if value is None else abs(float(value)) for value in yaw_degrees],
        dtype=np.float32,
    )
    if detection_confidences is None:
        confidence = np.ones(yaws.shape, dtype=np.float32)
    else:
        confidence = np.asarray(
            [
                0.0 if value is None else float(value)
                for value in detection_confidences
            ],
            dtype=np.float32,
        )
        if confidence.shape != yaws.shape:
            raise ValueError("Yaw and face-confidence sequences must have equal lengths.")
    if mouth_confidences is None:
        mouth_confidence = np.ones(yaws.shape, dtype=np.float32)
    else:
        mouth_confidence = np.asarray(
            [
                0.0 if value is None else float(value)
                for value in mouth_confidences
            ],
            dtype=np.float32,
        )
        if mouth_confidence.shape != yaws.shape:
            raise ValueError("Yaw and mouth-confidence sequences must have equal lengths.")
    if (
        not np.isfinite(threshold_degrees)
        or not 0 < full_alpha_degrees < threshold_degrees
        or not 0.0 <= minimum_confidence <= 1.0
        or not 0.0 <= minimum_mouth_confidence < full_mouth_confidence <= 1.0
    ):
        raise ValueError("Pose guard thresholds are invalid.")
    if fade_frames < 0:
        raise ValueError("Yaw guard fade length must not be negative.")
    yaw_alpha = np.clip(
        (threshold_degrees - yaws)
        / (threshold_degrees - full_alpha_degrees),
        0.0,
        1.0,
    )
    mouth_alpha = np.clip(
        (mouth_confidence - minimum_mouth_confidence)
        / (full_mouth_confidence - minimum_mouth_confidence),
        0.0,
        1.0,
    )
    weights = np.minimum(yaw_alpha, mouth_alpha).astype(np.float32)
    weights[confidence < minimum_confidence] = 0.0
    if fade_frames > 1 and len(weights) > 1:
        boxes = bounding_boxes if bounding_boxes is not None else bboxes
        if bbox_velocities is not None:
            try:
                velocities = np.asarray(
                    [0.0 if value is None else float(value) for value in bbox_velocities],
                    dtype=np.float32,
                )
            except (TypeError, ValueError):
                velocities = np.zeros(len(weights), dtype=np.float32)
        elif boxes is not None:
            velocities = _bbox_velocity_pixels_per_frame(boxes)
        else:
            velocities = np.zeros(len(weights), dtype=np.float32)
        if velocities.shape != weights.shape:
            raise ValueError("Yaw and bounding-box velocity sequences must have equal lengths.")
        window_size = 5 if np.max(velocities) > 18.0 else 3
        padding = window_size // 2
        padded = np.pad(weights, (padding, padding), mode="edge")
        weights = np.convolve(
            padded,
            np.full(window_size, 1.0 / window_size, dtype=np.float32),
            mode="valid",
        ).astype(np.float32)
    invalid = (
        (yaws > threshold_degrees)
        | (confidence < minimum_confidence)
        | (mouth_confidence < minimum_mouth_confidence)
    )
    weights[invalid] = 0.0
    return weights


def _assign_face_tracks(detections_by_frame, frame_diagonal: float):
    tracks = {}
    previous = []
    next_track_id = 0
    max_distance = frame_diagonal * 0.06
    for detections in detections_by_frame:
        available = set(range(len(previous)))
        for detection in detections:
            best_index = None
            best_distance = max_distance
            for previous_index in available:
                previous_detection = previous[previous_index]
                distance = math.dist(detection["center"], previous_detection["center"])
                if distance < best_distance:
                    best_index = previous_index
                    best_distance = distance
            if best_index is None:
                track_id = next_track_id
                next_track_id += 1
            else:
                track_id = previous[best_index]["track_id"]
                available.remove(best_index)
            detection["track_id"] = track_id
            tracks.setdefault(track_id, []).append(detection["aperture"])
        previous = [
            {"center": detection["center"], "track_id": detection["track_id"]}
            for detection in detections
        ]
    return tracks


def _active_track(tracks: dict[int, list[float]]) -> tuple[int | None, dict]:
    scores = {
        track_id: pstdev(values)
        for track_id, values in tracks.items()
        if len(values) >= 3
    }
    ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)
    if not ranked:
        return None, {"scores": scores, "confidence": False}
    best_id, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = (
        best_score >= ACTIVE_SPEAKER_APERTURE_STD_MIN
        and best_score >= second_score * ACTIVE_SPEAKER_SCORE_MARGIN
    )
    return (
        best_id if confidence else None,
        {
            "scores": {str(key): round(value, 6) for key, value in scores.items()},
            "best_score": round(best_score, 6),
            "second_score": round(second_score, 6),
            "confidence": confidence,
        },
    )


def _count_yaw_guarded_frames(
    selected_detections,
    speech_weights,
    pose_weights,
) -> int:
    return sum(
        1
        for selected, speech_weight, pose_weight in zip(
            selected_detections,
            speech_weights,
            pose_weights,
        )
        if selected is not None and speech_weight > 0 and pose_weight == 0.0
    )


def _smooth_crop_boxes(boxes, np):
    valid = [index for index, box in enumerate(boxes) if box is not None]
    if not valid:
        return []
    filled = []
    for index, box in enumerate(boxes):
        if box is None:
            nearest = min(valid, key=lambda candidate: abs(candidate - index))
            box = boxes[nearest]
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        size = max(width, height) * 1.8
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2 + height * 0.08
        filled.append([center_x, center_y, size])
    values = np.asarray(filled, dtype=np.float32)
    smoothed = _ema_smooth(values, MUSE_TALK_FACE_EMA_ALPHA)
    result = []
    for center_x, center_y, size in smoothed:
        size = max(2, int(round(size)))
        left = int(round(center_x - size / 2))
        top = int(round(center_y - size / 2))
        result.append((left, top, size))
    return result


def _ema_smooth(values, alpha: float):
    import numpy as np

    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"EMA alpha must be in (0, 1], got {alpha}.")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or len(values) == 0:
        return values.copy()
    result = np.empty_like(values)
    result[0] = values[0]
    for index in range(1, len(values)):
        result[index] = alpha * values[index] + (1.0 - alpha) * result[index - 1]
    return result


def _smooth_landmarks(landmarks, np, alpha: float = MUSE_TALK_FACE_EMA_ALPHA):
    valid = [index for index, points in enumerate(landmarks) if points is not None]
    if not valid:
        return [None] * len(landmarks)
    filled = []
    for index, points in enumerate(landmarks):
        if points is None:
            nearest = min(valid, key=lambda candidate: abs(candidate - index))
            points = landmarks[nearest]
        filled.append(np.asarray(points, dtype=np.float32))
    smoothed = _ema_smooth(np.stack(filled), alpha)
    return [points for points in smoothed]


def _speech_frame_weights(
    audio,
    sample_rate: int,
    fps: float,
    frame_count: int,
    *,
    threshold_dbfs: float = MUSE_TALK_SPEECH_THRESHOLD_DBFS,
    padding_frames: int = MUSE_TALK_SPEECH_PADDING_FRAMES,
    fade_frames: int = MUSE_TALK_SPEECH_FADE_FRAMES,
):
    import numpy as np

    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2:
        samples = np.mean(samples, axis=1)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Speech gating requires finite mono or stereo dialogue audio.")
    if sample_rate <= 0 or fps <= 0 or frame_count < 0:
        raise ValueError("Speech gating requires positive sample rate/FPS and frame count.")
    if padding_frames < 0 or fade_frames < 0:
        raise ValueError("Speech padding and fade lengths must not be negative.")
    weights = np.zeros(frame_count, dtype=np.float32)
    threshold = 10 ** (threshold_dbfs / 20.0)
    active = np.zeros(frame_count, dtype=bool)
    for index in range(frame_count):
        start = min(len(samples), int(round(index * sample_rate / fps)))
        end = min(len(samples), int(round((index + 1) * sample_rate / fps)))
        if end > start:
            rms = float(np.sqrt(np.mean(np.square(samples[start:end], dtype=np.float64))))
            active[index] = rms >= threshold
    transitions = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    for start, end in zip(starts, ends):
        padded_start = max(0, int(start) - padding_frames)
        padded_end = min(frame_count, int(end) + padding_frames)
        run_weights = np.ones(padded_end - padded_start, dtype=np.float32)
        fade_in_end = min(padded_end, padded_start + fade_frames)
        if fade_in_end > padded_start:
            run_weights[: fade_in_end - padded_start] = np.linspace(
                1 / (fade_frames + 1),
                fade_frames / (fade_frames + 1),
                fade_in_end - padded_start,
                dtype=np.float32,
            )
        fade_out_start = max(padded_start, padded_end - fade_frames)
        if padded_end > fade_out_start:
            fade = np.linspace(
                fade_frames / (fade_frames + 1),
                1 / (fade_frames + 1),
                padded_end - fade_out_start,
                dtype=np.float32,
            )
            run_weights[fade_out_start - padded_start :] = np.minimum(
                run_weights[fade_out_start - padded_start :],
                fade,
            )
        weights[padded_start:padded_end] = np.maximum(
            weights[padded_start:padded_end],
            run_weights,
        )
    return weights


def _weighted_frame_runs(weights, start: int = 0):
    import numpy as np

    active = np.asarray(weights) > 0
    transitions = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    return [
        (int(left + start), int(right + start))
        for left, right in zip(
            np.flatnonzero(transitions == 1),
            np.flatnonzero(transitions == -1),
        )
    ]


def _bounded_30_second_frame_runs(
    frame_runs: list[tuple[int, int]],
    fps: float,
) -> list[tuple[int, int]]:
    maximum_frames = max(1, int(round(30.0 * fps)))
    bounded = []
    for start, end in frame_runs:
        cursor = int(start)
        while cursor < int(end):
            bounded_end = min(int(end), cursor + maximum_frames)
            bounded.append((cursor, bounded_end))
            cursor = bounded_end
    return bounded


def _partition_inference_tasks(tasks, worker_count: int):
    if worker_count < 1:
        raise ValueError(f"Worker count must be positive, got {worker_count}.")
    partitions = [[] for _ in range(worker_count)]
    loads = [0 for _ in range(worker_count)]
    weighted_tasks = sorted(
        tasks,
        key=lambda task: int(task["end_frame"]) - int(task["start_frame"]),
        reverse=True,
    )
    for task in weighted_tasks:
        worker_index = min(range(worker_count), key=lambda index: (loads[index], index))
        partitions[worker_index].append(task)
        loads[worker_index] += int(task["end_frame"]) - int(task["start_frame"])
    return partitions


def _square_crop(frame, crop_box, cv2, np):
    left, top, size = crop_box
    height, width = frame.shape[:2]
    output = np.zeros((size, size, 3), dtype=np.uint8)
    source_left, source_top = max(0, left), max(0, top)
    source_right, source_bottom = min(width, left + size), min(height, top + size)
    if source_right <= source_left or source_bottom <= source_top:
        return output
    target_left, target_top = source_left - left, source_top - top
    output[
        target_top : target_top + source_bottom - source_top,
        target_left : target_left + source_right - source_left,
    ] = frame[source_top:source_bottom, source_left:source_right]
    return cv2.resize(output, (256, 256), interpolation=cv2.INTER_LANCZOS4)


def _black_out_other_faces(crop, crop_box, selected_track_id, detections, cv2, np):
    left, top, size = crop_box
    for detection in detections:
        if detection["track_id"] == selected_track_id:
            continue
        x1, y1, x2, y2 = detection["bbox"]
        pad_x, pad_y = int((x2 - x1) * 0.12), int((y2 - y1) * 0.12)
        x1, x2 = max(left, x1 - pad_x), min(left + size, x2 + pad_x)
        y1, y2 = max(top, y1 - pad_y), min(top + size, y2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(
            crop,
            (
                max(0, int((x1 - left) * 256 / size)),
                max(0, int((y1 - top) * 256 / size)),
            ),
            (
                min(255, int((x2 - left) * 256 / size)),
                min(255, int((y2 - top) * 256 / size)),
            ),
            (0, 0, 0),
            thickness=-1,
        )


def _lower_face_mask(
    points,
    crop_box,
    np,
    cv2,
    *,
    sigma: float = MUSE_TALK_LOWER_FACE_MASK_SIGMA,
):
    if sigma <= 0:
        raise ValueError(f"Lower-face mask sigma must be positive, got {sigma}.")
    left, top, size = crop_box
    points = np.asarray(points, dtype=np.float32)
    nose_tip = None
    if len(points) > len(_LOWER_FACE_MASK_POINTS):
        nose_tip = points[-1]
        points = points[: len(_LOWER_FACE_MASK_POINTS)]
    scaled = (points - np.asarray([left, top], dtype=np.float32)) * (256 / size)
    hull = cv2.convexHull(scaled.astype(np.int32))
    mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    mask = mask.astype(np.float32) / 255.0
    if nose_tip is not None:
        nose_tip_y = float((nose_tip[1] - top) * (256 / size))
        y = np.arange(256, dtype=np.float32)
        lower_face_gate = np.clip(
            (y - (nose_tip_y + 4.0)) / max(1.0, sigma),
            0.0,
            1.0,
        )
        mask *= lower_face_gate[:, None]
    return mask[:, :, None]


def _match_lab_skin_tone(generated, original, mask, cv2, np):
    generated_lab = cv2.cvtColor(generated, cv2.COLOR_BGR2LAB).astype(np.float32)
    original_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    alpha = mask[:, :, 0]
    skin_ring = (alpha >= 0.05) & (alpha <= 0.95)
    if np.count_nonzero(skin_ring) < 32:
        skin_ring = alpha >= 0.05
    if np.count_nonzero(skin_ring) < 32:
        raise RuntimeError("The lower-face mask has too few skin-ring pixels to match color.")
    source_values = generated_lab[skin_ring]
    target_values = original_lab[skin_ring]
    source_mean = np.mean(source_values, axis=0)
    target_mean = np.mean(target_values, axis=0)
    source_std = np.std(source_values, axis=0)
    target_std = np.std(target_values, axis=0)
    matched = (
        (generated_lab - source_mean)
        * (target_std / np.maximum(source_std, 1.0))
        + target_mean
    )
    matched_lab = np.clip(matched, 0, 255).astype(np.uint8)
    return cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR)


def _blend_generated_mouth(
    frame,
    generated,
    crop_box,
    face_points,
    cv2,
    np,
    *,
    temporal_weight: float = 1.0,
):
    if not math.isfinite(temporal_weight):
        raise ValueError("Temporal blend weight must be finite.")
    temporal_weight = float(np.clip(temporal_weight, 0.0, 1.0))
    if temporal_weight <= 0:
        return frame
    left, top, size = crop_box
    height, width = frame.shape[:2]
    original_crop = _square_crop(frame, crop_box, cv2, np)
    if generated.shape[:2] != (256, 256):
        generated = cv2.resize(generated, (256, 256), interpolation=cv2.INTER_LANCZOS4)
    mask = _lower_face_mask(face_points, crop_box, np, cv2)
    matched = _match_lab_skin_tone(generated, original_crop, mask, cv2, np)
    mask = mask * temporal_weight
    source_left, source_top = max(0, left), max(0, top)
    source_right, source_bottom = min(width, left + size), min(height, top + size)
    if source_right <= source_left or source_bottom <= source_top:
        return frame
    target_left, target_top = source_left - left, source_top - top
    target_width, target_height = source_right - source_left, source_bottom - source_top
    generated_full = cv2.resize(
        matched,
        (size, size),
        interpolation=cv2.INTER_LANCZOS4,
    )
    alpha_full = cv2.resize(
        mask[:, :, 0],
        (size, size),
        interpolation=cv2.INTER_LINEAR,
    )[:, :, None]
    source_left, source_top = max(0, left), max(0, top)
    original_region = frame[source_top:source_bottom, source_left:source_right]
    generated_region = generated_full[
        target_top : target_top + target_height,
        target_left : target_left + target_width,
    ]
    alpha_region = alpha_full[
        target_top : target_top + target_height,
        target_left : target_left + target_width,
    ]
    result = frame.copy()
    result[source_top:source_bottom, source_left:source_right] = (
        generated_region.astype(np.float32) * alpha_region
        + original_region.astype(np.float32) * (1.0 - alpha_region)
    ).clip(0, 255).astype(np.uint8)
    return result


def _restore_generated_video(video_path: Path, model_path: Path, device: str) -> None:
    import cv2
    import torch
    from gfpgan import GFPGANer

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to read generated face video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Generated face video has invalid metadata: {video_path}")
    temporary_path = video_path.with_name(f"{video_path.stem}.restored{video_path.suffix}")
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to create restored face video: {temporary_path}")
    use_t4_fp16 = configure_t4_inference(torch)
    restorer = None
    try:
        restorer = GFPGANer(
            model_path=str(model_path),
            upscale=1,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
            device=torch.device(device),
        )
        frames_written = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            autocast = (
                torch.autocast("cuda", dtype=torch.float16)
                if use_t4_fp16
                else nullcontext()
            )
            with autocast:
                _cropped_faces, restored_faces, restored = restorer.enhance(
                    frame,
                    has_aligned=False,
                    only_center_face=True,
                    paste_back=True,
                    weight=GFPGAN_RESTORE_WEIGHT,
                )
            if not restored_faces or restored is None:
                raise RuntimeError(
                    f"GFPGAN could not restore the centered face in frame {frames_written} "
                    f"of {video_path}."
                )
            writer.write(restored)
            frames_written += 1
        if frames_written != frame_count:
            raise RuntimeError(
                f"GFPGAN restored {frames_written}/{frame_count} frames from {video_path}."
            )
    finally:
        capture.release()
        writer.release()
        if restorer is not None:
            del restorer
        gc.collect()
        safe_cuda_cleanup(torch, label=" [GFPGAN cleanup]")
    if not temporary_path.is_file() or temporary_path.stat().st_size <= 1024:
        raise RuntimeError(f"GFPGAN did not produce restored frames: {temporary_path}")
    temporary_path.replace(video_path)


def _subprocess_output_excerpt(stdout: str | None, stderr: str | None) -> str:
    diagnostic_markers = (
        "error occurred during processing",
        "traceback",
        "exception",
        "error:",
        "failed",
        "no such file",
        "invalid data",
        "could find no file",
        "error opening input",
        "video generation command:",
        "audio combination command:",
        "results saved to",
    )
    sections = []
    for label, output in (("stdout", stdout), ("stderr", stderr)):
        if not output:
            continue
        lines = output.splitlines()
        matching_lines = [
            index
            for index, line in enumerate(lines)
            if any(marker in line.casefold() for marker in diagnostic_markers)
        ]
        if matching_lines:
            context_lines = set()
            for index in matching_lines[-20:]:
                context_lines.update(
                    range(max(0, index - 1), min(len(lines), index + 2))
                )
            excerpt = "\n".join(lines[index] for index in sorted(context_lines))
        else:
            excerpt = output[-3000:]
        sections.append(f"{label}:\n{excerpt[-6000:]}")
    return "\n\n".join(sections)[:12000] or "(no captured stdout or stderr)"


def _musetalk_gpu_worker(
    gpu_id: str,
    task_config_path: str,
    result_dir: str,
    unet_path: str,
    unet_config: str,
    vae_dir: str,
    whisper_dir: str,
    repo_path: str,
    python_path: str,
    use_gfpgan: bool,
    gfpgan_model_path: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch

    if not _cuda_is_available(torch):
        raise RuntimeError(f"MuseTalk worker cannot access assigned GPU {gpu_id}.")
    torch.cuda.set_device(0)
    configure_t4_inference(torch)
    repo = Path(repo_path)
    worker_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTHONPATH": os.pathsep.join(
            [
                str(Path(result_dir).parent / f"gpu_runtime_{gpu_id}"),
                str(repo / "musetalk" / "utils"),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    }
    runtime_dir = Path(result_dir).parent / f"gpu_runtime_{gpu_id}"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "sitecustomize.py").write_text(
        "import torch\n"
        "if torch.cuda.is_available():\n"
        "    device = torch.cuda.get_device_properties(0)\n"
        "    if (device.major, device.minor) == (7, 5):\n"
        "        torch.cuda.set_per_process_memory_fraction(0.5, device=0)\n",
        encoding="utf-8",
    )
    inference_args = [
            python_path,
            "-m",
            "scripts.inference",
            "--inference_config",
            task_config_path,
            "--result_dir",
            result_dir,
            "--unet_model_path",
            unet_path,
            "--unet_config",
            unet_config,
            "--vae_type",
            vae_dir,
            "--whisper_dir",
            whisper_dir,
            "--version",
            "v15",
            "--gpu_id",
            "0",
            "--batch_size",
            "4",
            "--extra_margin",
            "16",
            "--use_float16",
        ]
    batch_size = 4
    inference_result = None
    while True:
        inference_args[inference_args.index("--batch_size") + 1] = str(batch_size)
        try:
            inference_result = subprocess.run(
                inference_args,
                cwd=str(repo),
                env=worker_env,
                check=True,
                capture_output=True,
                text=True,
            )
            break
        except subprocess.CalledProcessError as exc:
            details = ((exc.stderr or "") + (exc.stdout or "")).casefold()
            if "out of memory" not in details and "cuda oom" not in details:
                raise RuntimeError(
                    f"MuseTalk inference failed on GPU {gpu_id} "
                    f"with exit code {exc.returncode}.\n"
                    f"{_subprocess_output_excerpt(exc.stdout, exc.stderr)}"
                ) from exc
            if batch_size == 1:
                raise RuntimeError(
                    "MuseTalk exhausted CUDA recovery at batch size 1.\n"
                    f"{_subprocess_output_excerpt(exc.stdout, exc.stderr)}"
                ) from exc
            batch_size = max(1, batch_size // 2)
            print(
                f"WARNING: MuseTalk CUDA OOM; clearing cache and retrying batch size {batch_size}.",
                flush=True,
            )
            gc.collect()
            safe_cuda_cleanup(torch, label=" [MuseTalk OOM cleanup]")
    tasks = json.loads(Path(task_config_path).read_text(encoding="utf-8"))
    missing_outputs = []
    for task_id, task in tasks.items():
        generated = Path(task["result_name"])
        if not generated.is_file() or generated.stat().st_size <= 1024:
            missing_outputs.append(
                {
                    "task_id": task_id,
                    "path": str(generated),
                }
            )
            continue
        if use_gfpgan:
            _restore_generated_video(
                generated,
                Path(gfpgan_model_path),
                "cuda:0",
            )
    if missing_outputs:
        diagnostics_path = Path(result_dir) / "worker_diagnostics.json"
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            diagnostics_path,
            {
                "gpu_id": gpu_id,
                "status": "partial",
                "missing_outputs": missing_outputs,
                "inference_output": _subprocess_output_excerpt(
                    inference_result.stdout if inference_result else None,
                    inference_result.stderr if inference_result else None,
                ),
            },
        )
        print(
            f"WARNING: MuseTalk GPU {gpu_id} produced "
            f"{len(missing_outputs)} missing segment(s); those frames will remain "
            "unchanged in the final video.",
            flush=True,
        )
    gc.collect()
    safe_cuda_cleanup(torch, label=" [MuseTalk final cleanup]")


def _cuda_is_available(torch_module: object) -> bool:
    """Return False on any CUDA query failure instead of raising."""
    try:
        return bool(torch_module.cuda.is_available())  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"WARNING: CUDA availability check failed: {type(exc).__name__}: {exc}", flush=True)
        return False


def _worker_main(arguments) -> None:
    import cv2
    import mediapipe as mp
    import numpy as np
    import soundfile as sf

    video_path = Path(arguments.video)
    dialogue_audio = Path(arguments.dialogue_audio)
    segments_path = Path(arguments.segments)
    work_dir = Path(arguments.work_dir)
    silent_video = Path(arguments.silent_video)
    report_path = Path(arguments.report)
    segments = json.loads(segments_path.read_text(encoding="utf-8"))
    fps, fps_text, frame_width, frame_height = _video_info(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source video for lip-sync: {video_path}")
    reported_fps = capture.get(cv2.CAP_PROP_FPS)
    if reported_fps > 0:
        fps = reported_fps
    total_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    dialogue_samples, dialogue_sample_rate = sf.read(
        str(dialogue_audio),
        dtype="float32",
        always_2d=True,
    )
    if dialogue_sample_rate != 16_000 or dialogue_samples.shape[1] not in (1, 2):
        capture.release()
        raise RuntimeError(
            "Stage 10 speech gating requires mono or stereo dialogue audio at 16000 Hz; "
            f"got {dialogue_sample_rate} Hz and {dialogue_samples.shape[1]} channels."
        )
    speech_weights = _speech_frame_weights(
        dialogue_samples,
        dialogue_sample_rate,
        fps,
        total_frame_count,
    )
    del dialogue_samples
    frame_diagonal = math.hypot(frame_width, frame_height)
    work_dir.mkdir(parents=True, exist_ok=True)
    task_rows = []
    report_segments = []
    face_frames = 0
    analyzed_frames = 0
    inference_config = {}

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.45,
    ) as face_mesh:
        for segment in segments:
            segment_index = int(segment["index"])
            start = max(0.0, float(segment["start"]))
            end = float(segment["end"])
            start_frame = max(0, int(round(start * fps)))
            end_frame = min(
                total_frame_count,
                int(round(end * fps)),
            )
            if end <= start or end_frame <= start_frame:
                report_segments.append(
                    {"index": segment_index, "status": "skipped", "reason": "empty_frame_range"}
                )
                continue
            segment_weights = speech_weights[start_frame:end_frame]
            if not np.any(segment_weights > 0):
                report_segments.append(
                    {
                        "index": segment_index,
                        "status": "skipped",
                        "reason": "no_dubbed_speech_activity",
                    }
                )
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            source_frames = []
            detections_by_frame = []
            for _ in range(end_frame - start_frame):
                ok, frame = capture.read()
                if not ok:
                    break
                detections = _detect_faces(face_mesh, frame, cv2, np)
                source_frames.append(frame)
                detections_by_frame.append(detections)
                analyzed_frames += 1
                face_frames += bool(detections)
            if not source_frames:
                report_segments.append(
                    {"index": segment_index, "status": "skipped", "reason": "no_decodable_frames"}
                )
                continue
            segment_weights = segment_weights[: len(source_frames)]
            if not np.any(segment_weights > 0):
                report_segments.append(
                    {
                        "index": segment_index,
                        "status": "skipped",
                        "reason": "no_decodable_speech_frames",
                    }
                )
                continue

            tracks = _assign_face_tracks(detections_by_frame, frame_diagonal)
            track_ids = list(tracks)
            selected_track_id, confidence = _active_track(tracks)
            if not MUSE_TALK_ACTIVE_SPEAKER_GATING and len(track_ids) > 1:
                selected_track_id = max(
                    track_ids,
                    key=lambda track_id: float(
                        np.mean(
                            [
                                (detection["bbox"][2] - detection["bbox"][0])
                                * (detection["bbox"][3] - detection["bbox"][1])
                                for frame_detections in detections_by_frame
                                for detection in frame_detections
                                if detection["track_id"] == track_id
                            ]
                        )
                    ),
                )
                confidence["confidence"] = True
                confidence["selection_mode"] = "largest_face"
            if len(track_ids) == 1:
                selected_track_id = track_ids[0]
                confidence["confidence"] = True
                confidence["selection_mode"] = "single_face"
            elif track_ids:
                confidence["selection_mode"] = (
                    "active_speaker" if selected_track_id is not None else "ambiguous_multi_face"
                )
            has_multi_face_frames = any(
                len(detections) > 1 for detections in detections_by_frame
            )
            if has_multi_face_frames:
                selected_detections = [
                    next(
                        (
                            detection
                            for detection in detections
                            if detection["track_id"] == selected_track_id
                        ),
                        None,
                    )
                    if selected_track_id is not None
                    else None
                    for detections in detections_by_frame
                ]
            else:
                selected_detections = [
                    detections[0] if len(detections) == 1 else None
                    for detections in detections_by_frame
                ]
            if not any(detection is not None for detection in selected_detections):
                report_segments.append(
                    {
                        "index": segment_index,
                        "status": "skipped",
                        "reason": "no_confident_active_face",
                        "face_tracks": len(track_ids),
                        **confidence,
                    }
                )
                continue

            segment_pose_weights = np.ones(
                len(selected_detections),
                dtype=np.float32,
            )
            chunks_for_segment = 0
            weighted_runs = _weighted_frame_runs(
                segment_weights,
                start_frame,
            )
            bounded_runs = _bounded_30_second_frame_runs(weighted_runs, fps)
            for run_start, run_end in bounded_runs:
                local_start = run_start - start_frame
                local_end = run_end - start_frame
                run_frames = source_frames[local_start:local_end]
                run_detections = detections_by_frame[local_start:local_end]
                run_selected = selected_detections[local_start:local_end]
                run_weights = speech_weights[run_start:run_end]
                box_values = [
                    detection["bbox"] if detection is not None else None
                    for detection in run_selected
                ]
                crop_boxes = _smooth_crop_boxes(box_values, np)
                smoothed_landmarks = _smooth_landmarks(
                    [
                        detection["lower_face_points"]
                        if detection is not None
                        else None
                        for detection in run_selected
                    ],
                    np,
                )
                yaw_weights = _yaw_guard_weights(
                    [
                        detection["yaw_degrees"] if detection is not None else None
                        for detection in run_selected
                    ],
                    bounding_boxes=[
                        detection["bbox"] if detection is not None else None
                        for detection in run_selected
                    ],
                    detection_confidences=[
                        detection["detection_confidence"]
                        if detection is not None
                        else None
                        for detection in run_selected
                    ],
                    mouth_confidences=[
                        detection["mouth_confidence"]
                        if detection is not None
                        else None
                        for detection in run_selected
                    ],
                )
                segment_pose_weights[local_start:local_end] = yaw_weights
                chunk_id = len(task_rows)
                video_crop_path = work_dir / f"crop_{segment_index:06d}_{chunk_id:06d}.mp4"
                audio_crop_path = work_dir / f"audio_{segment_index:06d}_{chunk_id:06d}.wav"
                generated_path = work_dir / f"generated_{segment_index:06d}_{chunk_id:06d}.mp4"
                writer = cv2.VideoWriter(
                    str(video_crop_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (256, 256),
                )
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Unable to create MuseTalk input clip: {video_crop_path}"
                    )
                apply_frames = []
                for (
                    frame,
                    detections,
                    selected,
                    crop_box,
                    landmarks,
                    weight,
                    yaw_weight,
                ) in zip(
                    run_frames,
                    run_detections,
                    run_selected,
                    crop_boxes,
                    smoothed_landmarks,
                    run_weights,
                    yaw_weights,
                ):
                    crop = _square_crop(frame, crop_box, cv2, np)
                    selected_id = (
                        selected["track_id"] if selected is not None else None
                    )
                    if selected is not None:
                        _black_out_other_faces(
                            crop,
                            crop_box,
                            selected_id,
                            detections,
                            cv2,
                            np,
                        )
                    writer.write(crop)
                    blend_weight = (
                        float(weight * yaw_weight)
                        if selected is not None
                        else 0.0
                    )
                    apply_frames.append(
                        {
                            "apply": selected is not None and blend_weight > 0,
                            "crop_box": crop_box,
                            "lower_face_points": (
                                landmarks.tolist() if landmarks is not None else None
                            ),
                            "speech_weight": blend_weight,
                            "yaw_degrees": (
                                float(selected["yaw_degrees"])
                                if selected is not None
                                else None
                            ),
                            "pitch_degrees": (
                                float(selected["pitch_degrees"])
                                if selected is not None
                                else None
                            ),
                            "roll_degrees": (
                                float(selected["roll_degrees"])
                                if selected is not None
                                else None
                            ),
                            "detection_confidence": (
                                float(selected["detection_confidence"])
                                if selected is not None
                                else 0.0
                            ),
                            "mouth_confidence": (
                                float(selected["mouth_confidence"])
                                if selected is not None
                                else 0.0
                            ),
                        }
                    )
                writer.release()
                chunk_start_time = run_start / fps
                segment_duration = len(run_frames) / fps
                subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-ss",
                        f"{chunk_start_time:.6f}",
                        "-i",
                        str(dialogue_audio),
                        "-t",
                        f"{segment_duration:.6f}",
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(audio_crop_path),
                    ],
                    check=True,
                )
                validate_ffmpeg_output(audio_crop_path)
                task_id = f"task_{chunk_id:06d}"
                inference_config[task_id] = {
                    "video_path": str(video_crop_path),
                    "audio_path": str(audio_crop_path),
                    "result_name": str(generated_path),
                }
                task_rows.append(
                    {
                        "task_id": task_id,
                        "index": segment_index,
                        "start_frame": run_start,
                        "end_frame": run_start + len(run_frames),
                        "apply_frames": apply_frames,
                        "generated_path": generated_path,
                        "status": "pending",
                    }
                )
                chunks_for_segment += 1
            report_segments.append(
                {
                    "index": segment_index,
                    "status": "prepared",
                    "face_tracks": len(track_ids),
                    "inference_chunks": chunks_for_segment,
                    "target_frames": int(np.count_nonzero(segment_weights > 0)),
                    "yaw_guarded_frames": _count_yaw_guarded_frames(
                        selected_detections,
                        segment_weights,
                        segment_pose_weights,
                    ),
                    **confidence,
                }
            )
            del source_frames, detections_by_frame

    capture.release()
    report = {
        "backend": LIPSYNC_ENGINE,
        "visual_lip_sync": False,
        "model_execution_status": "not_started",
        "active_speaker_aperture_std_min": ACTIVE_SPEAKER_APERTURE_STD_MIN,
        "active_speaker_score_margin": ACTIVE_SPEAKER_SCORE_MARGIN,
        "source_fps": fps_text,
        "source_resolution": [frame_width, frame_height],
        "source_frames_analyzed": analyzed_frames,
        "frames_with_detected_faces": face_frames,
        "face_detection_rate": round(face_frames / analyzed_frames, 6)
        if analyzed_frames
        else 0.0,
        "segments": report_segments,
        "frames_written": 0,
        "frames_modified": 0,
    }
    if not task_rows:
        report["model_execution_status"] = "skipped_no_confident_face"
        write_json(report_path, report)
        return

    unet_path = MUSE_TALK_MODELS_DIR / "musetalkV15" / "unet.pth"
    unet_config = MUSE_TALK_MODELS_DIR / "musetalkV15" / "musetalk.json"
    whisper_dir = MUSE_TALK_MODELS_DIR / "whisper"
    vae_dir = MUSE_TALK_MODELS_DIR / "sd-vae"
    required_weights = (
        unet_path,
        unet_config,
        vae_dir / "config.json",
        vae_dir / "diffusion_pytorch_model.bin",
        whisper_dir / "pytorch_model.bin",
        MUSE_TALK_MODELS_DIR / "dwpose" / "dw-ll_ucoco_384.pth",
        MUSE_TALK_MODELS_DIR / "face-parse-bisent" / "79999_iter.pth",
    )
    if ENABLE_GFPGAN_RESTORATION:
        required_weights += (GFPGAN_MODEL_PATH,)
    missing_weights = [
        str(path)
        for path in required_weights
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_weights:
        raise FileNotFoundError(
            "MuseTalk/GFPGAN requires checkpoints that are missing or empty: "
            + ", ".join(missing_weights)
        )
    gpu_ids = available_cuda_device_ids(maximum=1 if GPU_EXECUTION_MODE == "single" else 2)
    if not gpu_ids:
        raise RuntimeError("Visual lip-sync requires at least one available CUDA GPU.")
    gpu_ids = gpu_ids[: min(len(gpu_ids), len(task_rows))]
    partitions = _partition_inference_tasks(task_rows, len(gpu_ids))
    task_config_dir = work_dir / "gpu_task_configs"
    task_config_dir.mkdir(parents=True, exist_ok=True)
    worker_jobs = []
    for gpu_id, partition in zip(gpu_ids, partitions):
        worker_config_path = task_config_dir / f"gpu_{gpu_id}.json"
        worker_config = {
            task["task_id"]: inference_config[task["task_id"]]
            for task in partition
        }
        write_json(worker_config_path, worker_config)
        worker_jobs.append(
            (
                gpu_id,
                str(worker_config_path),
                str(work_dir / f"results_gpu_{gpu_id}"),
                str(unet_path),
                str(unet_config),
                str(vae_dir),
                str(whisper_dir),
                str(MUSE_TALK_REPO),
                str(MUSE_TALK_PYTHON),
                ENABLE_GFPGAN_RESTORATION,
                str(GFPGAN_MODEL_PATH),
            )
        )
    run_gpu_workers(
        _musetalk_gpu_worker,
        worker_jobs,
        description=(
            "MuseTalk + GFPGAN GPU workers"
            if ENABLE_GFPGAN_RESTORATION
            else "MuseTalk fast GPU workers"
        ),
    )
    report["gpu_devices_used"] = list(gpu_ids)
    worker_diagnostics = []
    for gpu_id in gpu_ids:
        diagnostics_path = (
            work_dir / f"results_gpu_{gpu_id}" / "worker_diagnostics.json"
        )
        if diagnostics_path.is_file():
            worker_diagnostics.append(
                json.loads(diagnostics_path.read_text(encoding="utf-8"))
            )
    if worker_diagnostics:
        report["inference_warnings"] = worker_diagnostics

    generated_count = 0
    for task in task_rows:
        if task["generated_path"].is_file() and task["generated_path"].stat().st_size:
            task["status"] = "generated"
            generated_count += 1
        else:
            task["status"] = "skipped_inference_output_missing"
    for segment_report in report_segments:
        matches = [
            task for task in task_rows
            if task["index"] == segment_report["index"]
        ]
        if matches:
            statuses = {task["status"] for task in matches}
            segment_report["status"] = (
                "generated" if statuses == {"generated"} else "partial_or_failed"
            )

    if not generated_count:
        report["model_execution_status"] = "completed_without_generated_segments"
        report["segments"] = report_segments
        write_json(report_path, report)
        return

    video_capture = cv2.VideoCapture(str(video_path))
    video_writer = cv2.VideoWriter(
        str(silent_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not video_capture.isOpened() or not video_writer.isOpened():
        raise RuntimeError("Unable to open source video or output writer for lip-sync compositing.")
    generated_captures = {}
    for task in task_rows:
        if task["status"] == "generated":
            generated_capture = cv2.VideoCapture(str(task["generated_path"]))
            if generated_capture.isOpened():
                generated_captures[task["task_id"]] = generated_capture
            else:
                task["status"] = "skipped_generated_video_unreadable"
    for segment_report in report_segments:
        matches = [
            task for task in task_rows
            if task["index"] == segment_report["index"]
        ]
        if matches:
            statuses = {task["status"] for task in matches}
            segment_report["status"] = (
                "generated" if statuses == {"generated"} else "partial_or_failed"
            )

    task_rows.sort(key=lambda row: row["start_frame"])
    active_task = None
    task_cursor = 0
    frame_index = 0
    modified_frames = 0
    while True:
        ok, frame = video_capture.read()
        if not ok:
            break
        while (
            task_cursor < len(task_rows)
            and task_rows[task_cursor]["end_frame"] <= frame_index
        ):
            task_cursor += 1
        active_task = (
            task_rows[task_cursor]
            if task_cursor < len(task_rows)
            and task_rows[task_cursor]["start_frame"] <= frame_index
            < task_rows[task_cursor]["end_frame"]
            else None
        )
        if active_task is not None:
            generated_capture = generated_captures.get(active_task["task_id"])
            frame_offset = frame_index - active_task["start_frame"]
            if generated_capture is not None and frame_offset < len(
                active_task["apply_frames"]
            ):
                ok_generated, generated = generated_capture.read()
                frame_metadata = active_task["apply_frames"][frame_offset]
                if ok_generated and frame_metadata["apply"]:
                    lower_face_points = np.asarray(
                        frame_metadata["lower_face_points"], dtype=np.float32
                    )
                    result = _blend_generated_mouth(
                        frame,
                        cv2.resize(generated, (256, 256)),
                        frame_metadata["crop_box"],
                        lower_face_points,
                        cv2,
                        np,
                        temporal_weight=frame_metadata["speech_weight"],
                    )
                    if not np.array_equal(result, frame):
                        frame = result
                        modified_frames += 1
        video_writer.write(frame)
        frame_index += 1
    video_capture.release()
    video_writer.release()
    for generated_capture in generated_captures.values():
        generated_capture.release()
    for task in task_rows:
        for field in ("video_path", "audio_path", "generated_path"):
            chunk_path = Path(task.get(field, "") or "")
            if chunk_path != Path("."):
                chunk_path.unlink(missing_ok=True)
    if frame_index == 0:
        raise RuntimeError("No source frames were written during lip-sync compositing.")
    if frame_index != total_frame_count:
        raise RuntimeError(
            "Lip-sync compositing frame count mismatch: "
            f"wrote {frame_index} frames, expected {total_frame_count}."
        )
    report.update(
        {
            "visual_lip_sync": modified_frames > 0,
            "model_execution_status": (
                "completed" if modified_frames else "completed_no_frames_modified"
            ),
            "frames_written": frame_index,
            "frames_modified": modified_frames,
            "generated_segments": generated_count,
            "segments": report_segments,
        }
    )
    write_json(report_path, report)


def _run_worker(
    video_path: Path,
    dialogue_audio: Path,
    segments: list[dict],
    work_dir: Path,
    silent_video: Path,
    report_path: Path,
) -> None:
    segments_path = work_dir / "segments.json"
    write_json(segments_path, segments)
    worker_env = os.environ.copy()
    worker_env["TORCH_HOME"] = str(MUSE_TALK_MODELS_DIR / "torch_cache")
    worker_env["MPLBACKEND"] = "Agg"
    command = [
        str(MUSE_TALK_PYTHON),
        str(Path(__file__).resolve()),
        "--worker",
        "--video",
        str(video_path),
        "--dialogue-audio",
        str(dialogue_audio),
        "--segments",
        str(segments_path),
        "--work-dir",
        str(work_dir),
        "--silent-video",
        str(silent_video),
        "--report",
        str(report_path),
    ]
    try:
        subprocess.run(command, env=worker_env, check=True)
    except subprocess.CalledProcessError as exc:
        try:
            worker_failure = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            worker_failure = None
        if isinstance(worker_failure, dict) and worker_failure.get("status") == "failed":
            raise RuntimeError(
                f"MuseTalk worker failed ({worker_failure.get('error_type', 'unknown')}): "
                f"{worker_failure.get('message', 'unknown worker error')}\n"
                f"{worker_failure.get('traceback', '')}"
            ) from exc
        raise


def run(
    video_path: Path,
    mixed_audio: Path,
    subtitle_path: Path,
    duration_seconds: float | None = None,
    *,
    dialogue_audio: Path | None = None,
    segments: list[dict] | None = None,
    output_root_override: Path | None = None,
) -> Path:
    output_root = Path(output_root_override) if output_root_override is not None else OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / (
        "smoke_test_1min_dubbed.mp4"
        if RANDOM_SMOKE_TEST
        else "preview_10min_dubbed.mp4"
        if PREVIEW_10_MIN
        else "final_dubbed.mp4"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    STAGE_DIRS["render"].mkdir(parents=True, exist_ok=True)
    subtitle_language = _SUBTITLE_LANGUAGE_CODE.get(TARGET_LANGUAGE)
    if subtitle_language is None:
        raise RuntimeError(f"Unsupported subtitle language: {TARGET_LANGUAGE!r}")

    report_path = output_root / "lipsync_report.json"
    report = {
        "backend": LIPSYNC_ENGINE,
        "enabled": ENABLE_VISUAL_LIPSYNC,
        "visual_lip_sync": False,
        "model_execution_status": "disabled",
        "frames_written": 0,
        "frames_modified": 0,
        "segments": [],
    }
    video_for_mux = video_path
    fps, fps_text, _, _ = _video_info(video_path)
    if ENABLE_VISUAL_LIPSYNC:
        if dialogue_audio is None or not dialogue_audio.is_file():
            raise RuntimeError(
                "Visual lip-sync is enabled but the aligned dialogue-only audio track is missing."
            )
        if not segments:
            raise RuntimeError(
                "Visual lip-sync is enabled but no timestamped speaker segments were provided."
            )
        if not MUSE_TALK_PYTHON.is_file() or not (
            MUSE_TALK_REPO / "scripts" / "inference.py"
        ).is_file():
            raise RuntimeError(
                "MuseTalk is enabled but its Kaggle environment or pinned inference source is missing."
            )
        with TemporaryDirectory(prefix="stage10_musetalk_") as temporary:
            work_dir = Path(temporary)
            dialogue_16k = work_dir / "dialogue_16000_mono.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(dialogue_audio),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(dialogue_16k),
                ],
                check=True,
            )
            silent_video = work_dir / "lipsynced_video_silent.mp4"
            worker_report_path = work_dir / "lipsync_report.json"
            _run_worker(
                video_path,
                dialogue_16k,
                segments,
                work_dir,
                silent_video,
                worker_report_path,
            )
            report = json.loads(worker_report_path.read_text(encoding="utf-8"))
            if report.get("visual_lip_sync"):
                if not silent_video.is_file() or silent_video.stat().st_size <= 1024:
                    raise RuntimeError(
                        "MuseTalk reported modified frames but did not create its composited video."
                    )
                video_for_mux = silent_video
            report.update(
                {
                    "enabled": True,
                    "source_fps": fps_text,
                    "source_resolution": list(_video_info(video_path)[2:]),
                }
            )
            write_json(report_path, report)
            _mux_video(
                video_for_mux,
                mixed_audio,
                subtitle_path,
                output,
                subtitle_language,
                fps_text,
                duration_seconds,
            )
    else:
        report.update({"source_fps": fps_text, "reason": "disabled_by_configuration"})
        write_json(report_path, report)
        _mux_video(
            video_for_mux,
            mixed_audio,
            subtitle_path,
            output,
            subtitle_language,
            fps_text,
            duration_seconds,
        )

    validate_ffmpeg_output(output)
    output_srt = output_root / "translated_dub.srt"
    output_srt.write_bytes(subtitle_path.read_bytes())
    return output


def _mux_video(
    video_path: Path,
    mixed_audio: Path,
    subtitle_path: Path,
    output: Path,
    subtitle_language: str,
    fps: str,
    duration_seconds: float | None,
) -> None:
    mux_args = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(mixed_audio),
        "-i",
        str(subtitle_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-r",
        fps,
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        FINAL_AUDIO_BITRATE,
        "-c:s",
        "mov_text",
        "-metadata:s:s:0",
        f"language={subtitle_language}",
        "-metadata:s:s:0",
        f"title={TARGET_LANGUAGE_NAME}",
        "-disposition:s:0",
        "default",
        "-movflags",
        "+faststart",
    ]
    if duration_seconds is not None:
        mux_args.extend(["-t", f"{duration_seconds:.3f}"])
    mux_args.append(str(output))
    if duration_seconds is None:
        subprocess.run(["ffmpeg", *mux_args], check=True)
    else:
        run_ffmpeg_with_progress(
            mux_args,
            duration_seconds=duration_seconds,
            description="Rendering lip-synced dubbed video",
        )
    validate_ffmpeg_output(output)


def _parse_worker_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--video")
    parser.add_argument("--dialogue-audio")
    parser.add_argument("--segments")
    parser.add_argument("--work-dir")
    parser.add_argument("--silent-video")
    parser.add_argument("--report")
    return parser.parse_args()


if __name__ == "__main__":
    worker_args = _parse_worker_args()
    if not worker_args.worker:
        raise SystemExit("stage10_lipsync.py is an internal pipeline module.")
    try:
        _worker_main(worker_args)
    except Exception as exc:
        failure_report = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        try:
            write_json(Path(worker_args.report), failure_report)
        except OSError as report_error:
            print(
                f"WARNING: Could not write MuseTalk failure report: {report_error}",
                flush=True,
            )
        raise
