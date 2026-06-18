"""
speaker_tracker.py
------------------
Active-speaker detection using MediaPipe FaceLandmarker (Tasks API, v0.10+).

Detects up to 2 faces per frame, measures lip aperture (how open the mouth is)
per face, and tracks which face is actively speaking using a sliding window.

Compatible with mediapipe >= 0.10.14 (new Tasks API).
The model file is expected at: models/face_landmarker.task
"""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Path to the FaceLandmarker model bundle
_MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"

# Landmark indices for lip aperture measurement (MediaPipe 478-point model)
# Upper inner lip  → index 13
# Lower inner lip  → index 14
# Left mouth corner → index 61
# Right mouth corner → index 291
_UPPER_LIP = 13
_LOWER_LIP = 14
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291


class SpeakerTracker:
    """
    Tracks the active speaker in a video using facial landmark lip aperture.

    Usage:
        tracker = SpeakerTracker(sample_fps=5.0)
        detections = tracker.process_video(video_path)
        # detections[frame_idx] = (active_speaker_idx, face_x_coordinate)
        # active_speaker_idx: 0=left, 1=right, -1=none
    """

    def __init__(self, sample_fps: float = 5.0, window_seconds: float = 1.0) -> None:
        self._sample_fps = sample_fps
        self._window_size = max(1, int(sample_fps * window_seconds))

        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {_MODEL_PATH}.\n"
                f"Run: curl -sL https://storage.googleapis.com/mediapipe-models/"
                f"face_landmarker/face_landmarker/float16/latest/face_landmarker.task "
                f"-o {_MODEL_PATH}"
            )

        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base_opts = mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH))
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
                min_tracking_confidence=0.4,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            import mediapipe as _mp
            self._mp_image_cls = _mp.Image
            self._mp_format = _mp.ImageFormat.SRGB
            logger.info("[SpeakerTracker] FaceLandmarker ready (Tasks API v0.10+).")

        except Exception as e:
            raise RuntimeError(f"[SpeakerTracker] Failed to init FaceLandmarker: {e}") from e

    def _lip_aperture(self, landmarks, img_h: int, img_w: int) -> Tuple[float, float]:
        """
        Compute normalized lip aperture (how open the mouth is) and x-center.
        Returns (aperture_ratio, face_x_center_normalized).
        """
        def lm(idx):
            p = landmarks[idx]
            return np.array([p.x * img_w, p.y * img_h])

        upper = lm(_UPPER_LIP)
        lower = lm(_LOWER_LIP)
        left  = lm(_MOUTH_LEFT)
        right = lm(_MOUTH_RIGHT)

        mouth_height = np.linalg.norm(upper - lower)
        mouth_width  = np.linalg.norm(left - right) + 1e-6

        aperture = mouth_height / mouth_width
        x_center = (left[0] + right[0]) / 2 / img_w
        return aperture, x_center

    def process_video(self, video_path: Path) -> List[int]:
        """
        Analyse a video and return a list of active speaker indices per ORIGINAL frame.
        Returns: list[int] where value is 0 (left face), 1 (right face), or -1 (no detection).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps        = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_every = max(1, int(fps / self._sample_fps))

        logger.info(
            "[SpeakerTracker] Analysing %d frames @ %.1f fps (sample every %d).",
            total_frames, fps, sample_every,
        )

        # Rolling aperture windows per face slot (0=left, 1=right)
        aperture_windows: List[deque] = [
            deque(maxlen=self._window_size),
            deque(maxlen=self._window_size),
        ]

        # We store one decision per sampled frame, then expand to all frames
        sampled_decisions: List[int] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                try:
                    mp_img = self._mp_image_cls(
                        image_format=self._mp_format,
                        data=rgb,
                    )
                    result = self._landmarker.detect(mp_img)
                    faces = result.face_landmarks  # list of landmark lists
                except Exception:
                    faces = []

                if not faces:
                    aperture_windows[0].append(0.0)
                    aperture_windows[1].append(0.0)
                    sampled_decisions.append((-1, 0.5))
                else:
                    # Sort faces by x-position: face[0]=leftmost, face[1]=rightmost
                    face_data = []
                    for lm_list in faces[:2]:
                        ap, xc = self._lip_aperture(lm_list, h, w)
                        face_data.append((xc, ap))
                    face_data.sort(key=lambda x: x[0])  # sort by x-center

                    # Pad to 2 slots
                    while len(face_data) < 2:
                        face_data.append((1.0, 0.0))

                    aperture_windows[0].append(face_data[0][1])
                    aperture_windows[1].append(face_data[1][1])

                    avg0 = sum(aperture_windows[0]) / len(aperture_windows[0])
                    avg1 = sum(aperture_windows[1]) / len(aperture_windows[1])

                    if avg0 < 0.01 and avg1 < 0.01:
                        sampled_decisions.append((-1, 0.5))
                    elif avg0 >= avg1:
                        sampled_decisions.append((0, face_data[0][0]))
                    else:
                        sampled_decisions.append((1, face_data[1][0]))

            frame_idx += 1

        cap.release()

        # Expand sampled decisions back to every original frame
        all_decisions: List[int] = []
        for i, decision in enumerate(sampled_decisions):
            start = i * sample_every
            end   = min(total_frames, start + sample_every)
            all_decisions.extend([decision] * (end - start))

        # Pad/trim to exact frame count
        while len(all_decisions) < total_frames:
            all_decisions.append(-1)

        logger.info(
            "[SpeakerTracker] Done. Face 0 active: %d frames, Face 1: %d frames, None: %d frames.",
            all_decisions.count(0),
            all_decisions.count(1),
            all_decisions.count(-1),
        )
        return all_decisions

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
