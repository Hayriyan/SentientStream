from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import librosa
import numpy as np
import torch


@dataclass(frozen=True)
class AudioPreprocessor:
    sample_rate: int = 16_000
    n_mels: int = 80
    n_fft: int = 1024
    hop_length: int = 256
    clip_seconds: float = 4.0

    def __call__(self, path: str | Path) -> torch.Tensor:
        waveform, _ = librosa.load(path, sr=self.sample_rate, mono=True, duration=self.clip_seconds)
        target_samples = int(self.sample_rate * self.clip_seconds)
        waveform = librosa.util.fix_length(waveform, size=target_samples)
        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=2.0,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        normalized = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)


@dataclass(frozen=True)
class VideoPreprocessor:
    frame_count: int = 16
    image_size: int = 112
    cascade_path: str | None = None

    def __post_init__(self) -> None:
        path = self.cascade_path or str(
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        object.__setattr__(self, "_face_detector", cv2.CascadeClassifier(path))

    def __call__(self, path: str | Path) -> torch.Tensor:
        capture = cv2.VideoCapture(str(path))
        frames: list[np.ndarray] = []
        total_frames = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        sample_indices = set(np.linspace(0, total_frames - 1, self.frame_count).astype(int).tolist())

        index = 0
        while capture.isOpened() and len(frames) < self.frame_count:
            ok, frame = capture.read()
            if not ok:
                break
            if index in sample_indices:
                frames.append(self._crop_normalized_face(frame))
            index += 1
        capture.release()

        if not frames:
            raise ValueError(f"No readable frames found in video: {path}")

        while len(frames) < self.frame_count:
            frames.append(frames[-1].copy())

        array = np.stack(frames[: self.frame_count]).astype(np.float32) / 255.0
        array = (array - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        return torch.tensor(array, dtype=torch.float32).permute(0, 3, 1, 2)

    def _crop_normalized_face(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces):
            x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
            padding = int(max(width, height) * 0.18)
            x0 = max(x - padding, 0)
            y0 = max(y - padding, 0)
            x1 = min(x + width + padding, frame.shape[1])
            y1 = min(y + height + padding, frame.shape[0])
            frame = frame[y0:y1, x0:x1]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
