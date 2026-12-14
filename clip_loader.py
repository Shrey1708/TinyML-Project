"""Load a Phase 1 manifest row as a fixed-time sequence in camera orientation."""

from pathlib import Path

import av
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
FRAME_COUNT = 24
SAMPLE_INTERVAL_S = 0.12


def sample_indices(times, frame_count=FRAME_COUNT, *, end_time=None):
    """Choose nearest frames on the centered training grid or a trailing live window."""
    times = np.asarray(times, dtype=np.float64)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected nonempty, strictly increasing frame timestamps")
    span = SAMPLE_INTERVAL_S * (FRAME_COUNT - 1)
    center = (times[0] + times[-1]) / 2 if end_time is None else end_time - span / 2
    if frame_count < 2:
        raise ValueError("Expected at least two samples")
    interval = span / (frame_count - 1)
    targets = center + (np.arange(frame_count) - (frame_count - 1) / 2) * interval
    return np.searchsorted((times[:-1] + times[1:]) / 2, targets)


def load_clip(row, *, grayscale=False, normalize=False, rng=None):
    """Return [time, height, width, channels]. Pass a seeded NumPy RNG for training augmentation."""
    if rng is not None and row["split"] != "train":
        raise ValueError("Augmentation is available only for training rows")

    frames = []
    times = []
    with av.open(str(ROOT / row["path"])) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            times.append(frame.time)
    if not frames:
        raise ValueError(f"Empty clip: {row['path']}")
    indices = sample_indices(times)
    clip = np.stack([frames[i] for i in indices])

    if rng is not None:
        # Share the transform across frames so augmentation preserves hand motion.
        height, width = clip.shape[1:3]
        dx, dy = rng.uniform(-0.025, 0.025, size=2) * [width, height]
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        clip = np.stack([cv2.warpAffine(f, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
                         for f in clip])
        contrast = rng.uniform(0.9, 1.1)
        brightness = rng.uniform(-10, 10)
        clip = np.clip(clip.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    if grayscale:
        clip = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in clip])[..., None]
    if normalize:
        return clip.astype(np.float32) / 255
    return clip
