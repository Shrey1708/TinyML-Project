"""Extract shoulder-relative upper-body and hand features for every manifest row."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import av
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from clip_loader import FRAME_COUNT, ROOT, load_clip, sample_indices


PHASE2 = ROOT / "phase2"
MODELS = PHASE2 / "models"
POSE_INDICES = [0, 11, 12, 13, 14, 15, 16]  # Nose, shoulders, elbows, wrists.
FEATURE_COUNT = 14 + 2 * 44 + 3
DEPTH_FEATURE_COUNT = FEATURE_COUNT + 2 * 21


def create_detectors(models=MODELS):
    def base(name):
        return python.BaseOptions(model_asset_path=str(models / name))

    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base("hand_landmarker.task"), num_hands=2))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base("pose_landmarker_lite.task")))
    return hands, pose


def hand_points(result, index, xy, depth):
    """Keep image coordinates for matching and add palm-scaled world depth on request."""
    if not depth:
        return xy
    world = np.float32([(p.x, p.y, p.z) for p in result.hand_world_landmarks[index]])
    world -= world[0].copy()
    palm = max(np.linalg.norm(world[9]), 1e-6)
    return np.column_stack((xy, world[:, 2] / palm))


def detect_points(frame, hands, pose, depth=False):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    hand_slots = [None, None]
    result = pose.detect(image)
    if not result.pose_landmarks:
        return None, hand_slots

    height, width = frame.shape[:2]
    def xy(points):
        return np.array([(p.x * width, p.y * height) for p in points], dtype=np.float32)

    body = xy(result.pose_landmarks[0])[POSE_INDICES]
    result = hands.detect(image)
    detected = [xy(hand) for hand in result.hand_landmarks]
    if not detected:
        return body, hand_slots

    # Assign detections to anatomical slots by minimum distance to the pose wrists.
    distances = np.linalg.norm(np.stack([h[0] for h in detected])[:, None] - body[5:7], axis=2)
    if len(detected) == 1:
        slots = [int(distances[0].argmin())]
    elif distances[0, 0] + distances[1, 1] <= distances[0, 1] + distances[1, 0]:
        slots = [0, 1]
    else:
        slots = [1, 0]
    for index, slot in enumerate(slots):
        hand_slots[slot] = hand_points(result, index, detected[index], depth)
    return body, hand_slots


def encode_points(body, hand_slots, depth=False):
    features = np.zeros(DEPTH_FEATURE_COUNT if depth else FEATURE_COUNT, dtype=np.float32)
    if body is None:
        return features
    center = (body[1] + body[2]) / 2
    scale = max(np.linalg.norm(body[1] - body[2]), 1)
    features[:14] = ((body - center) / scale).ravel()
    features[-3] = 1
    for slot, hand in enumerate(hand_slots):
        if hand is None:
            continue
        if depth:
            start = 102 + slot * 21
            features[start:start + 21] = hand[:, 2]
            hand = hand[:, :2]
        offset = 14 + 44 * slot
        features[offset:offset + 2] = (hand[0] - center) / scale
        palm = max(np.linalg.norm(hand[9] - hand[0]), 1)
        features[offset + 2:offset + 44] = ((hand - hand[0]) / palm).ravel()
        features[-2 + slot] = 1
    return features


def recover_wrist(frame, body, slot, hands, other_hand=None, depth=False):
    """Return the nearest plausible crop detection in full-frame pixel coordinates."""
    scale = np.linalg.norm(body[1] - body[2])
    wrist = body[5 + slot]
    h, w = frame.shape[:2]
    side = int(np.clip(round(1.6 * scale), 1, min(h, w)))
    origin = np.clip(np.rint(wrist - side / 2).astype(int), (0, 0), (w - side, h - side))
    left, top = origin
    crop = np.ascontiguousarray(frame[top:top + side, left:left + side])
    result = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    best = None
    best_distance = float("inf")
    for index, points in enumerate(result.hand_landmarks):
        xy = np.float32([(p.x * side + left, p.y * side + top) for p in points])
        distance = np.linalg.norm(xy[0] - wrist)
        if distance > 0.45 * scale or distance >= np.linalg.norm(xy[0] - body[6 - slot]):
            continue
        if other_hand is not None and np.linalg.norm(xy[0] - other_hand[0, :2]) < 0.1 * scale:
            continue
        if distance < best_distance:
            best, best_distance = hand_points(result, index, xy, depth), distance
    return best


def frame_points(frame, hands, pose, wrist_retry=False, depth=False):
    body, slots = detect_points(frame, hands, pose, depth)
    if wrist_retry and body is not None:
        for slot in (0, 1):
            if slots[slot] is None:
                slots[slot] = recover_wrist(frame, body, slot, hands, slots[1 - slot], depth)
    return body, slots


def frame_features(frame, hands, pose, wrist_retry=False, depth=False):
    return encode_points(*frame_points(frame, hands, pose, wrist_retry, depth), depth=depth)


def original_frames(row, frame_count=FRAME_COUNT):
    # Use the converted timestamps to match the baseline even at midpoint ties.
    with av.open(str(ROOT / row["path"])) as video:
        indices = sample_indices([frame.time for frame in video.decode(video=0)], frame_count)
    with av.open(str(row["original"])) as video:
        pos = 0
        for i, frame in enumerate(video.decode(video=0)):
            if i != indices[pos]:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            while pos < len(indices) and indices[pos] == i:
                yield rgb
                pos += 1
            if pos == len(indices):
                return
    raise ValueError(f"Original ended before all samples were decoded: {row['original']}")


def extract_batch(rows, wrist_retry=False, dense_depth=False):
    count = 48 if dense_depth else FRAME_COUNT
    channels = DEPTH_FEATURE_COUNT if dense_depth else FEATURE_COUNT
    hands, pose = create_detectors()
    sequences = []
    with hands, pose:
        for row in rows:
            frames = original_frames(row, count) if "original" in row else load_clip(row)
            sequence = np.zeros((count, channels), dtype=np.float32)
            previous = None
            for i, frame in enumerate(frames):
                if frame is previous or (i and np.array_equal(frame, previous)):
                    sequence[i] = sequence[i - 1]
                else:
                    sequence[i] = frame_features(frame, hands, pose, wrist_retry, dense_depth)
                previous = frame
            sequences.append(sequence)
    return np.stack(sequences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--originals", action="store_true", help="Extract from paired 1080p originals")
    parser.add_argument("--wrist-retry", action="store_true", help="Retry missing hands on wrist-centered crops")
    parser.add_argument("--dense-depth", action="store_true", help="Sample 48 frames with hand depth")
    args = parser.parse_args()
    if args.wrist_retry and not args.originals:
        parser.error("--wrist-retry requires --originals")
    if args.dense_depth and not args.wrist_retry:
        parser.error("--dense-depth requires --originals --wrist-retry")
    with (ROOT / "phase1/manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = PHASE2
    if args.originals:
        sources = {}
        for path in ROOT.glob("*of*/*/*/*"):
            if path.suffix.lower() in {".mov", ".mp4"}:
                key = (path.parent.name, path.stem)
                if key in sources:
                    raise ValueError(f"Ambiguous original clip for {key}")
                sources[key] = path
        for row in rows:
            clip = Path(row["path"])
            row["original"] = sources[clip.parent.name, clip.stem]
        output = PHASE2 / "1080p"
        output.mkdir(exist_ok=True)
    if args.wrist_retry:
        output = output / "wrist_retry"
        output.mkdir(exist_ok=True)
    if args.dense_depth:
        output = output / "dense_depth"
        output.mkdir(exist_ok=True)
    batches = [rows[i:i + 12] for i in range(0, len(rows), 12)]
    features = []
    extract = partial(extract_batch, wrist_retry=args.wrist_retry, dense_depth=args.dense_depth)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(extract, batches):
            features.append(batch)
            print(f"Extracted {sum(len(b) for b in features)}/{len(rows)} clips", flush=True)
    data = np.concatenate(features)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite landmark features")
    temp = output / "landmarks.tmp.npz"
    np.savez_compressed(temp, features=data, paths=[row["path"] for row in rows])
    temp.replace(output / "landmarks.npz")
