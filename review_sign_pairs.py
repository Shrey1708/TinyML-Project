"""Compare two recurring errors, with a frozen classifier and a hand-detection probe."""

import csv
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
import tensorflow as tf

from clip_loader import FRAME_COUNT, ROOT, SAMPLE_INTERVAL_S
from extract_landmarks import create_detectors, encode_points, frame_points, original_frames, recover_wrist
from review_morning import HAND_EDGES, draw_edges
from train_aligned_baseline import OUTPUT, classifier_inputs, load_dataset


PAIRS = (("Tomorrow", "Today"), ("Week", "Monday"))
AUDIT = OUTPUT / "pair_review"
SIDE = 448
WHITE = (246, 246, 246)
GREEN = (100, 240, 90)
RED = (65, 75, 255)
GOLD = (35, 205, 255)


def raised_wrists(features):
    # Use the same descriptive threshold as the initial error review.
    return (features[..., 11:14:2] < 0.6) & (features[..., -3:-2] == 1)


def coverage(features):
    raised = raised_wrists(features)
    found = features[..., -2:].astype(bool)
    return {
        "raised": int(raised.sum()), "detected": int((raised & found).sum()),
        "both_raised": int(raised.all(axis=-1).sum()),
        "both_detected_while_raised": int((raised & found).all(axis=-1).sum()),
    }


def wrist_measurements(clip):
    """Measure motion in shoulder widths directly from pose, even during hand gaps."""
    raised = raised_wrists(clip)
    both = clip[raised.all(axis=1)]
    right = clip[raised[:, 1], 12]
    return {
        "median_vertical_gap_both_raised": (
            float(np.median(np.abs(both[:, 11] - both[:, 13]))) if len(both) else None
        ),
        "raised_right_x_range": float(np.ptp(right)) if len(right) else None,
    }


def rotated_retry(rgb, body, slot, hands, other):
    """Try quarter turns with the original crop size and wrist distance checks."""
    h, w = rgb.shape[:2]
    for turn in (1, -1):
        def rotate(points):
            x, y = points.T
            if turn == 1:
                return np.column_stack((y, w - 1 - x))
            return np.column_stack((h - 1 - y, x))

        candidate = recover_wrist(np.rot90(rgb, turn), rotate(body), slot, hands,
                                  rotate(other) if other is not None else None)
        if candidate is not None:
            x, y = candidate.T
            if turn == 1:
                return np.column_stack((w - 1 - y, x))
            return np.column_stack((y, h - 1 - x))
    return None


def caption(image, label, x, y, color=WHITE, size=0.58):
    cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def render_take(row, cached, prediction, hands, pose):
    panels = []
    probe = cached.copy()
    raised = raised_wrists(cached)
    left = None
    for i, rgb in enumerate(original_frames(row)):
        body, slots = frame_points(rgb, hands, pose, wrist_retry=True)
        np.testing.assert_allclose(encode_points(body, slots), cached[i], rtol=1e-4, atol=1e-4)
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = frame.shape[:2]
        if body is not None:
            if left is None:
                left = int(np.clip((body[1, 0] + body[2, 0] - h) / 2, 0, w - h))
            for slot, hand in enumerate(slots):
                if not raised[i, slot]:
                    continue
                if hand is not None:
                    draw_edges(frame, hand, HAND_EDGES, GREEN)
                    continue
                center = tuple(np.rint(body[5 + slot]).astype(int))
                cv2.circle(frame, center, 34, RED, 5, cv2.LINE_AA)
                candidate = rotated_retry(rgb, body, slot, hands, slots[1 - slot])
                if candidate is not None:
                    slots[slot] = candidate
                    draw_edges(frame, candidate, HAND_EDGES, GOLD)
            probe[i] = encode_points(body, slots)
        start = left if left is not None else (w - h) // 2
        panel = np.full((SIDE + 78, SIDE, 3), (34, 28, 24), np.uint8)
        panel[68:68 + SIDE] = cv2.resize(frame[:, start:start + h], (SIDE, SIDE),
                                          interpolation=cv2.INTER_AREA)
        caption(panel, f"{row['label']}   /   {row['split']}   /   {Path(row['path']).stem}", 14, 24)
        color = GREEN if prediction == row["label"] else RED
        caption(panel, f"Model picked {prediction}", 14, 52, color, 0.64)
        panels.append(panel)
    if len(panels) != FRAME_COUNT:
        raise ValueError(f"Incomplete clip: {row['path']}")
    return panels, probe


def write_comparison(path, takes):
    # Half speed, using the raw shared sample grid before per-clip time alignment.
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=1 / (2 * Fraction(str(SAMPLE_INTERVAL_S))))
        stream.width, stream.height = 3 * SIDE, SIDE + 176
        stream.pix_fmt = "yuv420p"
        for take, columns in enumerate(takes, start=1):
            for i in range(FRAME_COUNT):
                grid = np.full((stream.height, stream.width, 3), (34, 28, 24), np.uint8)
                grid[44:-54] = np.hstack([column[i] for column in columns])
                titles = ("Correct validation reference", "Test error", "Same-session comparison")
                for index, title in enumerate(titles):
                    caption(grid, title, index * SIDE + 14, 29, WHITE, 0.65)
                y = stream.height - 20
                caption(grid, "Raised hand detected", 14, y, GREEN)
                caption(grid, "Ring = missing hand", 280, y, RED)
                caption(grid, "Extra retry only", 550, y, GOLD)
                caption(grid, f"Half speed      Take {take}/3      Sample {i+1:02d}/24", 880, y)
                video.mux(stream.encode(av.VideoFrame.from_ndarray(grid, format="bgr24")))
        video.mux(stream.encode())


def main():
    raw, targets, splits, labels, _ = load_dataset()
    with (ROOT / "phase1/manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    originals = {(p.parent.name, p.stem): p for p in ROOT.glob("*of*/*/*/*")
                 if p.suffix.lower() in {".mov", ".mp4"}}
    metadata = json.loads((OUTPUT / "metrics.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(OUTPUT / "sign_landmarks.keras", compile=False)

    def predict(batch):
        return model(classifier_inputs(batch, metadata["encoder"]), training=False).numpy()

    scores = predict(raw)
    predicted = scores.argmax(axis=1)
    for split in ("val", "test"):
        keep = splits == split
        if (predicted[keep] == targets[keep]).sum() != metadata[split]["correct"]:
            raise ValueError(f"Model predictions differ from the recorded {split} score")
    report = {"coverage": {}, "wrist_motion_in_shoulder_widths": {}, "test_clips": []}
    hands, pose = create_detectors()
    AUDIT.mkdir(exist_ok=True)
    with hands, pose, TemporaryDirectory(dir=AUDIT) as temp:
        stage = Path(temp)
        for sign, comparison in PAIRS:
            for name in (sign, comparison):
                report["coverage"][name] = {}
                report["wrist_motion_in_shoulder_widths"][name] = {}
                for split in ("train", "val", "test"):
                    indices = np.flatnonzero((targets == labels.index(name)) & (splits == split))
                    report["coverage"][name][split] = coverage(raw[indices])
                    report["wrist_motion_in_shoulder_widths"][name][split] = {
                        Path(rows[i]["path"]).stem: wrist_measurements(raw[i]) for i in indices
                    }
            actual, other = labels.index(sign), labels.index(comparison)
            refs = np.flatnonzero((splits == "val") & (targets == actual) & (predicted == actual))
            errors = np.flatnonzero((splits == "test") & (targets == actual) & (predicted == other))
            controls = np.flatnonzero((splits == "test") & (targets == other) & (predicted == other))
            if len(refs) < 3 or len(errors) != 3 or len(controls) != 3:
                raise ValueError("Expected the original three errors and three controls for each pair")
            takes = []
            for ref, error, control in zip(refs, errors, controls):
                if rows[error]["capture_group"] != rows[control]["capture_group"]:
                    raise ValueError("The test clips must be from the same session")
                columns = []
                for index in (ref, error, control):
                    row = rows[index]
                    path = Path(row["path"])
                    row["original"] = originals[path.parent.name, path.stem]
                    panels, probe = render_take(row, raw[index], labels[predicted[index]], hands, pose)
                    columns.append(panels)
                    if index == ref:
                        continue
                    after = predict(probe[None])[0]
                    missed = raised_wrists(raw[index]) & (raw[index, :, -2:] == 0)
                    report["test_clips"].append({
                        "clip": row["path"], "actual": row["label"], "baseline": labels[predicted[index]],
                        "baseline_score": float(scores[index].max()), "before": coverage(raw[index]),
                        "missing_samples_1_based": {
                            side: (np.flatnonzero(missed[:, slot]) + 1).tolist()
                            for slot, side in enumerate(("left", "right"))
                        },
                        "retry": labels[after.argmax()], "after": coverage(probe),
                        "true_score_before": float(scores[index, targets[index]]),
                        "true_score_after": float(after[targets[index]]),
                    })
                takes.append(columns)
            write_comparison(stage / f"{sign.lower()}_{comparison.lower()}.mp4", takes)
            print(f"Verified {sign} and {comparison}", flush=True)
        (stage / "findings.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for file in stage.iterdir():
            file.replace(AUDIT / file.name)


if __name__ == "__main__":
    main()
