"""Render the 16 validation clips from the four classes predicted as Morning in this audit."""

import csv
import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from clip_loader import FRAME_COUNT, ROOT, SAMPLE_INTERVAL_S
from extract_landmarks import create_detectors, detect_points, encode_points, original_frames, recover_wrist


SIGNS = ("Morning", "Friday", "Yesterday", "Evening")
HAND_EDGES = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
HAND_EDGES += [(i, i + 1) for start in (1, 5, 9, 13, 17) for i in range(start, start + 3)]


def draw_edges(frame, points, edges, color):
    xy = np.rint(points).astype(int)
    for a, b in edges:
        cv2.line(frame, xy[a], xy[b], color, 3, cv2.LINE_AA)
    for point in xy:
        cv2.circle(frame, point, 4, color, -1, cv2.LINE_AA)


def crop_finds_raised_hand(rgb, body, hands):
    return recover_wrist(rgb, body, 1, hands) is not None


def render_take(row, cached, hands, pose, counts):
    panels = []
    first_center = None
    for i, rgb in enumerate(original_frames(row)):
        body, slots = detect_points(rgb, hands, pose)
        encoded = encode_points(body, slots)
        np.testing.assert_allclose(encoded, cached[i], rtol=1e-4, atol=1e-4)
        # Feature 13 is the right wrist height, measured downward from shoulder center.
        if body is not None and encoded[13] < 0.5:
            counts["raised_frames"] += 1
            if slots[1] is None:
                counts["missing_right_hand"] += 1
                counts["resting_side_detected"] += int(slots[0] is not None)
                counts["crop_wrist_matches"] += int(crop_finds_raised_hand(rgb, body, hands))
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if body is not None:
            if first_center is None:
                first_center = (body[1] + body[2]) / 2
            draw_edges(frame, body, [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)], (80, 210, 120))
        for hand, color in zip(slots, [(255, 210, 0), (40, 120, 255)]):
            if hand is not None:
                draw_edges(frame, hand, HAND_EDGES, color)
        h, w = frame.shape[:2]
        cx, cy = first_center if first_center is not None else (w / 2, h / 2)
        side = min(w, h)
        left = int(np.clip(cx - side / 2, 0, w - side))
        top = int(np.clip(cy - side / 2, 0, h - side))
        panel = cv2.resize(frame[top:top + side, left:left + side], (400, 400))
        caption = f"{row['label']}   {Path(row['path']).stem}"
        cv2.rectangle(panel, (0, 0), (400, 30), (30, 30, 30), -1)
        cv2.putText(panel, caption, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    return panels


if __name__ == "__main__":
    with (ROOT / "phase1/manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    output = ROOT / "phase2/1080p"
    selected = [[r for r in rows if r["label"] == sign and r["split"] == "val"] for sign in SIGNS]
    if any(len(group) != 4 for group in selected):
        raise ValueError("Expected four validation clips per audited sign")
    raw = {(p.parent.name, p.stem): p for p in ROOT.glob("*of*/*/*/*")
           if p.suffix.lower() in {".mov", ".mp4"}}
    with np.load(output / "landmarks.npz") as cache:
        features = dict(zip(cache["paths"].tolist(), cache["features"]))
    hands, pose = create_detectors()
    target = output / "morning_overlays.mp4"
    audit = {sign: dict(raised_frames=0, missing_right_hand=0, resting_side_detected=0,
                        crop_wrist_matches=0) for sign in SIGNS}
    temporary = target.with_suffix(".tmp.mp4")
    with hands, pose, av.open(str(temporary), "w") as video:
        stream = video.add_stream("libx264", rate=1 / Fraction(str(SAMPLE_INTERVAL_S)))
        stream.width = stream.height = 800
        stream.pix_fmt = "yuv420p"
        for takes in zip(*selected):
            panels = []
            for row in takes:
                path = Path(row["path"])
                row["original"] = raw[path.parent.name, path.stem]
                panels.append(render_take(row, features[row["path"]], hands, pose, audit[row["label"]]))
            for i in range(FRAME_COUNT):
                grid = np.vstack([np.hstack([panels[0][i], panels[1][i]]),
                                  np.hstack([panels[2][i], panels[3][i]])])
                video.mux(stream.encode(av.VideoFrame.from_ndarray(grid, format="bgr24")))
        video.mux(stream.encode())
    temporary.replace(target)
    (output / "morning_wrist_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote and verified overlays for 16 clips: {target}")
