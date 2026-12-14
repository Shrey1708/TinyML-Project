"""Build the 30-class Phase 1 split from the original clips' UTC capture times."""

import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import av


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset_320x180"
OUTPUT = ROOT / "phase1"
CLASS_IDS = (*range(48, 57), *range(66, 87))

# Audited recording blocks. Adjacent or overlapping takes stay in one split.
# Bounds use the date and UTC minute from the original camera metadata, inclusive.
BLOCKS = (
    ("2019-02-28", "15:57", "16:09", "train"),
    ("2019-02-28", "16:26", "16:35", "val"),
    ("2019-03-01", "11:49", "12:04", "train"),
    ("2019-03-01", "16:57", "17:12", "test"),
    ("2019-03-11", "16:26", "16:32", "val"),
    ("2019-03-11", "16:43", "16:59", "train"),
    ("2019-03-11", "17:02", "17:05", "train"),
    ("2019-03-11", "17:08", "17:13", "train"),
    ("2019-03-11", "17:17", "17:21", "test"),
)


def recording_block(timestamp):
    utc = timestamp.astimezone(timezone.utc)
    for day, start, end, split in BLOCKS:
        if utc.date().isoformat() == day and start <= utc.strftime("%H:%M") <= end:
            return f"{day}T{start}Z", split
    raise ValueError(f"Review the split assignment for the new capture time {timestamp}")


def build_manifest():
    folders = [*ROOT.glob("Greetings_*of*/*/*"), *ROOT.glob("Days_and_Time_*of*/*/*")]
    folders = sorted((p for p in folders if p.is_dir()), key=lambda p: int(p.name.split(".")[0]))
    if tuple(int(p.name.split(".")[0]) for p in folders) != CLASS_IDS:
        raise ValueError("Expected Greetings 48–56 and Days & Time 66–86")

    rows = []
    labels = []
    seen = set()
    for label_id, folder in enumerate(folders):
        label = folder.name.split(". ", 1)[1]
        labels.append(label)
        for raw in sorted(folder.iterdir()):
            if raw.suffix.lower() not in {".mov", ".mp4"}:
                continue
            with av.open(str(raw)) as container:
                timestamp = datetime.fromisoformat(container.metadata["creation_time"])
            group, split = recording_block(timestamp)
            clip = DATASET / folder.name / (raw.stem + ".mp4")
            if clip in seen:
                raise ValueError(f"Ambiguous converted clip: {clip}")
            seen.add(clip)
            rows.append({
                "path": clip.relative_to(ROOT).as_posix(),
                "label_id": label_id,
                "label": label,
                "captured_at": timestamp.isoformat(),
                "capture_group": group,
                "split": split,
            })
    differences = seen.symmetric_difference(DATASET.rglob("*.mp4"))
    if differences:
        raise ValueError(f"Source and converted clips disagree: {sorted(differences)}")
    for split in ("train", "test"):
        found = {row["label"] for row in rows if row["split"] == split}
        if found != set(labels):
            raise ValueError(f"Missing {split} labels: {sorted(set(labels) - found)}")
    return labels, rows


if __name__ == "__main__":
    labels, rows = build_manifest()
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    with (OUTPUT / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "val", "test"):
        counts = Counter(row["label"] for row in rows if row["split"] == split)
        print(f"{split}: {counts.total()} clips, {len(counts)} classes")
        if missing := sorted(set(labels) - counts.keys()):
            print(f"  Classes without clips in this split: {', '.join(missing)}")
