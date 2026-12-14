"""Batch-downscale sign-language videos to 320x180 color MP4s in a flat class tree."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import os
from pathlib import Path
import sys
import time

import av

VIDEO_EXTS = {".mov", ".mp4"}
DEFAULT_EXCLUDES = {"preview", "dataset_320x180", "__pycache__", ".git", ".venv"}


def discover_videos(root: Path, exclude_dirs: set[str]) -> list[Path]:
    """Return sorted source video paths under root, skipping excluded top-level dirs."""
    videos: list[Path] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name in exclude_dirs:
            continue
        for path in sorted(entry.rglob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                videos.append(path)
    return videos


def count_video_frames(video_path: Path) -> int:
    """Decode and count frames in a video file to verify readability."""
    count = 0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for _ in container.decode(stream):
            count += 1
    return count


def downscale_one(
    src: Path,
    dst: Path,
    width: int,
    height: int,
    crf: str,
    overwrite: bool,
) -> tuple[str, int, int, int]:
    """Downscale one video to H.264 color MP4 without audio and verify frame parity."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        src_frames = count_video_frames(src)
        dst_frames = count_video_frames(dst)
        return (dst.as_posix(), src_frames, dst_frames, dst.stat().st_size)

    tmp_dst = dst.with_suffix(".tmp.mp4")
    src_frames = 0
    with av.open(str(src)) as inp:
        in_stream = inp.streams.video[0]
        rate = in_stream.average_rate or Fraction(25, 1)
        time_base = Fraction(rate.denominator, rate.numerator)

        with av.open(str(tmp_dst), "w") as out:
            out_stream = out.add_stream("libx264", rate=rate)
            out_stream.width = width
            out_stream.height = height
            out_stream.pix_fmt = "yuv420p"
            out_stream.time_base = time_base
            out_stream.options = {
                "crf": crf,
                "preset": "fast",
                "movflags": "+faststart",
            }

            for frame in inp.decode(in_stream):
                resized = frame.reformat(width=width, height=height, format="yuv420p")
                resized.pts = src_frames
                resized.time_base = time_base
                src_frames += 1
                for pkt in out_stream.encode(resized):
                    out.mux(pkt)

            for pkt in out_stream.encode():
                out.mux(pkt)

    tmp_dst.replace(dst)
    dst_frames = count_video_frames(dst)
    return (dst.as_posix(), src_frames, dst_frames, dst.stat().st_size)


def _worker(args: tuple[Path, Path, int, int, str, bool]) -> tuple[str, int, int, int]:
    return downscale_one(*args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("dataset_320x180"))
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--crf", type=str, default="23")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out_dir = (root / args.out_dir).resolve() if not args.out_dir.is_absolute() else args.out_dir.resolve()

    excludes = DEFAULT_EXCLUDES | {out_dir.name}
    sources = discover_videos(root, excludes)
    if not sources:
        print("No source videos found.", file=sys.stderr)
        return 1

    jobs: list[tuple[Path, Path, int, int, str, bool]] = []
    seen_dst: set[Path] = set()
    for src in sources:
        class_name = src.parent.name
        dst = out_dir / class_name / f"{src.stem}.mp4"
        if dst in seen_dst:
            raise ValueError(f"Duplicate destination path detected: {dst}")
        seen_dst.add(dst)
        jobs.append((src, dst, args.width, args.height, args.crf, args.overwrite))

    start = time.perf_counter()
    total_src_bytes = sum(src.stat().st_size for src in sources)
    total_dst_bytes = 0
    mismatches: list[tuple[str, int, int]] = []
    completed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for fut in as_completed(futures):
            rel, src_frames, dst_frames, dst_bytes = fut.result()
            completed += 1
            total_dst_bytes += dst_bytes
            if src_frames == 0 or src_frames != dst_frames:
                mismatches.append((rel, src_frames, dst_frames))
            if completed % 100 == 0 or completed == len(jobs):
                print(f"Processed {completed}/{len(jobs)} videos...")

    elapsed = time.perf_counter() - start
    print(f"Done in {elapsed:.1f}s")
    print(f"Source total: {total_src_bytes / (1024**3):.2f} GiB ({len(sources)} files)")
    print(f"Output total: {total_dst_bytes / (1024**2):.2f} MiB ({len(jobs)} files)")
    print(f"Frame mismatches: {len(mismatches)}")
    if mismatches:
        for item in mismatches[:10]:
            print("  MISMATCH:", item, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
