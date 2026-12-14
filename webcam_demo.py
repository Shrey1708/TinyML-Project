"""Recognize isolated signs with the Phase 3 package and Windows offline speech."""

import argparse
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import subprocess
from time import monotonic, sleep

import av
import cv2
import numpy as np
import tensorflow as tf

from clip_loader import FRAME_COUNT, ROOT, SAMPLE_INTERVAL_S, sample_indices
from extract_landmarks import create_detectors, frame_features
from train_hand_gaps import classifier_inputs
from yesterday_verifier import YesterdayVerifier


PACKAGE = ROOT / "phase3/package"
SPAN = SAMPLE_INTERVAL_S * (FRAME_COUNT - 1)
SAMPLES = 48
STEP = SPAN / (SAMPLES - 1)
CONFIDENCE = 0.70
STABLE = 2
RELEASE = 0.15
HOLD_SECONDS = 1.35
LOG = logging.getLogger("webcam_demo")
LOG_PATH = ROOT / "phase4/webcam.log"


def normalize_handedness(window):
    """Match left-only gestures to the right-only examples used in training."""
    raised = (window[:, [11, 13]] < 0.85) & (window[:, -3:-2] > 0)
    left, right = raised.sum(axis=0)
    if left < 4 or right >= 4:
        return window
    mirrored = window.copy()
    mirrored[:, :14] = window[:, [0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11]]
    mirrored[:, 14:58] = window[:, 58:102]
    mirrored[:, 58:102] = window[:, 14:58]
    mirrored[:, :102:2] *= -1
    mirrored[:, 102:123] = window[:, 123:144]
    mirrored[:, 123:144] = window[:, 102:123]
    mirrored[:, -2:] = window[:, [-1, -2]]
    return mirrored


def gesture_clock(times, features):
    """Limit stationary pauses without speeding up finger motion or transitions."""
    steps = np.diff(times)
    raised = (features[:, [11, 13]] < 0.85) & (features[:, -2:] > 0)
    still = raised.any(axis=1)[1:] & (raised[:-1] == raised[1:]).all(axis=1)
    for slot in (0, 1):
        start = 14 + 44 * slot
        wrist = features[:, start:start + 2]
        fingers = features[:, start + 2:start + 44].reshape(len(features), 21, 2)
        tips = fingers[:, [4, 8, 12, 16, 20]]
        wrist_speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1) / steps
        tip_speed = np.linalg.norm(np.diff(tips, axis=0), axis=2).max(axis=1) / steps
        still &= ~raised[1:, slot] | ((wrist_speed < 0.40) & (tip_speed < 1.8))
    edges = np.flatnonzero(np.diff(np.r_[False, still, False]))
    for start, end in edges.reshape(-1, 2):
        duration = steps[start:end].sum()
        if duration >= 0.55:
            steps[start:end] *= 0.12 / duration
    return times[0] + np.r_[0.0, np.cumsum(steps)]


def normalize_rest(window):
    """Map a high resting wrist toward the standing baseline used for alignment."""
    for slot in (0, 1):
        height = window[:, 11 + 2 * slot]
        rest = np.percentile(height, 90)
        if 0.65 < rest < 1.25:
            # Only adjust the return to rest. Keep the raised portion intact.
            offset = (1.6 - rest) * np.clip((height - (rest - 0.3)) / 0.3, 0, 1)
            height += offset
            window[:, 15 + 44 * slot] += offset * window[:, -2 + slot]


def time_of_day_motion(observations):
    """Check a completed one-hand stroke independently of the model's label."""
    active = observations[(observations[:, -3] > 0) & (observations[:, 13] < 0.85)]
    if len(active) < 6 or (active[:, 11] < 0.85).sum() >= 4 or active[:, -1].sum() < 2:
        return None
    # Ignore repeated samples at low capture rates or during a stationary hold.
    wrist = active[:, 12:14]
    wrist = wrist[np.r_[True, np.linalg.norm(np.diff(wrist, axis=0), axis=1) > 0.01]]
    if len(wrist) < 6:
        return None
    x, y = wrist.T
    # A sideways sweep away from the nose distinguishes Evening in training.
    relative_x = active[:, 12] - active[:, 0]
    sweep = np.max(np.maximum.accumulate(relative_x) - relative_x)
    if sweep >= 0.35 and y.min() > -0.30:
        return "Evening"
    if len(wrist) < 9 or np.ptp(x) > 0.35 or np.ptp(y) < 0.45:
        return None
    # Image y decreases upward. Night peaks early and descends, while Morning
    # rises later. Leave symmetric or incomplete strokes to the neural model.
    peak = np.linspace(0, 1, len(y))[y <= y.min() + 0.15].mean()
    third = len(y) // 3
    change = y[-third:].mean() - y[:third].mean()
    if peak <= 0.43 and change > 0.20:
        return "Night"
    if peak >= 0.53 and change < -0.10:
        return "Morning"
    return None


class Classifier:
    def __init__(self):
        config = json.loads((PACKAGE / "preprocessing.json").read_text(encoding="utf-8"))
        for name, digest in config["sha256"].items():
            if hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Package checksum failed for {name}")
        self.labels = (PACKAGE / config["labels"]).read_text(encoding="utf-8").splitlines()
        self.yesterday = self.labels.index("Yesterday")
        self.verifier = YesterdayVerifier()
        self.engine = tf.lite.Interpreter(model_path=str(PACKAGE / config["model"]), num_threads=1)
        self.engine.allocate_tensors()
        self.source, = self.engine.get_input_details()
        self.target, = self.engine.get_output_details()
        if (tuple(self.source["shape"]) != (1, SAMPLES, 172)
                or tuple(self.target["shape"]) != (1, len(self.labels))
                or config["sampling"]["span_seconds"] != SPAN):
            raise ValueError("Expected the Phase 3 depth classifier and its ordered labels")

    def predict(self, window, observations=None):
        window = normalize_handedness(window)
        inputs = classifier_inputs(window[None])
        if self.source["dtype"] == np.int8:
            scale, zero = self.source["quantization"]
            inputs = np.clip(np.rint(inputs / scale) + zero, -128, 127).astype(np.int8)
        self.engine.set_tensor(self.source["index"], inputs)
        self.engine.invoke()
        scores = self.engine.get_tensor(self.target["index"])[0]
        if scores.dtype == np.int8:
            scale, zero = self.target["quantization"]
            scores = (scores.astype(np.float32) - zero) * scale
        best = int(scores.argmax())
        # Use real observations from this gesture for the second check. The
        # model's fixed window can include padding or the previous gesture.
        current = normalize_handedness(observations) if observations is not None else window
        label = self.labels[best]
        score = float(scores[best])
        if label in ("Morning", "Night") and current[-1, 13] >= 0.85:
            motion = time_of_day_motion(current)
            if motion in ("Morning", "Night") and label != motion:
                alternative = float(scores[self.labels.index(motion)])
                if alternative >= 0.10:
                    return motion, min(1.0, score + alternative) * 0.9
                return label, 0.0
        return self.verifier.check(current, label, score, float(scores[self.yesterday]))


class SignStream:
    """Speak once after release or a steady hold, then wait for a return to rest."""

    def __init__(self, classifier, threshold=CONFIDENCE, stable=STABLE, release=RELEASE):
        self.classifier = classifier
        self.threshold = threshold
        self.stable = stable
        self.release = release
        self.frames = deque()
        self.reset()

    def reset(self):
        self.frames.clear()
        self.start = None
        self.rest = None
        self.ready = False
        self.rest_height = None
        self.stable_since = None
        self.evening = None
        self.tracked = 0
        self.spoken = False
        self.candidate = ""
        self.score = 0.0
        self.streak = 0
        self.status = "Lower both hands to begin"

    def window(self):
        times, features = zip(*self.frames)
        samples = np.stack(features)
        clock = gesture_clock(times, samples)
        indices = sample_indices(clock, SAMPLES, end_time=clock[-1])
        window = samples[indices]
        if self.rest_height is not None and self.rest_height < 1.25:
            normalize_rest(window)
        return window

    def finish(self, accepted):
        event = (self.candidate, self.score) if accepted else None
        # Keep only the resting tail for the next gesture.
        while self.frames and self.frames[0][0] < self.rest:
            self.frames.popleft()
        self.start = None
        self.ready = True
        self.rest_height = max(min(f[11], f[13]) for _, f in self.frames)
        self.candidate = ""
        self.streak = 0
        self.stable_since = None
        self.evening = None
        self.tracked = 0
        self.status = "Ready to sign" if (accepted or self.spoken) else "Unclear - try again"
        self.spoken = False
        return event

    def steady_hold(self, timestamp):
        if self.stable_since is None or timestamp - self.stable_since < HOLD_SECONDS:
            return False
        recent = np.stack([f for t, f in self.frames if timestamp - t <= HOLD_SECONDS])
        if len(recent) < 4:
            return False
        # Wrist travel is measured in shoulder widths. Ignore the resting arm.
        slot = int(np.argmin(recent[:, [11, 13]].mean(axis=0)))
        wrist = recent[:, 10 + 2 * slot:12 + 2 * slot]
        return (np.ptp(wrist, axis=0).max() < 0.12
                and recent[:, -2 + slot].mean() >= 0.6)

    def update(self, timestamp, features):
        if self.frames and not 0 < timestamp - self.frames[-1][0] < 0.45:
            self.reset()
        self.frames.append((timestamp, features))
        cutoff = timestamp - SPAN
        if self.start is not None and not self.spoken:
            cutoff = min(cutoff, self.start - 0.35)
        while len(self.frames) > 1 and self.frames[1][0] <= cutoff:
            self.frames.popleft()
        if not features[-3]:
            self.reset()
            self.status = "Move into view"
            return None

        height = float(min(features[11], features[13]))
        if self.start is None and height > 0.65:
            # Re-estimate when the user changes posture between signs.
            recent = [min(f[11], f[13]) for t, f in self.frames if timestamp - t <= 0.6]
            self.rest_height = max(recent)
        # A seated person may never reach the standing training posture.
        baseline = self.rest_height if self.rest_height is not None else 1.6
        lowered = height > min(1.20, baseline - 0.14)
        if not lowered:
            self.rest = None
        elif self.rest is None:
            self.rest = timestamp

        if self.start is None:
            if lowered and timestamp - self.rest >= self.release:
                self.ready = True
                self.status = "Ready to sign"
            if not self.ready or height >= min(0.85, baseline - 0.28):
                return None
            self.start = timestamp
            self.status = "Signing"
            self.ready = False

        released = lowered and timestamp - self.rest >= self.release
        if self.spoken:
            if released:
                self.finish(False)
            return None
        duration = timestamp - self.start
        if duration > SPAN + HOLD_SECONDS + self.release:
            self.reset()
            self.status = "Sign again after lowering hands"
            return None
        if np.any((features[[11, 13]] < 0.85) & (features[-2:] > 0)):
            self.tracked += 1
        if duration >= 0.30 and self.tracked >= 2:
            observations = np.stack([f for t, f in self.frames if t >= self.start])
            label, self.score = self.classifier.predict(self.window(), observations)
            if self.score < self.threshold:
                self.streak = 0
            elif label == self.candidate:
                self.streak += 1
            else:
                self.streak = 1
            if label != self.candidate or self.score < max(self.threshold, 0.90):
                self.stable_since = None
            if self.score >= max(self.threshold, 0.90) and self.stable_since is None:
                self.stable_since = timestamp
            self.candidate = label
        stable = self.streak >= self.stable
        if self.candidate == "Evening" and stable:
            # Confidence can fall during release as the hand leaves the frame.
            if time_of_day_motion(normalize_handedness(observations)) == "Evening":
                self.evening = timestamp, self.score
        elif self.candidate != "Evening" and self.score >= self.threshold:
            self.evening = None
        if released:
            if not stable and self.evening and timestamp - self.evening[0] <= 0.35:
                self.candidate, self.score = "Evening", self.evening[1]
                stable = True
            return self.finish(stable and self.rest - self.start >= 0.30)
        if self.tracked < 2:
            self.status = "Keep the signing hand in view"
        else:
            self.status = "Signing - lower hands to finish"
        # Wait for the return stroke before choosing between Morning and Night.
        if (not lowered and stable and self.candidate not in ("Morning", "Night")
                and self.steady_hold(timestamp)):
            self.spoken = True
            self.status = "Lower hands for next sign"
            return self.candidate, self.score
        return None


VOICE_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SetOutputToDefaultAudioDevice()
try {
    while ($null -ne ($text = [Console]::ReadLine())) {
        $voice.Speak($text)
    }
} finally {
    $voice.Dispose()
}
"""


@contextmanager
def offline_voice(mute):
    """Keep speech off the camera loop. Only label text travels over stdin."""
    if mute:
        yield None
        return
    try:
        process = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", VOICE_SCRIPT],
            stdin=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except OSError:
        LOG.exception("Voice startup failed. Continuing with captions.")
        yield None
        return
    try:
        yield process
    finally:
        try:
            process.stdin.close()
        except OSError:
            LOG.warning("Speech process closed its input early.")
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.returncode:
            print("Offline speech failed. Check the Windows voice and audio output.", flush=True)


def video_frames(path):
    """Replay a recording on its own video clock, independent of processing speed."""
    with av.open(str(path)) as source:
        for frame in source.decode(video=0):
            yield frame.time, frame.to_ndarray(format="bgr24")


def camera_frames(index, width):
    """Retry brief stalls, then reopen the camera with a bounded retry count."""
    attempts = 0
    while attempts < 3:
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(index)
        try:
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, round(width * 9 / 16))
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                camera.set(cv2.CAP_PROP_FPS, 30)
                misses = 0
                while misses < 5:
                    try:
                        ok, frame = camera.read()
                    except cv2.error:
                        LOG.exception("Camera read error")
                        ok, frame = False, None
                    if not ok or frame is None or not frame.size:
                        misses += 1
                        if misses == 1:
                            LOG.warning("No camera frame. Retrying.")
                        sleep(0.1)
                        continue
                    if misses or attempts:
                        LOG.info("Camera recovered")
                    misses = attempts = 0
                    yield monotonic(), frame
        finally:
            camera.release()
        attempts += 1
        if attempts < 3:
            LOG.warning("Reopening camera %d", index)
            sleep(0.5)
    raise RuntimeError(f"Camera {index} unavailable after retries. Check camera access or use --camera.")


def preview(frame, stream, last, fps, muted):
    height, width = frame.shape[:2]
    scale = min(1000 / width, 720 / height)
    view = cv2.resize(frame, (round(width * scale), round(height * scale)))
    view = cv2.copyMakeBorder(view, 72, 42, 0, 0, cv2.BORDER_CONSTANT, value=(32, 26, 20))
    status = stream.status
    for text, y, size, color in (
        (status, 27, 0.68, (155, 242, 150)),
        (f"Last accepted   {last}", 56, 0.56, (245, 245, 245)),
        (f"{fps:.1f} fps   {'Muted' if muted else 'T test voice'}   Q quit", len(view) - 15,
         0.54, (240, 240, 240)),
    ):
        cv2.putText(view, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    title = "Sign to speech"
    cv2.imshow(title, view)
    key = cv2.waitKeyEx(1)
    if key in (27, ord("q"), ord("Q")):
        LOG.info("Quit key pressed")
        return "quit"
    # A hidden window can still exist. Only stop when the window is gone.
    try:
        closed = cv2.getWindowProperty(title, cv2.WND_PROP_AUTOSIZE) < 0
    except cv2.error as error:
        # OpenCV's Win32 backend raises StsNullPtr after the close button.
        if error.code != cv2.Error.StsNullPtr:
            raise
        closed = True
    if closed:
        LOG.info("Preview window closed")
        return "quit"
    if key in (ord("t"), ord("T")):
        return "test"
    return None


def run(args):
    stream = SignStream(Classifier(), args.confidence, args.stable, args.release)
    hands, pose = create_detectors(PACKAGE)
    frames = video_frames(args.video) if args.video else camera_frames(args.camera, args.width)
    started = None
    next_sample = 0.0
    last = "-"
    count = 0
    events = 0
    try:
        with hands, pose, offline_voice(args.mute) as voice:
            for timestamp, frame in frames:
                if started is None:
                    started = timestamp
                    wall_start = monotonic()
                elapsed = timestamp - started
                if args.seconds and elapsed >= args.seconds:
                    LOG.info("Reached --seconds limit of %s", args.seconds)
                    break
                if elapsed < next_sample:
                    continue
                next_sample = max(next_sample + STEP, elapsed + 0.001)
                if args.video and args.width < frame.shape[1]:
                    height = round(frame.shape[0] * args.width / frame.shape[1])
                    frame = cv2.resize(frame, (args.width, height), interpolation=cv2.INTER_AREA)
                if args.portrait:
                    side = min(frame.shape[1], round(frame.shape[0] * 9 / 16))
                    left = (frame.shape[1] - side) // 2
                    frame = frame[:, left:left + side]
                if count == 0:
                    print(f"Processing {frame.shape[1]} x {frame.shape[0]}", flush=True)
                features = frame_features(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), hands, pose,
                                          wrist_retry=True, depth=True)
                # Short recordings can start just before a wrist rises. Extend the
                # first observation as in training, while requiring real rest live.
                if args.video and count == 0:
                    for i in range(int(np.ceil(args.release / STEP)), 0, -1):
                        stream.update(-i * STEP, features)
                event = stream.update(elapsed, features)
                count += 1
                say = None
                if event:
                    last, score = event
                    events += 1
                    print(f"{elapsed:.2f}s  {last}  {score:.1%}", flush=True)
                    say = last
                if voice is not None and voice.poll() is not None:
                    print("Voice unavailable. Check Windows audio output.", flush=True)
                    voice = None
                fps = count / max(monotonic() - wall_start, 0.001)
                if not args.headless:
                    view = frame if args.video else cv2.flip(frame, 1)
                    action = preview(view, stream, last, fps, voice is None)
                    if action == "quit":
                        break
                    if action == "test" and not say:
                        say = "Voice test. Hello."
                if say and voice is not None:
                    try:
                        print(say, file=voice.stdin, flush=True)
                    except OSError:
                        print("Voice unavailable. Continuing with captions.", flush=True)
                        voice = None
            else:
                LOG.info("End of input")
            if not count:
                raise RuntimeError("No frames received")
            print(f"Processed {count} frames at {fps:.1f} fps, accepted {events} signs.", flush=True)
    finally:
        frames.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, help="Replay a recording instead of opening the webcam")
    parser.add_argument("--width", type=int, default=1280, help="Requested landscape width in pixels")
    parser.add_argument("--portrait", action="store_true", help="Center crop to 9:16")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    parser.add_argument("--stable", type=int, default=STABLE, help="Required consecutive predictions")
    parser.add_argument("--release", type=float, default=RELEASE, help="Rest duration in seconds")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--headless", action="store_true", help="Run without the preview window")
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds")
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or args.stable < 1 or not 0 < args.release < SPAN:
        parser.error("Use confidence in (0,1], at least one stable prediction and release in (0,2.76)")
    if args.width < 16 or (args.seconds is not None and args.seconds <= 0):
        parser.error("Use a width of at least 16 and a positive duration")
    if args.headless and not args.video and not args.seconds:
        parser.error("Set --seconds for a headless camera test")
    LOG.setLevel(logging.INFO)
    LOG.addHandler(logging.StreamHandler())
    try:
        LOG_PATH.parent.mkdir(exist_ok=True)
        handler = RotatingFileHandler(LOG_PATH, maxBytes=256000, backupCount=1, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
    except OSError:
        LOG.warning("Could not open the demo log. Using the terminal only.")
    LOG.info("Starting %s, seconds limit %s", "video" if args.video else "camera", args.seconds)
    try:
        run(args)
    except KeyboardInterrupt:
        LOG.info("Interrupted at the terminal")
    except Exception:
        LOG.exception("Demo stopped unexpectedly")
        raise SystemExit(1)
