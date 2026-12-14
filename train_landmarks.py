"""Train and evaluate a 30-sign temporal CNN on the cached MediaPipe landmarks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "phase2"
SEED = 42


def build_model(shape, num_classes):
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=shape),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.SpatialDropout1D(0.15),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.AveragePooling1D(3),
        layers.Flatten(),
        layers.Dense(96, activation="relu"),
        layers.Dropout(0.35),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def add_hand_motion(features):
    """Add per-step wrist displacement and finger-shape changes, retaining the last three masks."""
    changes = []
    for slot in range(2):
        offset = 14 + 44 * slot
        wrist = features[:, :, offset:offset + 2]
        fingers = features[:, :, offset + 2:offset + 44].reshape(*wrist.shape[:2], 21, 2)
        tips = fingers[:, :, [4, 8, 12, 16, 20]].reshape(*wrist.shape[:2], 10)
        coordinates = np.concatenate([wrist, tips], axis=-1)
        present = features[:, :, -2 + slot].astype(bool)
        valid_pair = present[:, 1:] & present[:, :-1]
        delta = np.zeros_like(coordinates)
        delta[:, 1:] = np.diff(coordinates, axis=1) * valid_pair[:, :, None]
        changes.append(delta)
    return np.concatenate([features[:, :, :-3], *changes, features[:, :, -3:]], axis=-1)


def resample_sequence(sequence, times):
    """Interpolate a cached clip at in-range times, respecting group presence."""
    lo, hi = np.floor(times).astype(int), np.ceil(times).astype(int)
    fraction = (times - lo)[:, None]
    # Use the nearest observation across detection gaps. Never interpolate a hand
    # towards zeros or invent presence when the nearest frame lacks that hand.
    out = sequence[np.rint(times).astype(int)].copy()
    groups = [(0, 14, -3), (14, 58, -2), (58, 102, -1)]
    if sequence.shape[-1] == 147:
        groups.extend([(102, 123, -2), (123, 144, -1)])
    for start, end, mask in groups:
        valid = (sequence[lo, mask] == 1) & (sequence[hi, mask] == 1)
        weight = fraction[valid]
        out[valid, start:end] = ((1 - weight) * sequence[lo[valid], start:end]
                                 + weight * sequence[hi[valid], start:end])
    return out


def augment_sequence(sequence, rng):
    """Vary timing and camera roll, keeping depth invariant under in-plane rotation."""
    t = np.arange(len(sequence))
    center = (len(t) - 1) / 2
    shift = len(t) / 12
    times = np.clip((t - center) * rng.uniform(0.8, 1.2) + center + rng.uniform(-shift, shift),
                    0, len(t) - 1)
    out = resample_sequence(sequence, times)
    angle = np.deg2rad(rng.uniform(-8, 8))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, s], [-s, c]], dtype=out.dtype)
    points = out[:, :102].reshape(len(t), -1, 2)
    out[:, :102] = (points @ rotation).reshape(len(t), -1)
    return out


class AugmentedBatches(tf.keras.utils.PyDataset):
    """Visit each training clip once per epoch, with reproducible per-clip transforms."""

    def __init__(self, raw, labels, batch_size, *, encode=add_hand_motion, seed=SEED,
                 transform_batch=None):
        super().__init__()
        self.raw, self.labels, self.batch_size = raw, labels, batch_size
        self.encode, self.seed = encode, seed
        self.transform_batch = transform_batch
        self.epoch = 0
        self.order = np.random.default_rng(seed).permutation(len(labels))

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, index):
        ids = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        views = [augment_sequence(self.raw[i], rng) if rng.random() < 0.75 else self.raw[i]
                 for i in ids]
        batch = np.stack(views)
        if self.transform_batch is not None:
            self.transform_batch(batch, rng)
        return self.encode(batch), self.labels[ids]

    def on_epoch_end(self):
        self.epoch += 1
        self.order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.labels))


def train(originals=False, motion=False, wrist_retry=False, augment=False):
    if motion and not originals:
        raise ValueError("Use --originals for the 1080p hand-motion experiment")
    if wrist_retry and not (originals and motion):
        raise ValueError("Use --originals and --motion for the wrist-retry experiment")
    if augment and not wrist_retry:
        raise ValueError("Use --wrist-retry for the augmentation comparison")
    output = OUTPUT / "1080p" if originals else OUTPUT
    comparison = output / "motion" if wrist_retry else output
    if wrist_retry:
        output = output / "wrist_retry"
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    with (ROOT / "phase1/manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels = (ROOT / "phase1/labels.txt").read_text(encoding="utf-8").splitlines()
    with np.load(output / "landmarks.npz", allow_pickle=False) as cache:
        if cache["paths"].tolist() != [r["path"] for r in rows]:
            raise ValueError("Regenerate landmarks for the current manifest")
        raw = cache["features"]
    features = raw
    if motion:
        if augment:
            comparison = output / "motion"
        baseline = json.loads((comparison / "metrics.json").read_text(encoding="utf-8"))
        features = add_hand_motion(features)
        output = output / "motion"
        if augment:
            output = output / "augmented"
        output.mkdir(exist_ok=True)
    elif originals:
        baseline = json.loads((OUTPUT / "metrics.json").read_text(encoding="utf-8"))
    compare_detections = originals and (not motion or wrist_retry) and not augment
    if compare_detections:
        baseline_cache = OUTPUT / "1080p" if wrist_retry else OUTPUT
        with np.load(baseline_cache / "landmarks.npz", allow_pickle=False) as cache:
            if cache["paths"].tolist() != [r["path"] for r in rows]:
                raise ValueError("Baseline cache and manifest differ")
            baseline_hands = cache["features"][:, :, -2:].astype(bool)
    targets = np.array([int(r["label_id"]) for r in rows])
    splits = np.array([r["split"] for r in rows])
    training, validation = splits == "train", splits == "val"
    counts = np.bincount(targets[training], minlength=len(labels))
    if np.any(counts == 0):
        raise ValueError("Every sign must have training clips")
    weights = {i: float(training.sum() / (len(labels) * n)) for i, n in enumerate(counts)}
    model = build_model(features.shape[1:], len(labels))
    if augment:
        fit_inputs = dict(x=AugmentedBatches(raw[training], targets[training], 16), shuffle=False)
    else:
        fit_inputs = dict(x=features[training], y=targets[training], batch_size=16)
    history = model.fit(
        **fit_inputs,
        validation_data=(features[validation], targets[validation]),
        epochs=120, class_weight=weights, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=18, restore_best_weights=True)],
    )
    model.save(output / "sign_landmarks.keras")
    saved = tf.keras.models.load_model(output / "sign_landmarks.keras")
    np.testing.assert_allclose(saved(features[training][:1]), model(features[training][:1]))
    results = {
        "seed": SEED, "params": model.count_params(),
        "epochs_run": len(history.history["loss"]),
        "selected_epoch": int(np.argmin(history.history["val_loss"]) + 1),
    }
    if motion:
        results["input_features"] = int(features.shape[-1])
        results["baseline_validation_correct"] = baseline["val"]["correct"]
    if wrist_retry:
        results["baseline_model"] = "1080p motion, full-frame detections"
    if augment:
        results["baseline_model"] = "1080p motion, wrist retry"
        results["training_augmentation"] = "75% chance per clip: speed 0.8–1.2x, shift ±2 samples, roll ±8 degrees"
    for split in ("train", "val", "test"):
        if originals and split == "test" and results["val"]["correct"] <= baseline["val"]["correct"]:
            results["test_skipped"] = "Validation accuracy did not exceed the comparison model"
            break
        x = features[splits == split]
        y = targets[splits == split]
        predicted = saved.predict(x, verbose=0).argmax(axis=1)
        matrix = confusion_matrix(y, predicted, labels=np.arange(len(labels)))
        support = matrix.sum(axis=1)
        covered = support > 0
        results[split] = {
            "clips": len(y), "classes": int(covered.sum()),
            "correct": int(np.trace(matrix)), "accuracy": float(np.mean(predicted == y)),
            "macro_recall_present_classes": float(np.mean(matrix.diagonal()[covered] / support[covered])),
            "pose_frame_coverage": float(x[:, :, -3].mean()),
            "any_hand_frame_coverage": float(x[:, :, -2:].any(axis=2).mean()),
            "clips_without_hands": int((~x[:, :, -2:].any(axis=(1, 2))).sum()),
        }
        if compare_detections and split in {"train", "val"}:
            before_slots = baseline_hands[splits == split]
            after_slots = x[:, :, -2:].astype(bool)
            before = before_slots.any(axis=2)
            after = after_slots.any(axis=2)
            results[split]["paired_hand_detection"] = {
                "sampled_frames": int(after.size),
                "gained": int((after & ~before).sum()),
                "lost": int((before & ~after).sum()),
                "baseline_both_hand_frames": int(before_slots.all(axis=2).sum()),
                ("retry_both_hand_frames" if wrist_retry else "original_both_hand_frames"):
                    int(after_slots.all(axis=2).sum()),
            }
            if wrist_retry:
                results[split]["paired_hand_detection"]["recovered_hand_slots"] = int(
                    (after_slots & ~before_slots).sum())
        if split == "test" or (originals and split == "val"):
            with (output / f"{split}_confusion.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["actual / predicted", *labels])
                writer.writerows([label, *row] for label, row in zip(labels, matrix))
    report = json.dumps(results, indent=2)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", action="store_true",
                        help="Compare the 1080p run with the 320×180 baseline on validation")
    parser.add_argument("--motion", action="store_true", help="Add wrist and fingertip motion channels")
    parser.add_argument("--wrist-retry", action="store_true", help="Use the wrist-retry landmark cache")
    parser.add_argument("--augment", action="store_true", help="Augment training landmark timing and orientation")
    args = parser.parse_args()
    train(args.originals, args.motion, args.wrist_retry, args.augment)
