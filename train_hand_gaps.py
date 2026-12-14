"""Train a two-branch sign classifier and measure sensitivity to missing hands."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

from train_aligned_baseline import (
    OUTPUT as BASELINE, SEED, SEEDS, align_gesture, compare_split, fit_epochs,
    hand_geometry, load_dataset, step_change,
)


OUTPUT = BASELINE.parent / "hand_gaps"
DENSE = BASELINE.parent / "dense_depth"
POSE_CHANNELS = 40


def hide_hand(frames, slot):
    """Clear exactly one hand's detection and coordinates on a training view."""
    start = 14 + 44 * slot
    frames[:, start:start + 44] = 0
    if frames.shape[-1] == 147:
        depth = 102 + 21 * slot
        frames[:, depth:depth + 21] = 0
    frames[:, -2 + slot] = 0


def simulate_gaps(batch, rng):
    """Hide one or both hands for a contiguous interval, retaining all pose points."""
    for clip in batch:
        if rng.random() >= 0.5:
            continue
        length = rng.integers(len(clip) // 6, len(clip) // 2 + 1)
        start = rng.integers(0, len(clip) - length + 1)
        interval = clip[start:start + length]
        slot = rng.integers(2)
        hide_hand(interval, slot)
        if rng.random() < 0.4:
            hide_hand(interval, 1 - slot)


def encode_branches(batch):
    """Place all pose-only features first, followed by the existing hand geometry."""
    geometry = hand_geometry(batch)
    present = batch[:, :, -3:-2]
    wrists = batch[:, :, 10:14]
    gap = wrists[:, :, :2] - wrists[:, :, 2:]
    distance = np.linalg.norm(gap, axis=-1, keepdims=True)
    forearms = wrists - batch[:, :, 6:10]
    # Track movement relative to the clip's mean wrist position. Exclude frames
    # with no pose from the mean and suppress differences across detection gaps.
    count = np.maximum(present.sum(axis=1, keepdims=True), 1)
    centered = (wrists - (wrists * present).sum(axis=1, keepdims=True) / count) * present
    pose = np.concatenate([
        geometry[:, :, :24], present, np.abs(gap), distance, forearms,
        centered, np.abs(step_change(wrists, present)),
    ], axis=-1)
    if pose.shape[-1] != POSE_CHANNELS:
        raise ValueError("Unexpected pose feature layout")
    features = [pose, geometry[:, :, 24:-3]]
    if batch.shape[-1] == 147:
        for slot in (0, 1):
            start = 102 + 21 * slot
            depth = batch[:, :, start:start + 21]
            height = batch[:, :, 11 + 2 * slot]
            gain = np.clip((1.6 - height) / 0.7, 0.15, 1.0)
            features.append(depth * gain[:, :, None])
    return np.concatenate([*features, geometry[:, :, -2:]], axis=-1)


def classifier_inputs(raw):
    """Convert wrist-retry sequences for the 24-frame or 48-frame classifier."""
    return encode_branches(np.stack([align_gesture(clip) for clip in raw]))


def build_two_branch(shape, classes):
    layers = tf.keras.layers
    inputs = layers.Input(shape=shape, name="landmarks")

    def branch(values, filters, name):
        x = layers.Conv1D(filters, 3, padding="same", activation="relu", name=name)(values)
        x = layers.MaxPooling1D(2)(x)
        x = layers.SpatialDropout1D(0.15)(x)
        return layers.Conv1D(filters, 3, padding="same", activation="relu")(x)

    pose = branch(inputs[:, :, :POSE_CHANNELS], 32, "pose")
    hands = branch(inputs[:, :, POSE_CHANNELS:], 48, "hands")
    x = layers.Concatenate()([pose, hands])
    # Preserve four temporal bins and the same dense layer at both sampling rates.
    x = layers.AveragePooling1D(shape[0] // 8)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(96, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def validation_gap(aligned):
    masked = aligned.copy()
    for clip in masked:
        for slot in (0, 1):
            third = len(clip) // 3
            hide_hand(clip[third:2 * third], slot)
    return masked


def masked_control(train_x, train_y, val_x, val_y, masked, labels, weights, seed, expected):
    """Recreate the two baseline seeds for which only clean metrics were saved."""
    if seed == SEED:
        model = tf.keras.models.load_model(BASELINE / "sign_landmarks.keras", compile=False)
    else:
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=18,
                                                restore_best_weights=True)
        model, _ = fit_epochs(train_x, train_y, hand_geometry(val_x), val_y, labels, weights,
                              hand_geometry, seed, 120, [stop])
    predictions = model(hand_geometry(val_x), training=False).numpy().argmax(axis=1)
    if (predictions == val_y).sum() != expected:
        raise ValueError(f"Could not reproduce clean baseline for seed {seed}")
    masked_predictions = model(hand_geometry(masked), training=False).numpy().argmax(axis=1)
    return int((masked_predictions == val_y).sum())


def fit_gap_model(train_x, train_y, val_x, val_y, labels, weights, seed):
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=18,
                                            restore_best_weights=True)
    model, history = fit_epochs(
        train_x, train_y, encode_branches(val_x), val_y, labels, weights,
        encode_branches, seed, 120, [stop], model_builder=build_two_branch,
        transform_batch=simulate_gaps,
    )
    best = int(np.argmin(history["val_loss"]))
    masked = encode_branches(validation_gap(val_x))
    masked_predictions = model(masked, training=False).numpy().argmax(axis=1)
    return model, {
        "seed": seed, "epochs_run": len(history["loss"]), "selected_epoch": best + 1,
        "val_loss": history["val_loss"][best],
        "val_correct": round(history["val_accuracy"][best] * len(val_y)),
        "masked_val_correct": int((masked_predictions == val_y).sum()),
    }


def train():
    tf.config.experimental.enable_op_determinism()
    raw, y, groups, labels, weights = load_dataset()
    train_ids, val_ids = groups == "train", groups == "val"
    train_x = np.stack([align_gesture(clip) for clip in raw[train_ids]])
    val_x = np.stack([align_gesture(clip) for clip in raw[val_ids]])
    masked = validation_gap(val_x)
    val_y = y[val_ids]
    previous = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    controls = {r["seed"]: r["val_correct"] for r in previous["validation_runs"]["geometry"]}
    runs = []
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as folder:
        stage = Path(folder)
        path = stage / "sign_landmarks.keras"
        for seed in SEEDS:
            control = masked_control(train_x, y[train_ids], val_x, val_y, masked, labels,
                                     weights, seed, controls[seed])
            model, run = fit_gap_model(train_x, y[train_ids], val_x, val_y, labels, weights, seed)
            run.update(previous_val_correct=controls[seed], previous_masked_val_correct=control)
            if seed == SEED:
                model.save(path)
            runs.append(run)
            print(run, flush=True)

        saved = tf.keras.models.load_model(path, compile=False)
        reference = tf.keras.models.load_model(BASELINE / "sign_landmarks.keras", compile=False)
        report = {
            "seed": SEED, "params": saved.count_params(), "input_shape": list(saved.input_shape[1:]),
            "validation_runs": runs, "baseline": "aligned_baseline",
            "validation_gap": "Both hands hidden in aligned samples 9 through 16 (1-based)",
        }
        # Evaluate only the predefined seed on test, after all checkpoint choices.
        for split, inputs, truth in (
            ("train", train_x, y[train_ids]), ("val", val_x, val_y), ("masked_val", masked, val_y),
            ("test", np.stack([align_gesture(clip) for clip in raw[groups == "test"]]), y[groups == "test"]),
        ):
            predictions = saved(encode_branches(inputs), training=False).numpy().argmax(axis=1)
            before = reference(hand_geometry(inputs), training=False).numpy().argmax(axis=1)
            stats = compare_split(stage, split, truth, predictions, before, labels)
            if split in previous and stats["previous_correct"] != previous[split]["correct"]:
                raise ValueError(f"Baseline score mismatch on {split}")
            if split in ("val", "masked_val") and stats["correct"] != runs[0][f"{split}_correct"]:
                raise ValueError(f"Saved model score mismatch on {split}")
            report[split] = stats
            print(split, stats, flush=True)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for artifact in stage.iterdir():
            artifact.replace(OUTPUT / artifact.name)


def compare_depth():
    """Separate the effect of temporal sampling from adding hand depth."""
    tf.config.experimental.enable_op_determinism()
    raw, y, groups, labels, weights = load_dataset(DENSE)
    baseline_raw, _, _, _, _ = load_dataset()
    if raw.shape != (len(y), 48, 147) or not np.isfinite(raw).all():
        raise ValueError("Expected 48 samples with 147 finite features for every clip")
    previous = json.loads((OUTPUT / "metrics.json").read_text(encoding="utf-8"))
    aligned = np.stack([align_gesture(clip) for clip in raw])
    train_ids, val_ids = groups == "train", groups == "val"
    report = {"seed": SEED, "baseline": "hand_gaps", "validation_runs": {}}
    with TemporaryDirectory(dir=DENSE) as folder:
        stage = Path(folder)
        path = stage / "sign_landmarks.keras"
        for variant in ("xy", "xy_depth"):
            data = aligned
            if variant == "xy":
                data = np.concatenate([aligned[:, :, :102], aligned[:, :, -3:]], axis=-1)
            runs = []
            for seed in SEEDS:
                model, run = fit_gap_model(data[train_ids], y[train_ids], data[val_ids],
                                           y[val_ids], labels, weights, seed)
                runs.append(run)
                print(variant, run, flush=True)
                if seed == SEED and variant == "xy_depth":
                    model.save(path)
            report["validation_runs"][variant] = runs

        saved = tf.keras.models.load_model(path, compile=False)
        reference = tf.keras.models.load_model(OUTPUT / "sign_landmarks.keras", compile=False)
        report.update(params=saved.count_params(), input_shape=list(saved.input_shape[1:]))
        fixed = report["validation_runs"]["xy_depth"][0]
        for split in ("train", "val", "masked_val", "test"):
            keep = groups == ("val" if split == "masked_val" else split)
            current = aligned[keep]
            original = np.stack([align_gesture(clip) for clip in baseline_raw[keep]])
            if split == "masked_val":
                current, original = validation_gap(current), validation_gap(original)
            predicted = saved(encode_branches(current), training=False).numpy().argmax(axis=1)
            before = reference(encode_branches(original), training=False).numpy().argmax(axis=1)
            stats = compare_split(stage, split, y[keep], predicted, before, labels)
            if stats["previous_correct"] != previous[split]["correct"]:
                raise ValueError(f"24-frame baseline mismatch on {split}")
            if split in ("val", "masked_val") and stats["correct"] != fixed[f"{split}_correct"]:
                raise ValueError(f"48-frame model mismatch on {split}")
            report[split] = stats
            print(split, stats, flush=True)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for artifact in stage.iterdir():
            artifact.replace(DENSE / artifact.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-depth", action="store_true",
                        help="Compare 48-frame models with and without hand depth")
    if parser.parse_args().dense_depth:
        compare_depth()
    else:
        train()
