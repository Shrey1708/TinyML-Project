"""Compare gesture-aligned landmark CNNs on the existing 30-sign recording-block split."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

from train_landmarks import (
    ROOT, SEED, AugmentedBatches, add_hand_motion, build_model, resample_sequence,
)


CACHE_DIR = ROOT / "phase2/1080p/wrist_retry"
PREVIOUS = CACHE_DIR / "motion/augmented"
OUTPUT = CACHE_DIR / "aligned_baseline"
SEEDS = (SEED, 43, 44)


def align_gesture(sequence):
    """Retain the raised-wrist interval, plus roughly 240 ms at each end."""
    present = sequence[:, -3].astype(bool)
    if not present.any():
        return sequence
    # Image y increases downwards. Use shoulder-width units and the clip's own
    # lower wrist posture so an already raised hand does not trigger every frame.
    height = np.minimum(sequence[:, 11], sequence[:, 13])
    threshold = min(1.1, np.percentile(height[present], 90) - 0.2)
    raised = (height <= threshold) & present
    pairs = np.flatnonzero(raised[1:] & raised[:-1])
    if not len(pairs):
        return sequence
    padding = round(len(sequence) / 12)
    start = max(0, pairs[0] - padding)
    end = min(len(sequence) - 1, pairs[-1] + 1 + padding)
    if end - start < 2 * padding + 1 or (start == 0 and end == len(sequence) - 1):
        return sequence
    return resample_sequence(sequence, np.linspace(start, end, len(sequence)))


def step_change(values, present):
    result = np.zeros_like(values)
    result[:, 1:] = np.diff(values, axis=1) * (present[:, 1:] * present[:, :-1])
    return result


def hand_geometry(batch):
    """Encode arm trajectories, finger extension, spread and orientation per frame."""
    body = batch[:, :, :14]
    masks = batch[:, :, -3:]
    nose = body[:, :, :2]
    left, right = body[:, :, 10:12], body[:, :, 12:14]
    parts = [body, left - nose, right - nose, left - right,
             step_change(body[:, :, 10:14], masks[:, :, :1])]
    tips = [4, 8, 12, 16, 20]
    bases = [1, 5, 9, 13, 17]
    for slot, pose_wrist in enumerate((left, right)):
        start = 14 + 44 * slot
        observed = masks[:, :, slot + 1:slot + 2]
        wrist = np.where(observed, batch[:, :, start:start + 2], pose_wrist)
        points = batch[:, :, start + 2:start + 44].reshape(*batch.shape[:2], 21, 2)
        # The source normalization uses one projected palm bone. A palm edge
        # seen end-on can amplify noise, so use the longest visible palm span.
        knuckles = points[:, :, [5, 9, 13, 17]]
        length = np.linalg.norm(knuckles, axis=-1).max(axis=-1)
        width = np.linalg.norm(points[:, :, 5] - points[:, :, 17], axis=-1)
        scale = np.maximum(np.maximum(length, width), 0.25)
        points = np.clip(points / scale[:, :, None, None], -3, 3)
        tip_xy = points[:, :, tips]
        chord = tip_xy - points[:, :, bases]
        fingers = points[:, :, 1:].reshape(*batch.shape[:2], 5, 4, 2)
        path = np.linalg.norm(np.diff(fingers, axis=3), axis=-1).sum(axis=3)
        extension = np.linalg.norm(chord, axis=-1) / np.maximum(path, 1e-5)
        spread = np.linalg.norm(tip_xy[:, :, [0, 1, 2, 3, 0, 0, 0]]
                                - tip_xy[:, :, [1, 2, 3, 4, 2, 3, 4]], axis=-1)
        flat_tips = tip_xy.reshape(*batch.shape[:2], 10)
        shape = np.concatenate((flat_tips, chord.reshape(*batch.shape[:2], 10),
                                extension, spread), axis=-1)
        # Reduce the influence of fingers on a lowered resting hand.
        gain = np.clip((1.6 - pose_wrist[:, :, 1:2]) / 0.7, 0.15, 1.0)
        parts.extend([wrist, shape * gain, step_change(flat_tips, observed) * gain])
    return np.concatenate([*parts, masks], axis=-1)


ENCODERS = {"motion": add_hand_motion, "geometry": hand_geometry}


def classifier_inputs(raw, encoder):
    """Turn a batch of raw 24 x 105 wrist-retry clips into the saved model's input."""
    aligned = np.stack([align_gesture(clip) for clip in raw])
    return ENCODERS[encoder](aligned)


def fit_epochs(train_x, train_y, val_x, val_y, labels, weights, encoder, seed, epochs, callbacks,
               *, model_builder=build_model, transform_batch=None):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = model_builder(val_x.shape[1:], len(labels))
    batches = AugmentedBatches(train_x, train_y, 16, encode=encoder, seed=seed,
                               transform_batch=transform_batch)
    history = model.fit(
        batches, validation_data=(val_x, val_y), epochs=epochs, class_weight=weights,
        shuffle=False, verbose=0, callbacks=callbacks,
    )
    return model, history.history


def fit_candidate(train_x, train_y, val_x, val_y, labels, weights, encoder, seed, path):
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=18,
                                            restore_best_weights=True)
    model, history = fit_epochs(train_x, train_y, val_x, val_y, labels, weights,
                                encoder, seed, 120, [stop])
    best = int(np.argmin(history["val_loss"]))
    if path is not None:
        model.save(path)
    return {
        "seed": seed, "epochs_run": len(history["loss"]), "selected_epoch": best + 1,
        "val_loss": float(history["val_loss"][best]),
        "val_correct": int((model.predict(val_x, verbose=0).argmax(axis=1) == val_y).sum()),
    }


def compare_split(output, split, y, predictions, reference, labels):
    matrix = confusion_matrix(y, predictions, labels=np.arange(len(labels)))
    support = matrix.sum(axis=1)
    covered = support > 0
    with (output / f"{split}_confusion.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual / predicted", *labels])
        writer.writerows([label, *row] for label, row in zip(labels, matrix))
    hit, before = predictions == y, reference == y
    return {
        "clips": len(y), "classes": int(covered.sum()), "correct": int(hit.sum()),
        "accuracy": float(hit.mean()),
        "macro_recall_present_classes": float((matrix.diagonal()[covered] / support[covered]).mean()),
        "previous_correct": int(before.sum()), "gained": int((hit & ~before).sum()),
        "lost": int((before & ~hit).sum()),
    }


def reference_scores(train_x, train_y, val_x, val_y, labels, weights, previous_metrics):
    """Repeat the original, unaligned baseline with the two additional seeds."""
    scores = {str(SEED): previous_metrics["val"]["correct"]}
    for seed in SEEDS[1:]:
        result = fit_candidate(train_x, train_y, add_hand_motion(val_x), val_y, labels,
                               weights, add_hand_motion, seed, None)
        scores[str(seed)] = result["val_correct"]
    return scores


def load_dataset(cache_dir=CACHE_DIR):
    with (ROOT / "phase1/manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels = (ROOT / "phase1/labels.txt").read_text(encoding="utf-8").splitlines()
    with np.load(cache_dir / "landmarks.npz", allow_pickle=False) as cache:
        if cache["paths"].tolist() != [r["path"] for r in rows]:
            raise ValueError("The landmark cache and manifest differ")
        raw = cache["features"]
    y = np.array([int(r["label_id"]) for r in rows])
    groups = np.array([r["split"] for r in rows])
    training, validation = groups == "train", groups == "val"
    counts = np.bincount(y[training], minlength=len(labels))
    if (counts == 0).any():
        raise ValueError("Every sign must have training clips")
    weights = {i: float(training.sum() / (len(labels) * n)) for i, n in enumerate(counts)}
    return raw, y, groups, labels, weights


def train():
    tf.config.experimental.enable_op_determinism()
    raw, y, groups, labels, weights = load_dataset()
    training, validation = groups == "train", groups == "val"
    aligned_train = np.stack([align_gesture(clip) for clip in raw[training]])
    previous = tf.keras.models.load_model(PREVIOUS / "sign_landmarks.keras", compile=False)
    previous_metrics = json.loads((PREVIOUS / "metrics.json").read_text(encoding="utf-8"))
    controls = reference_scores(raw[training], y[training], raw[validation], y[validation],
                                labels, weights, previous_metrics)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temp:
        stage = Path(temp)
        runs = {}
        for name, encoder in ENCODERS.items():
            val_x = classifier_inputs(raw[validation], name)
            runs[name] = []
            for seed in SEEDS:
                checkpoint = stage / f"{name}.keras" if seed == SEED else None
                run = fit_candidate(aligned_train, y[training], val_x, y[validation], labels,
                                    weights, encoder, seed, checkpoint)
                runs[name].append(run)
                print(name, run, flush=True)
        # Rank by median validation hits. Resolve ties using the fixed deployment
        # seed, then its validation loss. Never select a seed by its test score.
        def rank(name):
            fixed = runs[name][0]
            return (np.median([r["val_correct"] for r in runs[name]]),
                    fixed["val_correct"], -fixed["val_loss"])

        selected = max(runs, key=rank)
        path = stage / f"{selected}.keras"
        model = tf.keras.models.load_model(path, compile=False)
        report = {"encoder": selected, "seed": SEED, "validation_runs": runs,
                  "reference_validation_correct_by_seed": controls,
                  "input_shape": list(model.input_shape[1:]), "params": model.count_params()}
        for split in ("train", "val", "test"):
            if split == "test":
                improves_median = rank(selected)[0] > np.median(list(controls.values()))
                if not improves_median or report["val"]["correct"] <= controls[str(SEED)]:
                    report["test_skipped"] = "The candidate did not clear the validation comparison"
                    break
            keep = groups == split
            predictions = model.predict(classifier_inputs(raw[keep], selected), verbose=0).argmax(axis=1)
            reference = previous.predict(add_hand_motion(raw[keep]), verbose=0).argmax(axis=1)
            stats = compare_split(stage, split, y[keep], predictions, reference, labels)
            if stats["previous_correct"] != previous_metrics[split]["correct"]:
                raise ValueError(f"Could not reproduce the comparison model on {split}")
            if split == "val" and stats["correct"] != runs[selected][0]["val_correct"]:
                raise ValueError("Reloaded model did not reproduce its validation result")
            report[split] = stats
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        path.replace(OUTPUT / "sign_landmarks.keras")
        for matrix_path in stage.glob("*_confusion.csv"):
            matrix_path.replace(OUTPUT / matrix_path.name)
        if "test_skipped" in report:
            (OUTPUT / "test_confusion.csv").unlink(missing_ok=True)
        (stage / "metrics.json").replace(OUTPUT / "metrics.json")
    print(json.dumps(report, indent=2))


def compare_duration(epochs):
    """Replay the original seeds, allowing each to finish the full epoch budget."""
    tf.config.experimental.enable_op_determinism()
    raw, y, groups, labels, weights = load_dataset()
    training, validation = groups == "train", groups == "val"
    baseline = json.loads((OUTPUT / "metrics.json").read_text(encoding="utf-8"))
    name = baseline["encoder"]
    originals = baseline["validation_runs"][name]
    if epochs <= max(run["epochs_run"] for run in originals):
        raise ValueError("Choose a duration longer than all of the recorded baseline runs")

    aligned = np.stack([align_gesture(clip) for clip in raw[training]])
    val_x = classifier_inputs(raw[validation], name)
    val_y = y[validation]
    output = OUTPUT / f"epochs_{epochs}"
    output.mkdir(exist_ok=True)
    runs = []
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        path = stage / "sign_landmarks.keras"
        with (stage / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["seed", "epoch", "loss", "accuracy", "val_loss", "val_correct"])
            for old in originals:
                seed = old["seed"]
                callbacks = []
                if seed == baseline["seed"]:
                    callbacks.append(tf.keras.callbacks.ModelCheckpoint(
                        filepath=path, monitor="val_loss", save_best_only=True))
                _, history = fit_epochs(aligned, y[training], val_x, val_y, labels, weights,
                                        ENCODERS[name], seed, epochs, callbacks)
                correct = np.rint(np.array(history["val_accuracy"]) * len(val_y)).astype(int)
                losses = history["val_loss"]
                for i in range(epochs):
                    writer.writerow([seed, i + 1, history["loss"][i], history["accuracy"][i],
                                     losses[i], correct[i]])
                # Check that the repeated run recovered the earlier checkpoint before
                # attributing a difference in performance to additional training.
                early = int(np.argmin(losses[:old["epochs_run"]]))
                best = int(np.argmin(losses))
                result = {
                    "seed": seed, "original_stop": old["epochs_run"],
                    "original_best_epoch": old["selected_epoch"], "original_correct": old["val_correct"],
                    "reproduced_original": bool(early + 1 == old["selected_epoch"]
                                                and correct[early] == old["val_correct"]
                                                and np.isclose(losses[early], old["val_loss"])),
                    "best_epoch": best + 1, "best_loss": losses[best], "best_correct": int(correct[best]),
                    "final_loss": losses[-1], "final_correct": int(correct[-1]),
                }
                runs.append(result)
                print(result, flush=True)
        fixed = next(run for run in runs if run["seed"] == baseline["seed"])
        previous = tf.keras.models.load_model(OUTPUT / "sign_landmarks.keras", compile=False)
        saved = tf.keras.models.load_model(path, compile=False)
        report = {"epochs": epochs, "encoder": name, "seed": fixed["seed"], "runs": runs}
        for split in ("val", "test"):
            if split == "test":
                median_gain = (np.median([r["best_correct"] for r in runs])
                               > np.median([r["original_correct"] for r in runs]))
                if not median_gain or fixed["best_correct"] <= fixed["original_correct"]:
                    report["test_skipped"] = "No accuracy gain on both the fixed seed and the median seed result"
                    break
            keep = groups == split
            inputs = val_x if split == "val" else classifier_inputs(raw[keep], name)
            predicted = saved.predict(inputs, verbose=0).argmax(axis=1)
            reference = previous.predict(inputs, verbose=0).argmax(axis=1)
            stats = compare_split(stage, split, y[keep], predicted, reference, labels)
            if stats["previous_correct"] != baseline[split]["correct"]:
                raise ValueError(f"Baseline {split} predictions differ from the recorded score")
            if split == "val" and stats["correct"] != fixed["best_correct"]:
                raise ValueError("Saved checkpoint did not reproduce its validation score")
            report[split] = stats
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for artifact in stage.iterdir():
            artifact.replace(output / artifact.name)
        if "test_skipped" in report:
            (output / "test_confusion.csv").unlink(missing_ok=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-run", type=int, metavar="EPOCHS",
                        help="Compare a longer fixed epoch budget against the saved aligned baseline")
    args = parser.parse_args()
    if args.long_run is None:
        train()
    else:
        compare_duration(args.long_run)
