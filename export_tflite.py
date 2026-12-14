"""Export and benchmark the 48-frame landmark classifier, then package a mobile candidate."""

import csv
import hashlib
import json
import platform
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

import numpy as np
import tensorflow as tf

from clip_loader import FRAME_COUNT, ROOT, SAMPLE_INTERVAL_S
from train_hand_gaps import DENSE, classifier_inputs, load_dataset


OUTPUT = ROOT / "phase3"
VARIANTS = ("float32", "float16", "int8")
SHAPE = (1, 48, 172)
WARMUP = 50
REPEATS = 10


def convert(saved_model, variant, training):
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
    if variant != "float32":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if variant == "float16":
        converter.target_spec.supported_types = [tf.float16]
    elif variant == "int8":
        def representative_data():
            for clip in training:
                yield [clip[None, ...]]

        converter.representative_dataset = representative_data
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    return converter.convert()


def tensor_spec(detail):
    scale, zero = detail["quantization"]
    spec = {"shape": detail["shape"].tolist(), "dtype": np.dtype(detail["dtype"]).name}
    if detail["dtype"] == np.int8:
        if scale <= 0:
            raise ValueError("Expected a positive scale for INT8")
        spec.update(scale=scale, zero_point=zero)
    return spec


def evaluate(path, variant, features, validation):
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    input_info, = interpreter.get_input_details()
    output_info, = interpreter.get_output_details()
    types = {d["dtype"] for d in interpreter.get_tensor_details()}
    if variant == "int8" and any(np.issubdtype(t, np.floating) for t in types):
        raise ValueError("Integer classifier contains floating-point tensors")
    if variant == "float16" and np.float16 not in types:
        raise ValueError("Float16 weights missing")
    dtype = np.int8 if variant == "int8" else np.float32
    for info, shape in ((input_info, SHAPE), (output_info, (1, 30))):
        if tuple(info["shape"]) != shape or info["dtype"] != dtype:
            raise ValueError(f"Unexpected {variant} interface: {tensor_spec(info)}")
    stats = {"bytes": path.stat().st_size, "input": tensor_spec(input_info),
             "output": tensor_spec(output_info)}
    if variant == "int8":
        scale, zero = input_info["quantization"]
        features = np.clip(np.rint(features / scale) + zero, -128, 127).astype(np.int8)

    set_input = interpreter.set_tensor
    invoke = interpreter.invoke
    get_output = interpreter.get_tensor
    source, target = input_info["index"], output_info["index"]
    predictions = []
    for clip in features:
        set_input(source, clip[None])
        invoke()
        predictions.append(get_output(target)[0])
    probabilities = np.stack(predictions).astype(np.float32)
    if variant == "int8":
        scale, zero = output_info["quantization"]
        probabilities = (probabilities - zero) * scale
    if not np.isfinite(probabilities).all():
        raise ValueError(f"Non-finite {variant} output")

    # Time only the interpreter call on real, pre-encoded single-window inputs.
    inputs = features[validation]
    for clip in inputs[:WARMUP]:
        set_input(source, clip[None])
        invoke()
    elapsed = []
    for _ in range(REPEATS):
        for clip in inputs:
            set_input(source, clip[None])
            start = perf_counter_ns()
            invoke()
            elapsed.append(perf_counter_ns() - start)
    median, p95 = np.percentile(elapsed, [50, 95]) / 1e6
    stats.update(median_ms=float(median), p95_ms=float(p95))
    return probabilities, stats


def compare(probabilities, reference, targets, splits):
    results = {}
    for split in ("train", "val", "test"):
        keep = splits == split
        y = targets[keep]
        scores = probabilities[keep]
        predicted = scores.argmax(axis=1)
        before = reference[keep].argmax(axis=1)
        results[split] = {
            "clips": len(y), "correct": int((predicted == y).sum()),
            "accuracy": float((predicted == y).mean()),
            "changed_from_keras": int((predicted != before).sum()),
            "max_score_difference": float(np.max(np.abs(scores - reference[keep]))),
        }
    return results


def package(stage, selected, stats):
    folder = stage / "package"
    folder.mkdir()
    shutil.copyfile(stage / f"{selected}.tflite", folder / "sign_model.tflite")
    shutil.copyfile(ROOT / "phase1/labels.txt", folder / "labels.txt")
    for detector in ("hand_landmarker.task", "pose_landmarker_lite.task"):
        shutil.copyfile(ROOT / "phase2/models" / detector, folder / detector)
    config = json.loads((ROOT / "phase3_preprocessing.json").read_text(encoding="utf-8"))
    config.update(variant=selected, input=stats["input"], output=stats["output"])
    span = SAMPLE_INTERVAL_S * (FRAME_COUNT - 1)
    config["sampling"].update(frames=SHAPE[1], span_seconds=span,
                              interval_seconds=span / (SHAPE[1] - 1))
    config["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    (folder / "preprocessing.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return sum(p.stat().st_size for p in folder.iterdir())


def main():
    raw, targets, splits, labels, _ = load_dataset(DENSE)
    with (ROOT / "phase1/manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(labels) != 30 or any(i < 0 or i >= 30 or labels[i] != row["label"]
                                for i, row in zip(targets, rows)):
        raise ValueError("Class order does not match the manifest")
    features = classifier_inputs(raw)
    train, val = splits == "train", splits == "val"
    if features.shape != (len(rows), *SHAPE[1:]) or not np.isfinite(features).all():
        raise ValueError("Expected finite 48 x 172 classifier inputs")
    baseline = json.loads((DENSE / "metrics.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(DENSE / "sign_landmarks.keras", compile=False)
    reference = model.predict(features, verbose=0)
    for split in ("train", "val", "test"):
        keep = splits == split
        correct = (reference[keep].argmax(axis=1) == targets[keep]).sum()
        if correct != baseline[split]["correct"] or keep.sum() != baseline[split]["clips"]:
            raise ValueError(f"Could not reproduce Phase 2 results for {split}")

    report = {
        "source": str(DENSE.relative_to(ROOT) / "sign_landmarks.keras"),
        "tensorflow": tf.__version__, "platform": platform.platform(), "cpu": platform.processor(),
        "calibration": {"split": "train", "clips": int(train.sum()),
                        "classes": int(np.unique(targets[train]).size)},
        "timing": {"scope": "TFLite invoke only", "threads": 1, "batch_size": 1,
                   "warmup_windows": WARMUP, "timed_windows": int(val.sum()) * REPEATS},
        "variants": {},
    }
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        stage = Path(tmp)
        saved = stage / "saved_model"
        model.export(str(saved), input_signature=[tf.TensorSpec(SHAPE, tf.float32, name="landmarks")],
                     verbose=False)
        for variant in VARIANTS:
            path = stage / f"{variant}.tflite"
            path.write_bytes(convert(saved, variant, features[train]))
            scores, stats = evaluate(path, variant, features, val)
            stats.update(compare(scores, reference, targets, splits))
            if variant == "float32":
                np.testing.assert_allclose(scores, reference, rtol=1e-4, atol=1e-5)
            report["variants"][variant] = stats
            print(variant, stats, flush=True)

        variants = report["variants"]
        selected = min(variants, key=lambda name: (-variants[name]["val"]["correct"],
                                                   variants[name]["bytes"]))
        report["selection"] = "Highest validation top-1 accuracy, then smallest classifier file"
        report["selected"] = selected
        report["package_bytes"] = package(stage, selected, variants[selected])
        (stage / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (OUTPUT / "package").mkdir(exist_ok=True)
        # Create published files under their destination so they inherit the
        # project directory's permissions instead of the private staging ACL.
        for file in [*stage.glob("*.tflite"), *(stage / "package").iterdir(), stage / "benchmark.json"]:
            target = OUTPUT / file.relative_to(stage)
            pending = target.with_suffix(f".{uuid4().hex}.tmp")
            try:
                shutil.copyfile(file, pending)
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
    print(f"Packaged {selected} under {OUTPUT / 'package'}")


if __name__ == "__main__":
    main()
