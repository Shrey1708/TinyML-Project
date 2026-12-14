"""Replay validation landmarks to measure the live speech gate independently of the camera."""

import json

import numpy as np

from train_hand_gaps import DENSE, load_dataset
from webcam_demo import Classifier, CONFIDENCE, RELEASE, ROOT, STABLE, STEP, SignStream


WEEKDAYS = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"}


def replay(stream, clips, labels, stride=1, hold=0, rest=7, track_pair=False):
    results = {"correct": 0, "wrong": 0, "silent": 0, "extra_events": 0,
               "weekday_for_other_sign": 0}
    tick = 0
    if track_pair:
        results["pair_outputs"] = {"Yesterday": {}, "Saturday": {}}
        results["time_of_day_outputs"] = {"Morning": {}, "Evening": {}, "Night": {}}
    for clip, label in zip(clips, labels):
        if hold:
            clip = np.insert(clip, 24, np.repeat(clip[23:24], hold, axis=0), axis=0)
        if rest:
            # Allow the release timer to finish before assigning events to the
            # next clip. A raised last frame stays raised during this extension.
            clip = np.concatenate([clip, np.repeat(clip[-1:], rest, axis=0)])
        events = []
        for sample in clip[::stride]:
            event = stream.update(tick * STEP, sample)
            if event:
                events.append(event[0])
                if event[0] in WEEKDAYS and label not in WEEKDAYS:
                    results["weekday_for_other_sign"] += 1
            tick += stride
        if track_pair:
            for group in ("pair_outputs", "time_of_day_outputs"):
                if label in results[group]:
                    counts = results[group][label]
                    outcome = ", ".join(events) or "silent"
                    counts[outcome] = counts.get(outcome, 0) + 1
        if not events:
            results["silent"] += 1
        else:
            results["correct" if events[0] == label else "wrong"] += 1
            results["extra_events"] += len(events) - 1
    return results


def simulate_saturday_error(model, clips, labels, saturday):
    """Inject a wrong top score to exercise the verifier even on clean clips."""
    result = {"injected_scores": {"Saturday": saturday, "Yesterday": round(1 - saturday, 2)}}
    for name in ("Yesterday", "Saturday"):
        counts = {"Yesterday": 0, "Saturday": 0, "silent": 0}
        for clip in clips[labels == name]:
            word, score = model.verifier.check(clip, "Saturday", saturday, 1 - saturday)
            counts[word if score >= CONFIDENCE else "silent"] += 1
        result[name] = counts
    return result


def main():
    raw, targets, groups, names, _ = load_dataset(DENSE)
    validation = np.flatnonzero(groups == "val")
    order = np.random.default_rng(42).permutation(validation)
    clips, labels = raw[order], np.array(names)[targets[order]]
    model = Classifier()
    report = {
        "validation_clips": len(clips), "classes": len(set(labels)), "settings": [],
        "defaults": {"confidence": CONFIDENCE, "stable": STABLE, "release": RELEASE},
        "replay": "Shuffled cached clips with 7 repeated final samples, except no_pause",
    }
    for threshold, stable, release in ((0.55, 2, 0.12), (0.70, 2, 0.15), (0.70, 3, 0.18), (0.85, 3, 0.24)):
        stream = SignStream(model, threshold, stable, release)
        default = (threshold, stable, release) == (CONFIDENCE, STABLE, RELEASE)
        result = replay(stream, clips, labels, track_pair=default)
        if default:
            report["default_replay"] = result
        report["settings"].append(dict(confidence=threshold, stable=stable, release=release, **result))
        print(report["settings"][-1], flush=True)
    if "default_replay" not in report:
        report["default_replay"] = replay(SignStream(model), clips, labels, track_pair=True)
    report["no_pause"] = replay(SignStream(model), clips, labels, rest=0)
    report["half_rate"] = replay(SignStream(model), clips, labels, stride=2)
    report["one_second_hold"] = replay(SignStream(model), clips, labels, hold=17)
    report["four_second_hold"] = replay(SignStream(model), clips, labels, hold=68)
    missing = clips.copy()
    missing[:, :, 14:144] = 0
    missing[:, :, -2:] = 0
    report["no_hands"] = replay(SignStream(model), missing, labels)
    # A stress test for the old fixed 1.20 release threshold. Real seated
    # recordings can also change arm orientation and hand visibility.
    high_rest = clips.copy()
    high_rest[:, :, [11, 13]] = np.minimum(high_rest[:, :, [11, 13]], 1.0)
    report["limited_wrist_lowering"] = replay(SignStream(model), high_rest, labels)
    # Edges may contain transitions. They are only an idle proxy, independent
    # of the wrist-height rule and without any explicit idle class.
    edges = np.concatenate([clips[:, :5], clips[:, -5:]], axis=1).reshape(-1, raw.shape[-1])
    stream = SignStream(model)
    events = sum(stream.update(i * STEP, sample) is not None for i, sample in enumerate(edges))
    minutes = len(edges) * STEP / 60
    report["clip_edge_proxy"] = {"minutes": minutes, "events": events, "per_minute": events / minutes}
    test = np.random.default_rng(42).permutation(np.flatnonzero(groups == "test"))
    test_labels = np.array(names)[targets[test]]
    report["test_replay"] = {"clips": len(test), "classes": len(set(test_labels)),
                             **replay(SignStream(model), raw[test], test_labels, track_pair=True)}
    held_out = np.concatenate([validation, test])
    report["simulated_scores_verifier_only"] = [
        simulate_saturday_error(model, raw[held_out], np.array(names)[targets[held_out]], score)
        for score in (0.80, 0.99)
    ]
    output = ROOT / "phase4"
    output.mkdir(exist_ok=True)
    data = json.dumps(report, indent=2)
    (output / "replay.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
