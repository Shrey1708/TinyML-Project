"""Train and run a small second opinion for the live Yesterday/Saturday mix-up."""

import json
from pathlib import Path

import numpy as np


WEIGHTS = Path(__file__).resolve().parent / "phase4/yesterday_verifier.json"


def describe(window):
    """Summarize a handedness-normalized gesture in palm and shoulder units."""
    pose = window[(window[:, -3] > 0) & (window[:, 13] < 0.65)]
    hand = pose[pose[:, -1] > 0]
    # Low camera rates and simulated holds can repeat the same observation.
    hand = hand[np.unique(hand[:, 60:102], axis=0, return_index=True)[1]]
    if len(hand) < 4:
        return None
    xy = hand[:, 60:102].reshape(-1, 21, 2)
    scale = np.linalg.norm(xy[:, [5, 9, 13, 17]], axis=-1).max(axis=1)
    xy = xy / np.maximum(scale, 0.25)[:, None, None]
    tips = [8, 12, 16, 20]
    reach = np.linalg.norm(xy[:, tips], axis=-1)
    depth = hand[:, 123:144]
    shape = np.column_stack((
        depth[:, tips].mean(axis=1), xy[:, 8], reach[:, 0] - reach[:, 1:].mean(axis=1),
        xy[:, 4, 0], depth[:, 4], hand[:, 13] - hand[:, 1], hand[:, 12] - hand[:, 0],
    ))
    wrist = pose[:, 12:14] - pose[:, :2]
    travel = wrist[3 * len(wrist) // 4:].mean(axis=0) - wrist[:len(wrist) // 4].mean(axis=0)
    return np.r_[np.median(shape, axis=0), np.ptp(wrist, axis=0), wrist.min(axis=0), travel]


class YesterdayVerifier:
    def __init__(self):
        data = json.loads(WEIGHTS.read_text(encoding="utf-8"))
        self.weights = np.array(data["weights"])
        self.bias = data["bias"]

    def check(self, window, label, score, yesterday):
        """Return a speech decision score, not a calibrated probability."""
        if label not in ("Saturday", "Yesterday") and not (label == "Thursday" and yesterday >= 0.40):
            return label, score
        features = describe(window)
        if features is None:
            return label, 0.0 if label == "Saturday" else score
        logit = self.weights @ features + self.bias
        support = float(1 / (1 + np.exp(-np.clip(logit, -50, 50))))
        if label == "Saturday":
            # Require positive evidence from both classifiers to change a word.
            # A conflicting hand shape alone can only withhold speech.
            if support >= 0.90 and yesterday >= 0.10:
                return "Yesterday", support * min(1.0, score + yesterday)
            if support >= 0.5 or (features[0] > 0.30 and features[1] < 0.70):
                return label, 0.0
        elif support >= 0.90:
            return "Yesterday", max(yesterday, (yesterday + support) / 2)
        return label, score


def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_hand_gaps import DENSE, load_dataset
    from webcam_demo import normalize_handedness

    raw, targets, groups, names, _ = load_dataset(DENSE)
    examples, positives = [], []
    for i in np.flatnonzero(groups == "train"):
        features = describe(normalize_handedness(raw[i]))
        if features is not None:
            examples.append(features)
            positives.append(names[targets[i]] == "Yesterday")
    scaler = StandardScaler().fit(examples)
    model = LogisticRegression(class_weight="balanced").fit(scaler.transform(examples), positives)
    # Fold standardization into the coefficients so inference only needs NumPy.
    weights = model.coef_[0] / scaler.scale_
    data = {"training_clips": len(examples), "positives": sum(positives),
            "weights": weights.tolist(), "bias": float(model.intercept_[0] - weights @ scaler.mean_)}
    WEIGHTS.parent.mkdir(exist_ok=True)
    WEIGHTS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Trained on {len(examples)} clips including {sum(positives)} Yesterday examples")


if __name__ == "__main__":
    train()
