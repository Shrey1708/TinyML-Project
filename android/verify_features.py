"""Compare Android's exact input bytes and model winners with the Python reference."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train_hand_gaps import DENSE, classifier_inputs, load_dataset
from webcam_demo import Classifier

def main():
    x, _, _, _, _ = load_dataset(DENSE)
    m = Classifier()
    scale, zero = m.source["quantization"]
    expected = np.clip(np.rint(classifier_inputs(x) / scale) + zero, -128, 127).astype(np.int8)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["javac", "-d", tmp, str(HERE / "app/src/main/java/in/signvoice/mobile/Features.java"),
                        str(HERE / "Verify.java")], check=True)
        out = subprocess.run(["java", "-cp", tmp, "in.signvoice.mobile.Verify",
                              str(scale), str(zero)], check=True, input=x.astype(">f4").tobytes(),
                             stdout=subprocess.PIPE)
    actual = np.frombuffer(out.stdout, dtype=np.int8).reshape(expected.shape)
    def predict(tensor):
        m.engine.set_tensor(m.source["index"], tensor[None])
        m.engine.invoke()
        return m.engine.get_tensor(m.target["index"])[0].argmax()
    errors = np.abs(actual.astype(int) - expected)
    changed = np.flatnonzero(errors.any(axis=(1,2)))
    flips = [int(i) for i in changed if predict(expected[i]) != predict(actual[i])]
    print(f"{len(x)} clips, {np.count_nonzero(errors)} of {errors.size} bytes differ, "
          f"max error {errors.max()}, changed winners {flips}")
    if errors.max() > 1 or flips or np.mean(errors != 0) > .0001:
        for i in np.flatnonzero(errors.max(axis=(1,2))>1)[:6]:
            t,j = np.unravel_index(errors[i].argmax(), errors[i].shape)
            print(i, t,j,expected[i,t,j],actual[i,t,j],np.flatnonzero(errors[i].max(axis=0)>1)[:15])
        print("changed",len(changed),"channels",np.bincount(np.nonzero(errors)[2],minlength=172))
        raise SystemExit("Classifier parity check failed")

if __name__ == "__main__":
    main()
