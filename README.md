# SignVoice — On-Device Sign Language to Speech (TinyML + Android)

**SignVoice** recognizes **30 dynamic sign language gestures** in real time from a phone camera or PC webcam and speaks the predicted words aloud **100% offline** using an `80.8 KiB` INT8 LiteRT (TFLite) classifier paired with MediaPipe Pose & Hand Landmarkers and on-device Text-to-Speech.

* **Demonstration Video:** [`SignVoice_Demo.mp4`](SignVoice_Demo.mp4) (`2m 27s`, `720×1600` @ `60` fps — all `30 / 30` signs recognized and spoken live on an Android phone)
* **Prebuilt Android APK:** [`releases/SignVoice-debug.apk`](releases/SignVoice-debug.apk) (`61.1 MiB`, Android 8.0+ / API `26+`)
* **Detailed Experiment Log:** [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md)

---

## Supported Vocabulary (`30` Signs)

* **Greetings (`9`):** `Hello`, `How are you`, `Alright`, `Good Morning`, `Good afternoon`, `Good evening`, `Good night`, `Thank you`, `Pleased`
* **Days & Time (`21`):** `Sunday`, `Monday`, `Tuesday`, `Wednesday`, `Thursday`, `Friday`, `Saturday`, `Today`, `Tomorrow`, `Yesterday`, `Week`, `Month`, `Year`, `Hour`, `Minute`, `Second`, `Morning`, `Afternoon`, `Evening`, `Night`, `Time`

---

## 1. How to Run on Your Android Phone

The prebuilt APK [`releases/SignVoice-debug.apk`](releases/SignVoice-debug.apk) already bundles the `int8` classifier (`sign_model.tflite`), both MediaPipe `.task` detectors (`hand_landmarker.task`, `pose_landmarker_lite.task`), labels, and verifier config in `assets/` — no internet connection is required at runtime.

### Option A — Install Directly on Phone
1. Download [`releases/SignVoice-debug.apk`](releases/SignVoice-debug.apk) onto your Android phone (Android 8.0 / API `26` or newer).
2. Open the `.apk` from your Files app, allow **Install unknown apps** if prompted, and tap **Install** *(tap **Install anyway** if Play Protect warns about the debug signing key)*.

### Option B — Install via USB (`adb`)
1. On your phone, enable **Developer options** (tap **Build number** `7` times in **Settings → About phone**) and turn on **USB debugging** *(on Xiaomi/MIUI/HyperOS, also enable **Install via USB**)*.
2. Connect via USB and run:
   ```powershell
   adb devices
   adb install -r releases/SignVoice-debug.apk
   adb shell am start -n in.signvoice.mobile/.MainActivity
   ```

### First-Time Phone Setup & Signing Tips
1. **Grant Camera permission** when **SignVoice** opens.
2. **Ensure an offline English voice is installed:** SignVoice checks for an installed offline English voice. If the panel under **`LAST SIGN`** reads *`Install an offline English voice for audio`*, open Android **Settings → System → Languages & input → Text-to-speech output** → gear icon next to your TTS engine → **Install voice data → English**, download a pack, and reopen **SignVoice**.
3. **Performing signs:**
   * Frame **both shoulders and hands** inside the preview (use **Flip** to switch cameras; tap **30 signs** to view the full list).
   * Start with both hands lowered until the status pill displays **`Ready to sign`**.
   * Perform **one sign**, then **lower both hands back to rest** (or hold the pose steadily for `~1.35s`; *Morning* and *Night* always wait until you lower your hand).
   * The predicted word appears under **`LAST SIGN`** and is spoken automatically (**Pause**, **Replay**, and **Mute** are at the bottom).

---

## 2. How to Run on PC (Webcam or Video File)

Requires Python `3.13` with `tensorflow`, `mediapipe==0.10.35`, `av`, `opencv-python`, `numpy`, and `scikit-learn` (using the prebuilt `phase3/package/`).

* **Live webcam + Windows offline speech:**
  ```powershell
  python webcam_demo.py
  ```
* **Portrait `9:16` crop test (simulates phone framing):**
  ```powershell
  python webcam_demo.py --portrait
  ```
* **Replay a sample clip (captions only with `--mute`):**
  ```powershell
  python webcam_demo.py --video "dataset_320x180\48. Hello\MVI_0029.mp4" --mute
  ```
* **Controls:** Press **`T`** to test speech output; press **`Q`** or **`Esc`** to quit.

---

## 3. Architecture & Verified Results

* **Feature Extraction:** MediaPipe Pose (`7` upper-body points) + MediaPipe Hands (`2` hands × `21` points + palm-scaled world depth) sampled across `48` frames over a `2.76s` window, with wrist-centered crop retries for missed hands (`147` raw channels → `172` aligned two-branch features).
* **Classifier (`train_hand_gaps.py`):** `66,718`-parameter two-branch `Conv1D` (`pose` + `hands`) trained with simulated hand-dropout augmentation on `282` training clips.
* **Quantization (`export_tflite.py`):** Full `int8` post-training quantization (`82,784` bytes / `80.8 KiB`), achieving **`0.0132 ms`** median single-threaded invoke latency on Windows CPU (`benchmark.json`).

| Stage | Train (`282`) | Validation (`116`, `29` classes) | Test (`90`, `30` classes) |
|---|---:|---:|---:|
| Keras FP32 (`dense_depth`) | `282/282` (`100%`) | `116/116` (`100%`) | `83/90` (`92.2%`) |
| Packaged INT8 `.tflite` (`sign_model.tflite`) | `282/282` (`100%`) | `116/116` (`100%`) | `83/90` (`92.2%`) |
| Live speech-gate replay (`evaluate_webcam.py`) | — | `115/116` (`0` wrong, `1` silent) | `76/90` (`5` wrong, `9` silent) |

---

## 4. Verification & Rebuilding from Source

### Run Parity & Unit Tests
```powershell
# Python webcam & speech-gate tests (4 tests)
python -m unittest test_webcam_demo

# Java vs. Python INT8 tensor parity across all 488 clips (0 byte differences)
python android/verify_features.py

# Replay speech-gate benchmarks
python evaluate_webcam.py
```

### Rebuild the Android APK
`android/app/build.gradle` automatically syncs `phase3/package/` and `phase4/yesterday_verifier.json` into app assets (`compileSdk 35`, `minSdk 26`, JDK `17`):
```powershell
cd android
.\gradlew.bat assembleDebug
```
The compiled APK is output to `android/app/build/outputs/apk/debug/app-debug.apk`.

---

## Repository Layout

```text
├── README.md                  # Setup, usage, and project overview
├── PROJECT_ROADMAP.md         # Detailed experiment log across Phases 1–5
├── SignVoice_Demo.mp4         # Edited 30-sign live Android demonstration video
├── releases/
│   └── SignVoice-debug.apk    # Installable Android APK (arm64-v8a, armeabi-v7a, x86_64)
├── android/                   # Native Android app (CameraX + MediaPipe + LiteRT + TTS)
├── dataset_320x180/           # 488 downscaled H.264 color clips across 30 classes (25.45 MiB)
├── phase1/                    # Manifest split (manifest.csv) & ordered labels (labels.txt)
├── phase2/                    # Landmark caches, MediaPipe .task models, & Keras checkpoints
├── phase3/                    # Float32/Float16/INT8 TFLite exports, benchmarks, & mobile package/
├── phase4/                    # Replay benchmarks & Yesterday/Saturday live verifier weights
└── *.py                       # Dataset prep, landmark extraction, training, export, & webcam demo
```
