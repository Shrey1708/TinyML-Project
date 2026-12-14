# Sign Language to Speech (TinyML / Mobile) — Project Status & Roadmap

This document tracks everything completed so far in `D:\Trimester 5\TinyML\smol project` and the remaining work required to train, quantize, and run live sign-language-to-speech on a phone camera.

---

## 1. What Has Been Done

### Dataset Audit & Inspection
* Audited the raw video dataset (`488` files total: `413` `.MOV` + `75` `.MP4`, **`5.60 GiB`** total) across `5` split archives:
  * `Greetings_1of2\Greetings\` (`48. Hello` – `52. Good afternoon`)
  * `Greetings_2of2\Greetings\` (`53. Good evening` – `56. Pleased`)
  * `Days_and_Time_1of3\Days_and_Time\` (`66. Sunday` – `73. Today`)
  * `Days_and_Time_2of3\Days_and_Time\` (`74. Tomorrow` – `80. Minute`)
  * `Days_and_Time_3of3\Days_and_Time\` (`81. Second` – `86. Time`)
* Verified all `488` source clips are `1920×1080`, `25` fps (`25/1`), `h264`, rotation `0`, across **`30` sign classes** (`14`–`22` clips per class).
* Verified installed Python environment (`Python 3.13.16`): `av`, `opencv-python`, `tensorflow` (`2.21.0`), `tensorflow-model-optimization`, `torch`, `ultralytics`, `onnxruntime`, `scikit-learn`, and `sounddevice` (`ffmpeg` CLI and `mediapipe` are not installed).

### Grayscale vs. Color & Compression Benchmarking
* Generated side-by-side `320×180` previews from `Greetings_1of2\Greetings\48. Hello\MVI_0029.MOV` (`13.08 MB`):
  * `preview\MVI_0029_320x180_color.mp4` (`68.6 KB` / `70,202` bytes)
  * `preview\MVI_0029_320x180_gray.mp4` (`60.3 KB` / `61,765` bytes)
* **Decision made:** Downscale the dataset in **color** (`320×180`) rather than saving grayscale-only files, saving `>99%` disk space while preserving skin-vs-clothing contrast for optional pose/hand extraction and still allowing on-the-fly grayscale conversion (`cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`) during training.

### Batch Downscaling & Verification
* Built [`downscale_videos.py`](downscale_videos.py) using PyAV (`libx264`, `crf=23`, `preset=fast`, `yuv420p`, audio stripped, multiprocessing enabled).
* Converted all `488` videos into a unified `30`-class directory layout under `dataset_320x180/<class>/<stem>.mp4`:
  * **Output size:** **`25.45 MiB`** across `488` `.mp4` files in `30` class folders (`9` Greetings classes + `21` Days & Time classes).
  * **Verification:** `0` frame mismatches (`src_frames == dst_frames` on every clip), `0` temp file leftovers, all outputs confirmed `320×180`, `25/1` fps, `h264`.
  * **Originals preserved:** `Greetings_*` and `Days_and_Time_*` (`5.60 GiB`) remain untouched as backups.

### Target Deployment Defined
* Target platform chosen: **Phone camera** detecting signs in real time and speaking the recognized word/phrase via on-device Text-to-Speech (`.tflite` model + mobile TTS).

---

## 2. What Has To Be Done

### Phase 1 — Dataset Split, Labels & Preprocessing

- [x] Include all 30 signs, covering 9 Greetings and 21 Days & Time classes.
- [x] Use the original camera timestamps to assign whole recording blocks to a split. Training has 282 clips across 30 signs, validation has 116 across 29, and test has 90 across 30. *Second* occurs in two blocks, with 12 training clips and 3 test clips. Signer identities are unverified. [Split manifest](phase1/manifest.csv)
- [x] Assign model IDs 0–29 in numeric source-folder order. Each line gives the spoken label for its zero-based index. [Labels](phase1/labels.txt)
- [x] Sample 24 RGB frames at 120 ms intervals from the center of each clip, repeating endpoint frames for short clips. The loader supports optional grayscale, normalization, and training-only brightness, contrast, and translation. Use the same 2.76-second span between first and last samples on the phone. [Clip loader](clip_loader.py)

Run `python prepare_dataset.py` from the project root to rebuild the manifest and labels using the five original recording folders and the converted videos.

### Phase 2 — Choose & Train the Sign Recognition Model
The first experiment uses Option B for all 30 signs.

#### Option A: Single `.tflite` Vision Model *(Simplest 1-file phone integration)*
- [ ] Build a TensorFlow/Keras spatiotemporal classifier (e.g., `MobileNetV3Small` / `MobileNetV2` frame feature extractor + temporal pooling / `1D-CNN` / `GRU`, or a compact depthwise-separable CNN on `96×96` or `128×128` grayscale/motion frames).
- [ ] Train with augmentation, dropout/regularization, and early stopping (handling `14`–`22` clips/class imbalance via class weights).
- [ ] Evaluate validation/test top-1 accuracy and inspect the confusion matrix to spot easily confused signs.

#### Option B: Hand + Pose Landmarks → Tiny `.tflite` Classifier

- [x] Extract two hands and seven upper-body points with MediaPipe 0.10.35 in image mode. The extractor uses shoulder-relative body and wrist positions, palm-relative finger coordinates, and three presence flags for the body and hands. The project-local `.venv` supplies MediaPipe. [Extractor](extract_landmarks.py) · [Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) · [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [x] Cache 24 frames × 105 features for each of the 488 clips, indexed by relative clip path. [Landmark cache](phase2/landmarks.npz)
- [x] Train a 60,158-parameter temporal CNN with class weighting. Validation loss selected epoch 10. The reloaded model scored 185/282 on training (65.6%), 34/116 on validation (29.3%), and 17/90 on the held-out test (18.9%). Each test sign has three examples. [Training script](train_landmarks.py) · [Saved classifier](phase2/sign_landmarks.keras) · [Metrics](phase2/metrics.json) · [Test confusion matrix](phase2/test_confusion.csv)

The 1080p follow-up used the original recordings and the same 24 frame indices, detector settings, split, and classifier training procedure as the 320×180 transcodes. This comparison includes both the change in resolution and the effect of transcoding.

| Measure | 320×180 transcodes | 1080p originals |
|---|---:|---:|
| Training frames with at least one detected hand | 46.2% | 84.6% |
| Validation frames with at least one detected hand | 87.3% | 93.0% |
| Validation signs classified correctly | 34/116 (29.3%) | 48/116 (41.4%) |
| Test signs classified correctly | 17/90 (18.9%) | 22/90 (24.4%) |

Use the 1080p originals for offline landmark extraction. Validation loss selected epoch 15. The saved classifier recognized five additional test clips overall, though three test clips had no detected hands anywhere in the sampled window. Phone-camera accuracy and latency still need measurement. [1080p classifier](phase2/1080p/sign_landmarks.keras) · [Paired detection counts and accuracy](phase2/1080p/metrics.json) · [Test confusion matrix](phase2/1080p/test_confusion.csv)

To reproduce this experiment from the project root with the installed environments and detector models:

```powershell
python prepare_dataset.py
.\.venv\Scripts\python.exe extract_landmarks.py --workers 3
python train_landmarks.py
.\.venv\Scripts\python.exe extract_landmarks.py --originals --workers 3
python train_landmarks.py --originals
```

**Motion experiment.** The classifier trained on all 30 signs with 24 additional inputs per sample. For each hand these describe the change in body-relative wrist position and palm-relative fingertip positions over 120 ms. Missing or newly detected hands contribute zero motion for that step. Using the same clips and seed, the model scored 59/116 on validation (50.9%, up from 48/116) and 25/90 on the existing test set (27.8%, up from 22/90). The test set has three clips per sign and has been used for previous comparisons. Reproduce with `python train_landmarks.py --originals --motion`. [Model](phase2/1080p/motion/sign_landmarks.keras) · [Metrics](phase2/1080p/motion/metrics.json) · [Validation confusion matrix](phase2/1080p/motion/val_confusion.csv)

**Landmark audit.** Across the four validation clips per sign, the motion model classified Evening 4/4, Friday 1/4, Yesterday 0/4, and Morning 3/4. In the Friday clips the right hand was missing on 25/37 raised-wrist samples while the other hand remained detected. A separate detector pass on a wrist-centered crop produced a wrist match on 21/25 Friday misses and 29/45 misses across the four signs. These are positional matches on selected validation frames. The motion classifier used the original full-frame detections. Reproduce the overlay and counts with `.\.venv\Scripts\python.exe review_morning.py`. [Audit video](phase2/1080p/morning_overlays.mp4) · [Per-sign wrist counts](phase2/1080p/morning_wrist_audit.json)

**Wrist-centered retry experiment.** This 30-sign classifier retries each missing hand on a crop centered at its pose wrist, then computes the same 129 motion-model inputs. On validation, both hands were detected on 2,300/2,784 sampled frames (82.6%, up from 72.8%). The classifier scored 65/116 on validation (56.0%, up from 59/116) and 44/90 on the existing test set (48.9%, up from 25/90). Friday improved from 1/4 to 3/4 on validation. Tomorrow fell from 3/4 to 0/4, and Yesterday remained at 0/4. Evaluation on new signers and on-device timing are pending. [Classifier](phase2/1080p/wrist_retry/motion/sign_landmarks.keras) · [Metrics](phase2/1080p/wrist_retry/motion/metrics.json) · [Validation confusion matrix](phase2/1080p/wrist_retry/motion/val_confusion.csv)

From the project root, reproduce the wrist-centered retry run with:

```powershell
.\.venv\Scripts\python.exe extract_landmarks.py --originals --wrist-retry --workers 3
python train_landmarks.py --originals --motion --wrist-retry
```

**Training augmentation.** The augmented baseline uses the wrist-retry landmarks and the same 129-channel classifier input. Each training epoch visits the 282 training clips once. A clip has a 75% chance of a speed adjustment (0.8–1.2×), a time shift (up to two samples) and an in-plane rotation (up to 8°). Motion is recomputed after the transform. Validation, test and inference use the original timing and coordinates.

Validation loss selected epoch 43. The augmented model scored 92/116 on validation (79.3%) and 60/90 on the existing test set (66.7%). Relative to the previous wrist-retry model, it corrected 27 validation predictions with zero regressions. On test it corrected 20 predictions and missed four clips previously recognized. *Yesterday* remained at 0/4 on validation and 0/3 on test. Each test sign has three clips, and the test recordings have appeared in earlier comparisons. Reproduce with `python train_landmarks.py --originals --motion --wrist-retry --augment`. [Classifier](phase2/1080p/wrist_retry/motion/augmented/sign_landmarks.keras) · [Metrics](phase2/1080p/wrist_retry/motion/augmented/metrics.json) · [Test confusion matrix](phase2/1080p/wrist_retry/motion/augmented/test_confusion.csv)

**Current baseline for all 30 signs.** The model takes the same 24 wrist-retry landmark samples from the 1080p recordings. Preprocessing finds consecutive frames with a raised wrist, keeps two surrounding samples on either side where available, and resamples that interval to 24 steps. It falls back to the original window if it cannot identify a usable interval. The classifier receives 115 features per step, including wrist positions relative to the face, finger extension and spread, and fingertip movement. Finger features receive less weight when a hand is lowered. The CNN has 62,078 parameters. [Training and inference preprocessing](train_aligned_baseline.py) · [Saved classifier](phase2/1080p/wrist_retry/aligned_baseline/sign_landmarks.keras)

Validation results use the same 116 clips and training split for every run. The representation was selected by median validation accuracy across three seeds. Seed 42 was fixed in advance for the saved classifier. Only the selected candidate was scored on test.

| Training seed | Previous augmented baseline | Gesture alignment with previous features | Gesture alignment with hand geometry |
|---|---:|---:|---:|
| 42 | 92/116 | 103/116 | 110/116 |
| 43 | 96/116 | 99/116 | 112/116 |
| 44 | 103/116 | 106/116 | 109/116 |

The saved model scored 282/282 on training, **110/116 (94.8%) on validation**, and **66/90 (73.3%) on the existing test set**, up from 60/90 (66.7%) on test. It corrected 15 test predictions and missed nine that the prior model got right. *Hello* improved from 0/4 to 4/4 on validation and from 2/3 to 3/3 on test. *Yesterday* also reached 4/4 on validation, but scored 0/3 on test. *Thursday*, *Tomorrow*, *Week* and *Minute* also scored 0/3 on test. The test has three clips per sign and has been used in earlier experiments. *Second* has no validation clips and scored 2/3 on test. Performance on new signers is still unknown. [Metrics and seed comparisons](phase2/1080p/wrist_retry/aligned_baseline/metrics.json) · [Test confusion matrix](phase2/1080p/wrist_retry/aligned_baseline/test_confusion.csv)

Run `python train_aligned_baseline.py` from the project root to reproduce the comparison using the existing wrist-retry cache and saved augmented baseline. For inference, pass a batch of raw 24 × 105 wrist-retry sequences through `classifier_inputs(raw, "geometry")` before calling the saved model. Use this same preprocessing on the training calibration sequences for Phase 3.

**Longer training on all 30 signs.** Each of the three geometry-model runs reproduced its original checkpoint, then continued to epoch 200 at the same learning rate with the same augmentation. The table gives correct predictions on the same 116 validation clips. As in the baseline experiment, the checkpoint selection criterion was minimum validation loss.

| Seed | Original checkpoint | Lowest validation loss over 200 epochs | At epoch 200 |
|---|---:|---:|---:|
| 42 | 110 at epoch 38 | 108 at epoch 106 | 103 |
| 43 | 112 at epoch 30 | 110 at epoch 101 | 101 |
| 44 | 109 at epoch 41 | 109 at epoch 41 | 104 |

Epoch 200 recognized fewer clips for every seed, even as training loss fell. The epoch-38 classifier remains the working baseline. The longer run fell below the validation accuracy required for another test evaluation. Reproduce with `python train_aligned_baseline.py --long-run 200`. [Learning curves](phase2/1080p/wrist_retry/aligned_baseline/epochs_200/learning_curves.png) · [Epoch history](phase2/1080p/wrist_retry/aligned_baseline/epochs_200/history.csv) · [Metrics](phase2/1080p/wrist_retry/aligned_baseline/epochs_200/metrics.json)

**Side-by-side error review.** The epoch-38 model misclassified all three *Tomorrow* test clips as *Today* and all three *Week* test clips as *Monday*. Each half-speed video shows a correctly recognized validation example, the test error, and a correctly recognized example of the predicted sign from the same test session. The videos show the original 24 samples before gesture alignment. Green marks detected hands, red rings mark missing hands at raised pose wrists, and yellow marks extra detections from a diagnostic retry. A raised wrist is above a line 0.6 shoulder widths below the shoulder midpoint.

* [Tomorrow and Today](phase2/1080p/wrist_retry/aligned_baseline/pair_review/tomorrow_today.mp4) — The detector found the raised hand in 3/25 test samples for *Tomorrow*, compared with 21/25 on validation. One test clip lost the hand for all eight raised samples. The right wrist moved farther horizontally in the three *Tomorrow* test clips than in *Today*. The training ranges overlap.
* [Week and Monday](phase2/1080p/wrist_retry/aligned_baseline/pair_review/week_monday.mp4) — When both wrists were raised, the detector found both hands in 6/30 test frames for *Week* and 20/25 for *Monday*. As the hands came together in *Week*, the finger landmarks often disappeared. The pose wrists still showed a difference. Across the three test clips the median vertical gap per clip was 0.03–0.06 shoulder widths for *Week* and 0.46–0.63 for *Monday*. The two signs also had separate gap ranges in training and validation.

Retrying missing raised hands at ±90° added three detections for *Tomorrow* and one for *Week*. The frozen model repeated all six errors. A follow-up experiment could emphasize relative wrist height and motion during simulated hand-detection gaps across all 30 classes. These clips informed the diagnosis, so a fresh recording session is needed for an independent estimate of the gain. Reproduce with `.\.venv\Scripts\python.exe review_sign_pairs.py`. [Measurements and predictions](phase2/1080p/wrist_retry/aligned_baseline/pair_review/findings.json)

**Training with missing hand landmarks.** A second 30-sign classifier uses separate temporal convolutions for pose and hand features. The pose branch includes wrist separation, forearm position and wrist movement relative to the clip mean. During training, each clip has a 50% chance of losing one hand for 4–12 consecutive aligned samples. In 40% of those cases, both hands drop out together. The model has 60,670 parameters. Reproduce with `python train_hand_gaps.py`. For inference, `train_hand_gaps.classifier_inputs(raw)` converts the original 24 × 105 wrist-retry sequences to 24 × 130 inputs. [Training script](train_hand_gaps.py) · [Saved classifier](phase2/1080p/wrist_retry/hand_gaps/sign_landmarks.keras)

Validation loss selected each checkpoint using the original validation clips. A separate stress test removed both hands at aligned samples 9–16 and retained pose. Each score is out of 116 clips across 29 classes.

| Seed | Baseline | Two branches | Baseline with simulated gaps | Two branches with simulated gaps |
|---|---:|---:|---:|---:|
| 42 | 110 | 108 | 70 | 105 |
| 43 | 112 | 107 | 58 | 95 |
| 44 | 109 | 112 | 71 | 102 |

The prespecified seed-42 model at epoch 69 scored 282/282 on training and **72/90 (80.0%)** on the existing test set, correcting 11 errors and losing five correct predictions relative to the baseline. *Tomorrow* improved from 0/3 to 1/3 and *Yesterday* from 0/3 to 2/3. *Week*, *Thursday*, *Saturday* and *Minute* scored 0/3. *Saturday* and *Night* each lost two correct predictions. The new model handled simulated gaps better across all three seeds. Regular validation favored the aligned baseline on two seeds. These test clips informed the feature design, so evaluating both models on fresh recordings remains necessary to measure generalization. [Paired results](phase2/1080p/wrist_retry/hand_gaps/metrics.json) · [Test confusion matrix](phase2/1080p/wrist_retry/hand_gaps/test_confusion.csv)

**Resolution check with the 24-frame classifier.** The saved two-branch model trained on original-resolution landmarks recognized 80/116 validation clips (69.0%) from the 320×180 transcodes and 108/116 (93.1%) from the 1080p originals. Both comparisons used full-frame detection and the same classifier weights. Both hands appeared in 1,469/2,784 and 2,027/2,784 sampled frames respectively. The wrist retry on originals raised that count to 2,300/2,784 and yielded 108/116 correct predictions. This check includes both resizing and recompression. The smaller videos supply the timeline for sampling. Training reads the cached landmark sequences, so original video resolution affects offline extraction and the detector's input at inference.

**48 samples with hand depth.** The current phone prototype candidate samples 48 RGB frames across the same 2.76 seconds, about 58.7 ms apart. It uses the 1080p originals and the same wrist retries. Short clips repeat endpoint frames. The median clip contributes 40 distinct source frames. Each hand contributes 21 estimated depth values from MediaPipe world landmarks, measured relative to the wrist and divided by the 3D wrist-to-middle-knuckle distance. The 2D positions keep the existing normalization. Training uses the same split, class weighting and two-branch network with pooling adjusted to keep four temporal bins.

| Seed | 24 samples, 2D | 48 samples, 2D | 48 samples with depth | 48 with depth and simulated gaps |
|---|---:|---:|---:|---:|
| 42 | 108/116 | 113/116 | 116/116 | 112/116 |
| 43 | 107/116 | 114/116 | 113/116 | 115/116 |
| 44 | 112/116 | 112/116 | 111/116 | 108/116 |

The 48-sample variants tied at a median 113/116 on regular validation, which covers 29 signs. The depth model handled simulated gaps better for every seed. Only the seed-42 depth model went through the full test comparison. Validation loss selected epoch 56. It scored **83/90 (92.2%)** across 30 signs, up from 72/90. It corrected 14 predictions and lost three. *Thursday* reached 2/3, *Saturday* 1/3, *Week* 3/3 and *Minute* 3/3. Each had previously scored 0/3. The test recordings influenced prior experiments and feature choices. Performance on fresh sessions remains unverified. [Model](phase2/1080p/wrist_retry/dense_depth/sign_landmarks.keras) · [Metrics](phase2/1080p/wrist_retry/dense_depth/metrics.json) · [Test errors](phase2/1080p/wrist_retry/dense_depth/test_confusion.csv)

Reproduce with the original videos, existing landmark detectors and 24-sample hand-gap model. For export and live inference use `train_hand_gaps.classifier_inputs` on batches of raw 48 × 147 sequences to obtain 48 × 172 inputs. The saved classifier has 66,718 parameters.

```powershell
.\.venv\Scripts\python.exe extract_landmarks.py --originals --wrist-retry --dense-depth --workers 4
python train_hand_gaps.py --dense-depth
```

### Phase 3 — TinyML Quantization & `.tflite` Export

- [x] Converted the 48-frame depth model to Float32, Float16 weights with Float32 input and output, and full INT8. Calibrated INT8 using all 282 training clips across all 30 signs. [Integer quantization](https://ai.google.dev/edge/litert/conversion/tensorflow/quantization/post_training_integer_quant) · [Float16 quantization](https://ai.google.dev/edge/litert/conversion/tensorflow/quantization/post_training_float16_quant)
- [x] Compared file sizes, predictions, and CPU latency for one 48 × 172 window. [Benchmark report](phase3/benchmark.json)
- [x] Packaged the [INT8 classifier](phase3/package/sign_model.tflite), [30 ordered labels](phase3/package/labels.txt), [preprocessing and quantization settings](phase3/package/preprocessing.json), and both MediaPipe detector models under `phase3/package/` (13.05 MiB total).

| Classifier | Size | Median | 95th percentile | Validation | Test |
|---|---:|---:|---:|---:|---:|
| [Float32](phase3/float32.tflite) | 267.8 KiB | 0.0501 ms | 0.0787 ms | 116/116 | 83/90 |
| [Float16 weights](phase3/float16.tflite) | 139.6 KiB | 0.0483 ms | 0.0720 ms | 116/116 | 83/90 |
| [INT8](phase3/int8.tflite) | 80.8 KiB | 0.0132 ms | 0.0181 ms | 116/116 | 83/90 |

All three variants matched the Keras top prediction on all 488 clips. INT8 won the validation tie on file size. Its scores shifted by up to 0.0423 on test, so Phase 4 should set speech thresholds using the packaged model. The local Windows CPU benchmark timed 1,160 single-threaded interpreter calls per variant after 50 warm-ups. Camera capture, landmark extraction, preprocessing, input copies and speech are outside these timings. Phone latency still needs measurement.

The package reproduced the cached landmarks and correctly classified original test recordings for *Hello*, *Week* and *Minute*. Run `python export_tflite.py` from the project root to rebuild the package and repeat the benchmark. [Exporter](export_tflite.py)

### Phase 4 — Live PC Webcam + Speech Prototype *(Pre-Phone Validation)*

- [x] Implemented a [webcam and video demo](webcam_demo.py) with the packaged INT8 model and both detectors. The model receives 48 samples over a trailing 2.76-second window. Only the webcam preview is mirrored.
- [x] Connected offline Windows speech. The prototype checks for a visible signing hand, two matching predictions at 70% or higher and a 150 ms return to the user's resting position. A steady hold with at least 90% confidence for 1.35 seconds can also trigger speech once. Losing pose or a camera gap of at least 450 ms clears the pending prediction.
- [x] Compared speech settings using [cached landmark replay](evaluate_webcam.py) and tested original video from two recording backgrounds. The replay tests use the clip timestamps reconstructed from the sample interval. [Results](phase4/replay.json)
- [ ] Validate live signing, conversational pauses and natural idle movements with a person in front of the webcam. Measure wrong words, missed signs and repeated words in that setting.

Run from the project root in PowerShell. Press **T** in the preview to check the default Windows speech output. Start with hands resting, wait for **Ready to sign**, perform one sign and return to rest. The preview shows tracking guidance and the last accepted word. Press **Q** or **Esc** to stop. Use `--mute` for captions only and `--portrait` to test a centered 9:16 crop.

```powershell
.\.venv\Scripts\python.exe webcam_demo.py
.\.venv\Scripts\python.exe webcam_demo.py --video "Greetings_1of2\Greetings\48. Hello\MVI_9954.MOV" --mute
.\.venv\Scripts\python.exe evaluate_webcam.py
```

**Camera and speech checks.** The first 15-second webcam run averaged 1.1 fps and accepted zero signs. A second muted check with synchronous capture measured 12.1 fps at 1280 × 720 and 12.2 fps at 640 × 360 including detection. At 720p the median capture took 1.2 ms and landmark detection took 77.4 ms. The demo now requests 720p MJPEG and uses that synchronous capture path. At this speed the 48-sample grid reuses some observations. End-to-end recording tests generated one spoken label each for *Hello*, *Week* and *Minute* at 720p, *Week* at 1080p, and *Hello* and *Week* in portrait. Speech was verified through temporary WAV output.

**Speech timing.** With seven extra samples of rest at each clip end, 115 of 116 validation clips produced the correct word and one was silent. Without the added rest, one extra event occurred and some outputs crossed clip boundaries. Replaying the first and last five samples of each validation clip produced zero utterances in 68 seconds. These clip edges are an idle proxy. Live false utterances per minute remain unmeasured.

**Weekday and skipped speech review.** Early guesses flashed weekdays during 14 validation clips of other signs. The preview now shows accepted words only. Left-only gestures are mirrored into the right-hand convention of the single-hand training examples. The stream adjusts for higher resting wrists and shortens stationary portions before resampling. With a simulated one-second hold, 111/116 validation clips were correct and five were silent, compared with 64 correct, 14 wrong and 38 silent previously. Four-second holds still produced 12 wrong words, including four weekday substitutions. Simulated limited wrist lowering produced 113 correct and three silent results. Removing both hand tracks produced zero utterances. These simulations still need confirmation with live users.

**Morning, Night and Evening.** For standalone *Morning* and *Night*, return the hand to rest to finish. The demo checks when the raised wrist peaks and whether it moves up or down during the stroke. A clear conflict with the model can suppress speech or select the other sign if it also has model support. For *Evening*, a sideways sweep allows the demo to retain a stable prediction for up to 350 ms as the hand comes down. The three standalone signs were correct on all 21 cached validation and test clips with added rest. At 720p and about 12 fps without extra rest, *Morning* scored 7/7, *Night* 5/7 and *Evening* 6/7 (previously 5/7). The remaining three clips ended without speech. The reported live swap did not occur naturally in these replays. The separate greeting classes still need their own checks.

**Unexpected exits.** The webcam command above runs without a time limit by default. The demo retries dropped frames, attempts to reopen an unavailable camera and logs exit reasons or Python exceptions to `phase4/webcam.log`. The log does not record camera frames or recognized words. Run `.\.venv\Scripts\python.exe -m unittest test_webcam_demo` to check camera retries and gesture handling without opening the webcam.

**Yesterday and Saturday.** The [live verifier](yesterday_verifier.py) uses fingertip depth, index-finger position and wrist motion from the current gesture. It requires at least four distinct raised-hand observations before accepting *Saturday*. When the hand shape conflicts with *Saturday*, it can withhold speech. Switching to *Yesterday* also requires support from the main model. The verifier can reinforce *Yesterday* in close calls with *Thursday*. The displayed score combines these signals and is not a calibrated probability. Retrain with `.\.venv\Scripts\python.exe yesterday_verifier.py` after rebuilding the dense landmark cache. The [weights](phase4/yesterday_verifier.json) use 281 eligible training clips, including seven *Yesterday* examples. The phone implementation will need this check separately from the Phase 3 model.

On the 90 cached test clips across all 30 classes, the updated speech rules accepted 76 correct words, spoke five wrong labels and skipped nine clips, with zero extra events. Previously there were 73 correct, five wrong and 12 silent. All three *Yesterday* clips now produced the right word. Two of three *Saturday* clips still produced *Sunday*. These are development replays on existing recordings reviewed during debugging. Phase 3 measured the classifier's top prediction on a centered window for every clip.

The reported *Yesterday* to *Saturday* speech error did not occur naturally on the saved clips. Injecting 80% *Saturday* and 20% *Yesterday* on the seven validation and test examples of *Yesterday* gave five corrections and two silent results. At 99% and 1%, all seven were silent. All seven genuine *Saturday* examples retained *Saturday* under both injected settings. In a separate 720p replay of the original videos at about 12 fps without added rest at the end, *Yesterday* improved from three to four correct out of seven, with three silent. *Saturday* remained at four correct, two silent and one *Sunday*. Live verification with the reporting signer is pending.

### Phase 5 — Phone Camera App & On-Device Audio
- [x] Chose native **Android (Java, `compileSdk 35`, `minSdk 26`)** with **CameraX `1.4.2`**, **MediaPipe Tasks Vision `0.10.35`**, and **LiteRT `1.4.0`** (`android/app/build.gradle`), syncing `phase3/package/` and `phase4/yesterday_verifier.json` into app assets via Gradle task `modelAssets`.
- [x] Implemented identical frame preprocessing, wrist-crop retry, gesture alignment, branch encoding, INT8 quantization, and `SignStream`/`Checks` gating across [Landmarks](android/app/src/main/java/in/signvoice/mobile/Landmarks.java), [Features](android/app/src/main/java/in/signvoice/mobile/Features.java), [Classifier](android/app/src/main/java/in/signvoice/mobile/Classifier.java), [Checks](android/app/src/main/java/in/signvoice/mobile/Checks.java), and [SignStream](android/app/src/main/java/in/signvoice/mobile/SignStream.java). `Classifier` verifies `preprocessing.json` SHA-256 asset digests and span settings, and `Landmarks` recycles temporary bitmaps per frame.
- [x] Connected stabilized sign predictions and replay/mute/camera-flip UI to Android's offline `TextToSpeech` engine in [MainActivity](android/app/src/main/java/in/signvoice/mobile/MainActivity.java), filtering for installed non-network English voices.
- [x] Built the debug APK (`61.1 MiB`, covering `arm64-v8a`, `armeabi-v7a`, and `x86_64`) and verified parity: [verify_features.py](android/verify_features.py) confirmed `0` of `4,028,928` input bytes differ across all `488` clips (`0` winner flips), and [SignPipelineTest](android/app/src/test/java/in/signvoice/mobile/SignPipelineTest.java) passed `6/6` JUnit tests (`test_webcam_demo` also passed `4/4`). [Debug APK](android/app/build/outputs/apk/debug/app-debug.apk)
- [ ] Field-test on a physical phone in different lighting and rooms (install via `.\.android-tools\sdk\platform-tools\adb.exe install -r android\app\build\outputs\apk\debug\app-debug.apk`); if specific signs fail due to domain shift, record `10`–`20` phone-camera clips per weak class and fine-tune.

Reproduce the Android parity check and debug APK build from the project root in PowerShell:

```powershell
$env:JAVA_HOME = "$PWD\.android-tools\jdk-17.0.21.1+2"
$env:ANDROID_HOME = "$PWD\.android-tools\sdk"
$env:ANDROID_SDK_ROOT = "$PWD\.android-tools\sdk"
$env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
.\.venv\Scripts\python.exe android\verify_features.py
Push-Location android; ..\.android-tools\gradle-8.10.2\bin\gradle.bat --offline --no-daemon assembleDebug; Pop-Location
```

### Housekeeping *(Optional)*
- [ ] Keep a recoverable copy of the original recording folders. The split generator uses their timestamps and the 1080p extractor reads their pixels.
