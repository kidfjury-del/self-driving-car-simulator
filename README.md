# 🚗 Self-Driving Car Simulator: End-to-End Behavioral Cloning

[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Lap](https://img.shields.io/badge/lake%20track-full%20lap%2C%200%20interventions-brightgreen)](RESULTS.md)

**A convolutional neural network that drives a car around a track using nothing but camera pixels.** No lane detection, no hand-written rules: pixels in, steering angle out. It runs in real time on a CPU (~3.5 ms per frame) and completes a full lap of the Udacity lake track with **zero human interventions**.

<p align="center">
  <img src="docs/demo.gif" alt="Dashcam view of the AI driving the car around the lake track, with live speed and steering overlay" width="640">
  <br><em>The model's own camera view while it drives (2× speed). The overlay shows live speed and the steering angle the network predicts.</em>
</p>

## Highlights

| | |
| --- | --- |
| 🧠 **Model** | NVIDIA end-to-end CNN ([Bojarski et al., 2016](https://arxiv.org/abs/1604.07316)): 5 conv + 3 dense layers, 252,219 parameters |
| 📷 **Input** | Single 66×200 YUV camera frame (cropped sky/hood) |
| 🎮 **Output** | Steering angle; a separate proportional controller handles throttle (~9 mph, slowing for turns) |
| ⚡ **Inference** | ~3.5 ms median per frame on CPU |
| 🏁 **Result** | Full lake-track lap, all wheels on the road, no takeovers |
| 🔌 **Bridge** | Custom Socket.IO server that makes the 2017 Unity simulator work with Python 3.12 + modern Keras |

## Quick start (Windows)

```bat
git clone https://github.com/kidfjury-del/self-driving-car-simulator.git
cd self-driving-car-simulator
Setup.cmd     :: downloads the simulator + sample data, creates .venv, installs deps
Drive.cmd     :: starts the AI server and launches the simulator
```

In the simulator pick the **lake track** → **Autonomous Mode** and watch it drive. The trained model (`models/model.keras`) is included, so no training is needed. Run `Train.cmd` to train your own.

## How it works

1. **Collect:** the simulator records three dashcam images (left/center/right) plus the steering angle at every moment of human driving.
2. **Train:** the CNN learns to predict steering from a single image. Side cameras get a ±0.2 steering correction so the car learns *recovery*, and images are randomly flipped and brightness-shifted. Straight-road frames are down-sampled so the model doesn't just learn to "go straight".
3. **Drive:** in Autonomous Mode the simulator streams frames to a local Python server, the network predicts steering in a few milliseconds, and the server sends steering + throttle back.

![Training loss](models/loss.png)

Validation uses held-out *time blocks* (not random frames) with buffers at the boundaries, so neighboring near-duplicate frames can't leak between train and validation. See [RESULTS.md](RESULTS.md) for the numbers, including the honest note that the model overfits after epoch 1 and the best checkpoint is kept.

## Driving in detail

Double-click **Drive.cmd**. In the simulator select the **first/lake track** and
**Autonomous Mode**. If the Unity configuration dialog appears, choose a windowed
960 x 600 display and press Play. Keep the simulator focused while driving: this
old Unity build can pause when it loses focus. The Python console should print
`Simulator connected`, then speed and steering every five seconds.

The network selects steering; a separate proportional speed controller targets
9 mph in the launcher, slowing for turns. Use `Drive.cmd --speed 7` for a slower test. Press
Ctrl+C in the Python console to stop the server; close the simulator when finished.
All communication binds to `127.0.0.1:4567`; no account or cloud inference is used.
`http://127.0.0.1:4567/health` reports model and frame count while running.

## Training and recording

Run **Train.cmd** to train again (10 epochs, 20,000 augmented samples per epoch).
It writes the best held-out model to `models/model.keras`, epoch losses to
`models/training.csv`, evaluation to `models/metrics.json`, split indices to
`models/split.json`, and a loss graph to `models/loss.png`.

To add your own human demonstrations: run **Simulator.cmd**, choose Training,
press Record, and save to a new folder inside `data`. Drive smooth laps and record
gentle recoveries from each edge back to the center. Keep the CSV and IMG folder
together. Train with your own log, for example:

```powershell
.\.venv\Scripts\python.exe model.py --data data\my-driving\driving_log.csv --epochs 10
```

Close the driving server before retraining. A later training run replaces the
default model and metrics; copy `models` first to preserve a previous experiment.
Use `--output models/my-run` for separate experiments, and pass the chosen model
to `drive.py`. `--resume models/model.keras` continues training a saved model.

## Model and preprocessing

Raw RGB frames are cropped at rows 60:-25, resized to 200 x 66, converted to YUV,
and normalized by the model to [-1,1]. `common.preprocess` is shared by training
and driving, preventing a color/crop mismatch. Five convolutions use 24/36/48/64/64
filters, 5/5/5/3/3 kernels, and 2/2/2/1/1 strides. Dropout is 0.5; hidden dense
layers have 100/50/10 units, followed by one steering output (252,219 parameters).
Optimization uses Adam at 0.0001 and mean squared error.

The validation set contains approximately 15% of 100-row time blocks, with a
five-row buffer at boundaries. All cameras from a row remain in the same split;
validation uses unaugmented center images. This reduces immediate-neighbor
leakage, but repeated laps can still contain similar views. It is not a test of
generalization to another track. Training samples all cameras, correcting left
steering by +0.2 and right by -0.2. It flips images with steering sign reversal,
changes brightness, and reduces straight-driving dominance by sampling steering
bins with inverse square-root frequency.

## Verification and limitations

Validation MSE and MAE, plus zero-steering and mean-steering baselines, are recorded
after training. A low validation loss alone does not establish autonomous driving.
The real acceptance test is a visually observed complete lake-track lap with all
wheels on the road and no intervention. The stock telemetry has no position,
lap-counter or off-road field, so the server does not claim to detect those.
Run videos (`logs/run-*/camera-000.mp4`, `camera-001.mp4`, ... one file per minute) use fixed 20 fps and may play faster or slower
than real time; `telemetry.csv` stores actual elapsed times. To compute the NVIDIA-style
autonomy score after manually counting takeovers: `(1 - 6*takeovers/lap_seconds)*100`.
Record recoveries and retrain when the model leaves the road.

Modern TensorFlow on native Windows runs on CPU. This setup deliberately uses
current Keras rather than the incompatible original 2017 training scripts.
A GPU is used only for rendering the simulator; CUDA training is not configured.

## Reinstall and sources

Python 3.12 is used in `.venv`; **Setup.cmd** downloads and extracts the official
simulator and sample data, installs dependencies, and saves exact package versions.
Downloaded ZIPs stay in `downloads`. `reference/downloads.json` records URLs and
SHA-256 hashes (local integrity records, not publisher-signed checksums).

- Simulator: https://github.com/udacity/self-driving-car-sim (MIT; archived)
- Project/protocol: https://github.com/udacity/CarND-Behavioral-Cloning-P3 (MIT)
- Model reference: https://github.com/naokishibuya/car-behavioral-cloning (MIT)
- NVIDIA paper: https://arxiv.org/abs/1604.07316
- Current Keras: https://keras.io/getting_started/intro_to_keras_for_engineers/
- TensorFlow Windows support: https://www.tensorflow.org/install/pip
- Alternative if needed: https://docs.donkeycar.com/guide/deep_learning/simulator/

The local model and driving implementation are new code inspired by those sources.
Upstream copyright/license notices are saved in `reference/*LICENSE.txt`.

The bridge retains Socket.IO 4 / Engine.IO 3 because the 2017 Unity client uses
that protocol. `CurrentPythonManager` replaces its obsolete coroutine wait with
direct awaited delivery, making it work on Python 3.12 without editing packages.
The simulator scene files advertise `EIO=4` despite the frozen client's legacy
handshake. A local request adapter accepts that URL too; verification exercises
both URL versions using the legacy wire format. This is not a general-purpose
Engine.IO 4 server.
