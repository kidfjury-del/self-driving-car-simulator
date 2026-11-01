# Training and local setup results

The project runs against the original Udacity Term 1 Windows
simulator and public Udacity sample driving data. Python 3.12, TensorFlow 2.20
and Keras 3 run locally inside `.venv`. No cloud training service was used.

- Data: 8,036 driving moments / 24,108 camera images.
- Training: 6,731 rows; validation: 1,200; boundary buffer: 105 rows.
- Network: 252,219 parameters, five convolutions and 100/50/10 hidden dense units.
- Full experiment: 10 epochs, 20,032 augmented samples each (313 batches of 64).
- Best validation MSE: **0.0168772**; MAE: **0.100422**.
- Zero-steering baseline MSE: 0.0183670, so MSE improved about **8.1%**.
- Validation prediction/label correlation: 0.5175.
- The best checkpoint was epoch 1. Later training reduced training loss while
  increasing validation loss, showing overfitting. The best checkpoint is retained.

The first early-stopped experiment is preserved in `models/early-stopped-run`.
The complete experiment is in `models/full-run`; its best checkpoint and reports
are also copied to `models` for the default launcher.

Verified: dependency consistency, time-block split isolation and boundary buffer,
byte-identical preprocessing of a JPEG and its training cache, correct model
parameter count and finite inference, and a real loopback Engine.IO 3 connection
carrying a camera image through the network to steering/throttle. Decimal-comma
speed input was included in that protocol check. Both the legacy `EIO=3` URL and
the actual simulator scene's `EIO=4` URL are accepted through the compatibility
adapter. Logs are in `logs`; `final-verification-v2.log` contains the final checks.

The driving server runs on `127.0.0.1:4567` with a 9 mph target. The synthetic
protocol probe is distinct from live simulator driving; a successful connection
test does not establish that the car can finish a lap.

## Live driving confirmation

On 25 October 2026 the car drove on the road after selecting the lake
track / Autonomous Mode. The server subsequently logged
thousands of live camera frames at approximately 9 mph, with steering inference
typically taking 3–5 ms. These are real simulator frames after the two protocol
probe frames. The live run is recorded in `logs/run-20261025-170351`, with console
output in `logs/driving-live-v2.log`. This confirms autonomous model execution
in the local simulator.

## Full lap result

**PASS: a full lake-track lap with zero interventions** on 25 October 2026.
The car passed its starting point while staying on the road without manual
help, at the 9 mph target. Verification is visual observation, supported by
live telemetry (the stock simulator has no lap counter or off-road signal).
Exact lap duration was not measured.

The confirmation, model SHA-256, and a telemetry snapshot are saved in
`logs/run-20261025-170351/lap-verification.json`.

If future runs leave the road, record additional human recovery examples and
retrain. This result applies to the tested lake track and local setup.
