"""Train the NVIDIA end-to-end behavioral cloning model with current TensorFlow/Keras."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", str(__import__("pathlib").Path(__file__).resolve().parent / "logs" / "matplotlib"))
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from common import load_rows, preprocess

def build_model():
    model = keras.Sequential([
        keras.layers.Input((66, 200, 3)),
        keras.layers.Rescaling(1 / 127.5, offset=-1),
        keras.layers.Conv2D(24, 5, strides=2, activation="elu"),
        keras.layers.Conv2D(36, 5, strides=2, activation="elu"),
        keras.layers.Conv2D(48, 5, strides=2, activation="elu"),
        keras.layers.Conv2D(64, 3, activation="elu"),
        keras.layers.Conv2D(64, 3, activation="elu"),
        keras.layers.Dropout(0.5), keras.layers.Flatten(),
        keras.layers.Dense(100, activation="elu"),
        keras.layers.Dense(50, activation="elu"),
        keras.layers.Dense(10, activation="elu"),
        keras.layers.Dense(1),
    ], name="nvidia_behavioral_cloning")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss="mse", metrics=["mae"])
    return model

def split_rows(n, seed):
    # Split whole time blocks BEFORE augmentation; all three cameras stay together.
    rng = np.random.default_rng(seed)
    blocks = np.arange(math.ceil(n / 100))
    rng.shuffle(blocks)
    held = set(blocks[:max(1, round(len(blocks) * .15))].tolist())
    val = np.array([i for i in range(n) if i // 100 in held])
    train = np.array([i for i in range(n) if i // 100 not in held
                      and all((i + d) // 100 not in held for d in range(-5, 6))])
    return train, val

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/data/driving_log.csv")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--samples", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--output", default="models")
    p.add_argument("--resume", help="Continue training a saved .keras model")
    args = p.parse_args()
    keras.utils.set_random_seed(args.seed)
    cv2.setNumThreads(1)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.data)
    train, val = split_rows(len(rows), args.seed)
    cache = Path("data/camera-cache.npy")
    # Rebuild on every invocation so newly recorded data cannot reuse a stale cache.
    images = np.lib.format.open_memmap(cache, mode="w+", dtype="uint8", shape=(len(rows), 3, 66, 200, 3))
    for i, (paths, _) in enumerate(rows):
        for c, path in enumerate(paths):
            bgr = cv2.imread(str(path))
            if bgr is None: raise ValueError(f"Unreadable image {path}")
            images[i, c] = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if i % 1000 == 0: print(f"Prepared {i}/{len(rows)} rows", flush=True)
    images.flush()
    labels = np.array([r[1] for r in rows], dtype=np.float32)
    bins = np.minimum((np.abs(labels[train]) / .05).astype(int), 10)
    counts = np.bincount(bins, minlength=11)
    weights = 1 / np.sqrt(counts[bins]); weights /= weights.sum()
    rng = np.random.default_rng(args.seed)
    def batches():
        while True:
            idx = rng.choice(train, args.batch_size, p=weights)
            cams = rng.integers(0, 3, args.batch_size)
            x = np.array(images[idx, cams], dtype=np.float32)
            y = labels[idx] + np.array([0, .2, -.2], np.float32)[cams]
            flip = rng.random(args.batch_size) < .5
            x[flip] = x[flip, :, ::-1]; y[flip] *= -1
            # Brightness changes only luminance in YUV space.
            x[:, :, :, 0] *= rng.uniform(.75, 1.25, (args.batch_size, 1, 1))
            x = np.clip(x, 0, 255)
            yield x, y.astype(np.float32)
    sig = (tf.TensorSpec((args.batch_size, 66, 200, 3), tf.float32), tf.TensorSpec((args.batch_size,), tf.float32))
    ds = tf.data.Dataset.from_generator(batches, output_signature=sig)
    options = tf.data.Options(); options.threading.private_threadpool_size = 2
    ds = ds.with_options(options).prefetch(2)
    vx = np.array(images[val, 0], dtype=np.float32); vy = labels[val]
    vds = tf.data.Dataset.from_tensor_slices((vx, vy)).batch(args.batch_size).with_options(options)
    model = keras.models.load_model(args.resume) if args.resume else build_model()
    model.summary()
    split = {"source": str(Path(args.data).resolve()), "seed": args.seed, "train_rows": train.tolist(), "validation_rows": val.tolist(), "excluded_boundary_rows": len(rows)-len(train)-len(val)}
    (out / "split.json").write_text(json.dumps(split, indent=2))
    callbacks = [keras.callbacks.ModelCheckpoint(str(out / "model.keras"), save_best_only=True, monitor="val_loss"),
                 keras.callbacks.CSVLogger(str(out / "training.csv")),
                 keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=.5, min_lr=1e-6)]
    history = model.fit(ds, steps_per_epoch=math.ceil(args.samples / args.batch_size), epochs=args.epochs, shuffle=False,
                        validation_data=vds, callbacks=callbacks, verbose=2)
    best = keras.models.load_model(out / "model.keras", compile=False)
    predictions = best.predict(vx, batch_size=args.batch_size, verbose=0).reshape(-1)
    mse = float(np.mean((predictions-vy)**2))
    metrics = {"rows":len(rows), "train_rows":len(train), "validation_rows":len(val),
               "parameters":model.count_params(), "epochs_completed":len(history.history["loss"]),
               "validation_mse":mse, "validation_mae":float(np.mean(np.abs(predictions-vy))),
               "zero_steering_mse":float(np.mean(vy**2)),
               "mean_steering_mse":float(np.mean((vy-labels[train].mean())**2)),
               "simulator_lap_verified":False, "backend":"tensorflow", "devices":[str(d) for d in tf.config.list_physical_devices()]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(out / "validation_predictions.npz", labels=vy, predictions=predictions)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(history.history["loss"], label="training (augmented)")
    plt.plot(history.history["val_loss"], label="held-out center camera")
    plt.xlabel("Epoch"); plt.ylabel("Steering MSE"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "loss.png"); plt.close()
    print(json.dumps(metrics, indent=2), flush=True)

if __name__ == "__main__": main()
