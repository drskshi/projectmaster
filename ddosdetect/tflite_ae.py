"""Optional: Keras autoencoder exported to TensorFlow Lite (FP32 and INT8) for the Pi.

Needs TensorFlow (pip install -r requirements-tf.txt). The main pipeline does not
depend on it. Anomaly score = mean squared reconstruction error, as elsewhere.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def train_and_export(Xs_train, Xs_val, out_dir, hidden=8, epochs=100, seed=42, quantile=0.99):
    import tensorflow as tf  # imported here so the rest of the package works without it
    tf.keras.utils.set_random_seed(seed)
    d = Xs_train.shape[1]
    model = tf.keras.Sequential([
        tf.keras.layers.Input((d,)),
        tf.keras.layers.Dense(hidden, activation="relu"),
        tf.keras.layers.Dense(d),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(Xs_train, Xs_train, epochs=epochs, batch_size=256, verbose=0)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    result = {}
    for kind in ("fp32", "int8"):
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        if kind == "int8":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = lambda: ((Xs_train[i:i + 1].astype(np.float32),) for i in range(min(500, len(Xs_train))))
        blob = conv.convert()
        path = out / f"autoencoder_{kind}.tflite"
        path.write_bytes(blob)
        interp = tf.lite.Interpreter(model_path=str(path)); interp.allocate_tensors()
        inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]

        def score(X):
            res = []
            for row in X.astype(np.float32):
                interp.set_tensor(inp["index"], row[None, :]); interp.invoke()
                res.append(float(np.mean((interp.get_tensor(outp["index"])[0] - row) ** 2)))
            return np.array(res)
        val_scores = score(Xs_val)
        t0 = time.perf_counter(); score(Xs_val[:500]); ms = (time.perf_counter() - t0) / min(500, len(Xs_val)) * 1000
        result[kind] = {"path": str(path), "bytes": len(blob), "threshold": float(np.quantile(val_scores, quantile)),
                        "latency_ms_per_flow": ms}
    return result
