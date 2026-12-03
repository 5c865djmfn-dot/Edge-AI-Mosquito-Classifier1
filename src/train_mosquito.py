"""Train and verify the 8 kHz Mosquito vs Background baseline."""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly


RATE = 8000
FRAME = 256
HOP = 128
MELS = 32
LOW_HZ = 100
HIGH_HZ = 3500
LOG_FLOOR = 1e-6
SEED = 42
CLASSES = {"background": 0, "mosquito": 1}
SPLITS = ("train", "val", "test")
SHAPE = (1 + (RATE - FRAME) // HOP, MELS, 1)


def read_manifest(root, manifest, path_col, label_col, split_col):
    rows = defaultdict(list)
    seen_paths = set()
    source_splits = defaultdict(set)
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        dialect = csv.Sniffer().sniff(handle.readline(), delimiters=",;\t")
        handle.seek(0)
        reader = csv.DictReader(handle, dialect=dialect)
        required = {path_col, label_col, split_col}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected columns {sorted(required)}, got {reader.fieldnames}")
        for line, row in enumerate(reader, 2):
            label = row[label_col].strip().lower()
            split = row[split_col].strip().lower()
            split = {"validation": "val", "valid": "val"}.get(split, split)
            if label not in CLASSES or split not in SPLITS:
                raise ValueError(f"Line {line}: unknown label/split {label!r}/{split!r}")
            path = (root / row[path_col].strip()).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Line {line}: {path}")
            if path in seen_paths:
                raise ValueError(f"Line {line}: repeated audio path {path}")
            seen_paths.add(path)
            source = (row.get("source_name") or "").strip().casefold()
            if source:
                source_splits[source].add(split)
            rows[split].append((path, CLASSES[label]))
    overlap = sorted(source for source, splits in source_splits.items() if len(splits) > 1)
    if overlap:
        raise ValueError(f"source_name appears across splits: {overlap[:10]}")
    for split in SPLITS:
        counts = np.bincount([label for _, label in rows[split]], minlength=2)
        if not np.all(counts):
            raise ValueError(f"{split} needs both classes, found {counts.tolist()}")
        print(f"{split}: {counts.sum()} (background={counts[0]}, mosquito={counts[1]})")
    return rows, {split: sum(split in group for group in source_splits.values()) for split in SPLITS}


def log_mel(path, mel_matrix, window, rate=RATE):
    sample_rate, raw = wavfile.read(path)
    if sample_rate <= 0 or not raw.size:
        raise ValueError("Invalid or empty WAV")
    start = max(0, (len(raw) - sample_rate) // 2)
    raw = raw[start:start + sample_rate]
    samples = raw.astype(np.float32)
    if raw.dtype.kind == "u":
        midpoint = (np.iinfo(raw.dtype).max + 1) / 2
        samples = (samples - midpoint) / midpoint
    elif raw.dtype.kind == "i":
        samples /= abs(np.iinfo(raw.dtype).min)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite WAV samples")
    if sample_rate != rate:
        divisor = math.gcd(sample_rate, rate)
        samples = resample_poly(samples, rate // divisor, sample_rate // divisor)
    samples = np.pad(samples[:rate], (0, max(0, rate - len(samples))))
    frame = len(window)
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame)[::frame // 2]
    spectrum = np.fft.rfft(frames * window, axis=-1)
    power = (np.abs(spectrum) ** 2).astype(np.float32)
    return np.log(np.maximum(power @ mel_matrix, LOG_FLOOR))[..., None]


def features(rows, split, mel_matrix, window, rate):
    values = np.empty((len(rows), *SHAPE), dtype=np.float32)
    labels = np.empty(len(rows), dtype=np.int32)
    for index, (path, label) in enumerate(rows):
        try:
            values[index] = log_mel(path, mel_matrix, window, rate)
        except Exception as exc:
            raise ValueError(f"Failed to process {path}: {exc}") from exc
        labels[index] = label
        if (index + 1) % 1000 == 0 or index + 1 == len(rows):
            print(f"{split} log-mel: {index + 1}/{len(rows)}", flush=True)
    return values, labels


def metrics(labels, probabilities):
    predicted = probabilities >= 0.5
    tn, fp, fn, tp = map(int, np.bincount(2 * labels + predicted, minlength=4))
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def export_int8(model, train_x, train_y):
    rng = np.random.default_rng(SEED)
    calibration = []
    for label in CLASSES.values():
        indices = np.flatnonzero(train_y == label)
        calibration.extend(rng.choice(indices, min(128, len(indices)), replace=False))

    def representative_dataset():
        for index in calibration:
            yield [train_x[index:index + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def evaluate_int8(model_path, test_x):
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    interpreter.allocate_tensors()
    input_info, = interpreter.get_input_details()
    output_info, = interpreter.get_output_details()
    if tuple(input_info["shape"]) != (1, *SHAPE) or tuple(output_info["shape"]) != (1, 1):
        raise ValueError("Unexpected TFLite input or output shape")
    input_scale, input_zero = input_info["quantization"]
    output_scale, output_zero = output_info["quantization"]
    if input_info["dtype"] != np.int8 or output_info["dtype"] != np.int8:
        raise ValueError("TFLite input and output must both be INT8")
    if not (input_scale > 0 and output_scale > 0):
        raise ValueError("Invalid TFLite quantization scales")
    float_tensors = [
        tensor["name"] for tensor in interpreter.get_tensor_details()
        if np.issubdtype(tensor["dtype"], np.floating)
    ]
    if float_tensors:
        raise ValueError(f"Unexpected floating point tensors: {float_tensors}")
    scores = np.empty(len(test_x), dtype=np.float32)
    for index, sample in enumerate(test_x):
        quantized = np.clip(np.rint(sample / input_scale + input_zero), -128, 127)
        interpreter.set_tensor(input_info["index"], quantized.astype(np.int8)[None])
        interpreter.invoke()
        score = interpreter.get_tensor(output_info["index"])[0, 0]
        scores[index] = (int(score) - output_zero) * output_scale
    return scores, {
        "input": {"dtype": "int8", "shape": [1, *SHAPE],
                  "scale": input_scale, "zero_point": input_zero},
        "output": {"dtype": "int8", "shape": [1, 1],
                   "scale": output_scale, "zero_point": output_zero},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Root of relative WAV paths")
    parser.add_argument("--manifest", type=Path, default=Path("results/dataset_split.csv"))
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--path-col", default="path")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rate", type=int, default=RATE, choices=(2000, 4000, 8000))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.out.exists():
        parser.error("--out already exists; choose a new directory")
    manifest = args.root / args.manifest
    rows, source_counts = read_manifest(
        args.root, manifest, args.path_col, args.label_col, args.split_col
    )
    tf.keras.utils.set_random_seed(SEED)
    frame = FRAME * args.rate // RATE
    high_hz = HIGH_HZ * args.rate // RATE
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        MELS, frame // 2 + 1, args.rate, LOW_HZ, high_hz
    ).numpy()
    window = tf.signal.hann_window(frame, periodic=True).numpy()
    train_x, train_y = features(rows["train"], "train", mel_matrix, window, args.rate)
    val_x, val_y = features(rows["val"], "val", mel_matrix, window, args.rate)
    test_x, test_y = features(rows["test"], "test", mel_matrix, window, args.rate)
    mean = float(train_x.mean(dtype=np.float64))
    std = float(train_x.std(dtype=np.float64))
    if std <= 0:
        raise ValueError("Training features have zero variance")
    for split_x in (train_x, val_x, test_x):
        split_x -= mean
        split_x /= std

    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(SHAPE),
        layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(24, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    weights = {i: len(train_y) / (2 * int((train_y == i).sum())) for i in CLASSES.values()}
    history = model.fit(
        train_x, train_y, validation_data=(val_x, val_y), batch_size=64, epochs=args.epochs,
        class_weight=weights, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )],
    )
    args.out.mkdir(parents=True)
    model.save(args.out / "mosquito.keras")
    float_scores = model.predict(test_x, batch_size=64, verbose=0).ravel()
    tflite_path = args.out / "mosquito_int8.tflite"
    tflite_path.write_bytes(export_int8(model, train_x, train_y))
    int8_scores, tensor_specs = evaluate_int8(tflite_path, test_x)
    report = {
        "tensorflow": tf.__version__,
        "manifest": str(manifest.resolve()),
        "seed": SEED,
        "classes": CLASSES,
        "threshold": 0.5,
        "split_counts": {
            name: {label: sum(y == index for _, y in rows[name]) for label, index in CLASSES.items()}
            for name in SPLITS
        },
        "source_name_counts": source_counts,
        "epochs_run": len(history.epoch),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "history": history.history,
        "preprocessing": {
            "sample_rate_hz": args.rate, "clip_seconds": 1, "crop": "center", "zero_pad": "right",
            "frame_samples": frame, "hop_samples": frame // 2, "fft_samples": frame,
            "window": "periodic Hann", "spectrum": "squared magnitude",
            "mel_bins": MELS, "mel_low_hz": LOW_HZ, "mel_high_hz": high_hz,
            "log": "natural", "power_floor": LOG_FLOOR, "train_mean": mean, "train_std": std,
        },
        "test_count": len(test_y),
        "majority_class_accuracy": max(np.bincount(test_y)).item() / len(test_y),
        "float_test": metrics(test_y, float_scores),
        "int8_test": metrics(test_y, int8_scores),
        "int8_prediction_agreement": float(np.mean((float_scores >= 0.5) == (int8_scores >= 0.5))),
        "tflite_bytes": tflite_path.stat().st_size,
        "tflite_tensors": tensor_specs,
    }
    report_text = json.dumps(report, indent=2)
    (args.out / "metrics.json").write_text(report_text + "\n", encoding="utf-8")
    print(report_text)
    print(f"Verified on Windows with TFLite Interpreter: {tflite_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
