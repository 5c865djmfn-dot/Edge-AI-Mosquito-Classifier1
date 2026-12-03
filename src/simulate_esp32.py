"""Simulate the INMP441 digital sample stream with real WAVs on Windows."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import tensorflow as tf

from train_mosquito import CLASSES, log_mel, read_manifest


def microphone_words(path):
    rate, raw = wavfile.read(path)
    start = max(0, (len(raw) - rate) // 2)
    raw = raw[start:start + rate]
    audio = raw.astype(np.float32)
    if raw.dtype.kind == "u":
        midpoint = (np.iinfo(raw.dtype).max + 1) / 2
        audio = (audio - midpoint) / midpoint
    elif raw.dtype.kind == "i":
        audio /= abs(np.iinfo(raw.dtype).min)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    divisor = math.gcd(rate, 16000)
    audio = resample_poly(audio, 16000 // divisor, rate // divisor)[:16000]
    audio = np.pad(audio, (0, 16000 - len(audio)))
    pcm = np.clip(np.rint(audio * 8388608), -8388608, 8388607).astype("<i4")
    return pcm << 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--all-test", action="store_true")
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    run = package / "results/experiment/4000hz"
    model = run / "mosquito_int8.tflite"
    runner = package / "firmware/esp32_demo/host_simulator.exe"
    manifest = args.root / "results/dataset_split.csv"
    rows, _ = read_manifest(args.root, manifest, "path", "label", "split")
    selected = rows["test"] if args.all_test else [
        next(row for row in rows["test"] if row[1] == label) for label in CLASSES.values()
    ]
    i = tf.lite.Interpreter(model_path=str(model), num_threads=1)
    i.allocate_tensors()
    input_info, = i.get_input_details()
    output_info, = i.get_output_details()
    shape = tuple(input_info["shape"])
    scale, zero = input_info["quantization"]
    output_scale, output_zero = output_info["quantization"]
    config = json.loads((run / "metrics.json").read_text())["preprocessing"]
    matrix = tf.signal.linear_to_mel_weight_matrix(
        32, 65, 4000, config["mel_low_hz"], config["mel_high_hz"]
    ).numpy()
    window = tf.signal.hann_window(128, periodic=True).numpy()
    names = {value: key for key, value in CLASSES.items()}
    counts = np.zeros((2, 2), dtype=int)
    direct_agreement = 0
    examples = []
    for position, (path, actual) in enumerate(selected, 1):
        pcm = microphone_words(path)
        data = struct.pack("<fi", scale, zero) + pcm.tobytes()
        raw = subprocess.run([str(runner)], input=data, capture_output=True, check=True).stdout
        simulated = np.frombuffer(raw, dtype=np.int8).reshape(shape)
        i.set_tensor(input_info["index"], simulated)
        i.invoke()
        q = int(i.get_tensor(output_info["index"])[0, 0])
        score = (q - output_zero) * output_scale
        predicted = int(score >= 0.5)
        counts[actual, predicted] += 1
        direct = (log_mel(path, matrix, window, 4000) - config["train_mean"]) / config["train_std"]
        direct = np.clip(np.rint(direct / scale + zero), -128, 127).astype(np.int8)[None]
        i.set_tensor(input_info["index"], direct)
        i.invoke()
        direct_q = int(i.get_tensor(output_info["index"])[0, 0])
        direct_agreement += predicted == int((direct_q - output_zero) * output_scale >= 0.5)
        if position <= 2:
            examples.append({"file": path.name, "actual": names[actual],
                             "prediction": names[predicted], "score": score, "int8": q})
            print(examples[-1], flush=True)
        if position % 200 == 0:
            print(f"Simulated {position}/{len(selected)} clips", flush=True)
    summary = {
        "runtime": "Windows native firmware DSP + TensorFlow Lite INT8",
        "input": "WAV replay as 16 kHz INMP441-style 24-bit words",
        "model_sha256": sha256(model.read_bytes()).hexdigest(),
        "test_count": len(selected),
        "accuracy": int(counts.trace()) / len(selected),
        "confusion_matrix": counts.tolist(),
        "agreement_with_direct_wav_pipeline": direct_agreement / len(selected),
        "first_examples": examples,
    }
    output = json.dumps(summary, indent=2)
    print(output)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
