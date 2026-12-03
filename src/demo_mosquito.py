"""Run the exported INT8 model on WAVs and optionally export ESP32 test vectors."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from train_mosquito import CLASSES, log_mel, read_manifest


def c_array(name, values, data_type):
    values = list(values)
    lines = [
        "  " + ", ".join(map(str, values[start:start + 16])) + ","
        for start in range(0, len(values), 16)
    ]
    return f"alignas(16) constexpr {data_type} {name}[] = {{\n" + "\n".join(lines) + "\n};\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", nargs="*", type=Path)
    p.add_argument("--run", type=Path,
                   default=Path(__file__).resolve().parents[1] / "results/experiment/4000hz")
    p.add_argument("--root", type=Path, help="Dataset root for the built-in held-out demo")
    p.add_argument("--header", type=Path, help="Write ESP32 model and two test vectors")
    a = p.parse_args()
    if (not a.wav or a.header) and not a.root:
        p.error("--root is required for the held-out demo or --header")
    if a.header and a.wav:
        p.error("--header uses the two held-out examples; omit explicit WAV paths")
    model_path = a.run / "mosquito_int8.tflite"
    report = json.loads((a.run / "metrics.json").read_text(encoding="utf-8"))
    prep = report["preprocessing"]
    rate = prep["sample_rate_hz"]
    frame = prep["frame_samples"]
    matrix = tf.signal.linear_to_mel_weight_matrix(
        prep["mel_bins"], frame // 2 + 1, rate, prep["mel_low_hz"], prep["mel_high_hz"]
    ).numpy()
    window = tf.signal.hann_window(frame, periodic=True).numpy()
    interp = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    interp.allocate_tensors()
    input_info, = interp.get_input_details()
    output_info, = interp.get_output_details()
    in_scale, in_zero = input_info["quantization"]
    out_scale, out_zero = output_info["quantization"]
    samples = [(path, None) for path in a.wav]
    if not samples:
        rows, _ = read_manifest(a.root, a.root / "results/dataset_split.csv", "path", "label", "split")
        for label in CLASSES.values():
            samples.append(next(item for item in rows["test"] if item[1] == label))

    header = "#pragma once\n#include <cstdint>\n"
    header += c_array("kModel", model_path.read_bytes(), "uint8_t") if a.header else ""
    names = dict((value, key) for key, value in CLASSES.items())
    for path, actual in samples:
        feature = log_mel(path, matrix, window, rate)
        feature -= prep["train_mean"]
        feature /= prep["train_std"]
        quantized = np.clip(np.rint(feature / in_scale + in_zero), -128, 127).astype(np.int8)
        interp.set_tensor(input_info["index"], quantized[None])
        interp.invoke()
        q = int(interp.get_tensor(output_info["index"])[0, 0])
        score = (q - out_zero) * out_scale
        predicted = names[int(score >= report["threshold"])]
        truth = f" | actual={names[actual]}" if actual is not None else ""
        print(f"{path.name} | {predicted} | mosquito score={score:.4f} | INT8={q}{truth}")
        if a.header:
            stem = "k" + names[actual].title()
            header += c_array(stem, quantized.ravel(), "int8_t")
            header += f"constexpr int {stem}DesktopScore = {q};\n"
    if a.header:
        a.header.write_text(header, encoding="utf-8")


if __name__ == "__main__":
    main()
