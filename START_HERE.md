# Getting started on Windows

The prebuilt Wokwi firmware can run without Python or the dataset. Follow the [Wokwi instructions](README.md#run-the-trained-firmware-in-wokwi) for that demonstration.

## Set up the Windows audio demo

1. Install 64-bit Python. The project was tested with Python 3.13.7 and TensorFlow 2.21.0.
2. Download the four HumBugDB ZIP archives and `neurips_2021_zenodo_0_0_1.csv`. Extract the WAV files into `data/raw/audio/` and put the metadata CSV in `data/raw/metadata/`. The [dataset manifest](results/dataset_split.csv) lists the expected WAV paths. [HumBugDB downloads](https://zenodo.org/records/4904800)
3. From the repository root, create the environment and run the demo:

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\simulate.ps1
```

Use `.\simulate.ps1 -AllTest` to evaluate the complete held-out split. Keep the raw archives, WAV files, and virtual environment local.

## Inspect audio or retrain

```powershell
& .\.venv\Scripts\python.exe .\src\inspect_audio.py --audio-dir data/raw/audio --output results/audio_inventory.csv
& .\.venv\Scripts\python.exe .\src\train_mosquito.py --root . --rate 4000 --out .\repeat-4khz
```

The training script accepts sample rates of 2000, 4000, or 8000 Hz. It reads the existing manifest and writes the Keras model, the INT8 TensorFlow Lite model, and the test metrics to the requested output directory.
