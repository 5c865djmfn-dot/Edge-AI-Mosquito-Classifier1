# Edge-AI Mosquito Call Classifier

A compact acoustic classifier distinguishes mosquito flight sounds from background audio. The project includes trained TensorFlow Lite models, a Windows simulation of the INMP441 digital input, and ESP32 firmware verified in Wokwi.

## Results

The **4 kHz INT8 model achieved 91.53% accuracy** on 1,357 held-out HumBugDB clips. It correctly classified 975 of 1,062 mosquito clips and produced 28 false positives on 295 background clips.

| Sample rate | Float32 accuracy | INT8 accuracy | INT8 mosquito F1 |
|---|---:|---:|---:|
| 8 kHz | 90.13% | 90.35% | 93.58% |
| **4 kHz** | **91.53%** | **91.53%** | **94.43%** |
| 2 kHz | 88.73% | 88.73% | 92.56% |

Each INT8 model is 10,416 bytes. At 4 kHz, the audio pipeline processes half as many samples per second as at 8 kHz. These results apply to the held-out clips in the published manifest.

## How it works

The [dataset manifest](results/dataset_split.csv) contains 8,695 clips: 6,058 training, 1,280 validation, and 1,357 test. Source recording names do not overlap between splits. Each model uses one second from the center of a WAV and represents it as 61 time frames across 32 mel bands. The frontend uses a 32 ms Hann window and a 16 ms hop.

A CNN with three convolutional layers predicts a mosquito score. At a score of 0.5 or higher, the output is Mosquito. Training data supplies the normalization statistics and INT8 calibration samples. Validation loss selects the checkpoint, and held-out clips measure its performance.

## Run the Windows simulation

Follow [Getting started](START_HERE.md) to set up Python and audio data. From the repository root in PowerShell:

```powershell
.\simulate.ps1
.\simulate.ps1 -AllTest
.\demo.ps1
```

The simulator replays WAV files as 16 kHz, 24-bit INMP441-style samples. C++ code from the firmware filters and downsamples the audio to 4 kHz, computes log-mel features, and supplies them to the trained INT8 model running in TensorFlow Lite on Windows. The default run shows one example per class. Use `-AllTest` for all 1,357 clips. All predicted classes matched the direct WAV pipeline, with 91.53% accuracy. The confusion matrix is `[[267, 28], [87, 975]]` in Background, Mosquito order, with actual classes as rows. [Windows simulation report](results/simulation_report.json)

Use `-DatasetRoot` if the data and Python environment are in another folder. To classify a specific WAV directly, use `.\demo.ps1 -Wav "C:\music\clip.wav"`.

## Run the trained firmware in Wokwi

1. Download [mosquito-wokwi.bin](simulation/mosquito-wokwi.bin).
2. Open the [Wokwi ESP32 project](https://wokwi.com/projects/481424737108909057).
3. Focus the code editor, press **F1**, and choose **Upload Firmware and Start Simulation**. Select the binary.
4. Look for `MOSQUITO_SELF_TEST_PASS` in Serial Monitor. The observed INT8 outputs were −120 for Background and 16 for Mosquito. Both matched the Windows reference. [Verified serial output](simulation/wokwi-serial.txt)

The hosted sketch runs the original six synthetic threshold scenarios when started as-is. Loading the binary runs the trained TensorFlow Lite Micro model with two precomputed log-mel inputs from held-out recordings. [Original demonstration video](https://drive.google.com/file/d/1gsPw8XQDeJPJlzsQhw8s4UCdLEWOWsf5/view?usp=sharing)

The [firmware guide](docs/PROJECT.md) covers ESP-IDF builds, Wokwi for VS Code, and physical INMP441 wiring. The live-input configuration built successfully. Capture on a physical ESP32 remains unverified.

## Project files

| Path | Contents |
|---|---|
| [results/experiment/](results/experiment/) | Keras and INT8 models with metrics for 2, 4, and 8 kHz |
| [src/train_mosquito.py](src/train_mosquito.py) | Training, evaluation, and INT8 export |
| [src/simulate_esp32.py](src/simulate_esp32.py) | Windows simulation of the microphone sample stream |
| [firmware/esp32_demo/](firmware/esp32_demo/) | ESP-IDF firmware and Wokwi configuration |
| [Confusion matrix](results/confusion_matrix.png) and [training history](results/training_history.png) | 4 kHz experiment figures |
| [PowerPoint presentation](docs/Mosquito-Classifier-Final-Defense.pptx) | English slides and speaker notes |
| [Experiment plan](docs/EXPERIMENT_PLAN.md) | Sampling-rate comparison design |

## Dataset attribution

Kiskin et al. (2021), *HumBugDB: A Large-Scale Acoustic Mosquito Dataset*, CC BY 4.0. The inventory covered 9,295 WAVs, of which 600 were excluded from binary classification. Keep raw WAVs and metadata in `data/raw/` locally. [Dataset](https://doi.org/10.5281/zenodo.4904800) · [Companion code](https://github.com/HumBug-Mosquito/HumBugDB) · [Supplementary material](https://openreview.net/attachment?id=vhjsBtq9OxO&name=supplementary_material)
