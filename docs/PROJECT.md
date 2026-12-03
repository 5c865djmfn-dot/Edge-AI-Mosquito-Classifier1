# ESP32 firmware and verification

The ESP-IDF firmware uses the trained 4 kHz INT8 model. The default firmware runs a self-test with two precomputed log-mel inputs derived from held-out WAV recordings. In Wokwi the predicted classes and integer scores matched the desktop reference, and Serial Monitor printed `MOSQUITO_SELF_TEST_PASS`. The interpreter used 7,596 bytes of its tensor arena. [Serial output](../simulation/wokwi-serial.txt)

## Build the Wokwi target

From an ESP-IDF 5.5 PowerShell session, enter `firmware/esp32_demo` and run:

```powershell
idf.py set-target esp32
idf.py build
idf.py merge-bin
```

Wokwi for VS Code uses the project's `wokwi.toml` and the resulting `build/flasher_args.json` and `build/mosquito_demo.elf`. For browser-based Wokwi, upload `build/merged-binary.bin` or use the [verified prebuilt image](../simulation/mosquito-wokwi.bin). [Wokwi ESP-IDF guide](https://docs.wokwi.com/vscode/esp-idf)

The verified build used ESP-IDF 5.5.1. On the test Windows environment, Xtensa GCC 14.2.0_20241119 failed at startup with WinError 623. Its executable lacked a base relocation table, consistent with the loader error. The official GCC 14.4.0_20261030 package started successfully. For this build, `IDF_MAINTAINER=1` let ESP-IDF continue with a compiler-version warning.

## Build the live microphone target

```powershell
idf.py -B build-live -D SDKCONFIG=sdkconfig.live.generated -D SDKCONFIG_DEFAULTS=sdkconfig.live build
idf.py -B build-live -D SDKCONFIG=sdkconfig.live.generated -D SDKCONFIG_DEFAULTS=sdkconfig.live -p COMx flash monitor
```

Replace `COMx` with the board's port. Disconnect power before wiring the INMP441 to an ESP32 DevKit.

| INMP441 | ESP32 |
|---|---|
| VDD | 3V3 |
| GND and L/R | GND |
| SCK | GPIO26 |
| WS | GPIO25 |
| SD | GPIO33 |

The live firmware captures individual one-second windows at 16 kHz, filters and downsamples them to 4 kHz, computes log-mel features, and prints a prediction. It pauses between windows for processing and microphone stabilization. The live configuration compiled successfully. Microphone capture and inference on a physical board remain to be tested.
