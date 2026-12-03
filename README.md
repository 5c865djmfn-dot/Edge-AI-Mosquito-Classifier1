# Edge-AI Mosquito Call Classifier

Акустический классификатор для двух классов, **Mosquito** и **Background**. В комплекте обученные модели, настольный симулятор цифрового входа INMP441, исходники ESP32 и конфигурация Wokwi.

[Репозиторий проекта на GitHub](https://github.com/5c865djmfn-dot/Edge-AI-Mosquito-Classifier1)

## Что получилось

На 1 357 отложенных клипах лучший результат показала модель **4 кГц INT8**. Она обнаружила 975 из 1 062 клипов с комаром. Из 295 фоновых записей 28 приняли за комара.

| Частота | Accuracy float32 | Accuracy INT8 | F1 INT8 |
|---|---:|---:|---:|
| 8 кГц | 90,13% | 90,35% | 93,58% |
| 4 кГц | 91,53% | 91,53% | 94,43% |
| 2 кГц | 88,73% | 88,73% | 92,56% |

Размер каждой INT8-модели составляет 10 416 байт. Для 4 кГц требуется вдвое меньше аудиоотсчётов за секунду, чем для 8 кГц. Эти показатели относятся к использованному разбиению HumBugDB.

## Как устроен эксперимент

В manifest 8 695 клипов: 6 058 для обучения, 1 280 для валидации и 1 357 для теста. Проверено отсутствие совпадающих `source_name` между выборками. Для всех трёх вариантов использована центральная секунда WAV, периодическое окно Hann 32 мс с шагом 16 мс и 32 mel-полосы. Частотный диапазон mel подстраивается под частоту дискретизации.

Модель содержит три свёрточных слоя. Параметры нормализации и калибровки INT8 получены на train, эпоха выбрана по val loss. Тестовые клипы использованы для измерения метрик. Порог для класса Mosquito равен 0,5.

## Запуск на Windows

Скрипты используют существующий Python из `.venv` в папке датасета. В PowerShell из папки распакованного проекта:

```powershell
.\simulate.ps1
.\simulate.ps1 -AllTest
.\demo.ps1
```

`simulate.ps1` имитирует цифровой выход INMP441 с помощью WAV. C++ из прошивки выполняет FIR 16 → 4 кГц и log-mel, затем TensorFlow Lite на Windows запускает обученную INT8-модель. По умолчанию показываются два тестовых клипа, по одному на класс. `-AllTest` прогоняет всю отложенную выборку. Если датасет лежит в другом месте, укажи `-DatasetRoot`. `demo.ps1` запускает исходную предобработку WAV напрямую, также можно передать `-Wav "C:\путь\запись.wav"`.

Симуляция проверяет программный тракт от имитируемых отсчётов до предсказания. Тайминги I²S, ресурсы ESP32 и электрические характеристики INMP441 требуют отдельной проверки.

На всех **1 357 тестовых клипах** симуляция дала **91,53% accuracy** и те же классы, что и прямой запуск по WAV. Матрица симуляции в порядке Background, Mosquito: `[[267, 28], [87, 975]]`. Строки показывают фактические классы, столбцы показывают предсказанные. [Полный журнал запуска](results/simulation_report.json)

## ESP32 и Wokwi

В `firmware/esp32_demo` есть проект ESP-IDF с двумя режимами. По умолчанию модель классифицирует два заранее вычисленных входа из отложенных WAV. Режим живого звука включается настройкой `sdkconfig.live`: он читает окно INMP441 при 16 кГц и вычисляет признаки на плате. Между окнами есть пауза на обработку и стабилизацию микрофона.

Для Wokwi нужен результат сборки ESP-IDF. Из ESP-IDF 5.5 PowerShell в `firmware/esp32_demo`:

```powershell
idf.py set-target esp32
idf.py build
```

Далее открой эту папку в Wokwi for VS Code. Конфигурация использует `build/flasher_args.json` и `build/mosquito_demo.elf`. Прошивка собрана и проверена в браузерном Wokwi. Готовый [mosquito-wokwi.bin](simulation/mosquito-wokwi.bin) можно загрузить через `F1 → Upload Firmware and Start Simulation`. См. [вывод Serial Monitor](simulation/wokwi-serial.txt). [Документация Wokwi для ESP-IDF](https://docs.wokwi.com/vscode/esp-idf)

Подключение INMP441 к ESP32 DevKit при выключенном питании:

| INMP441 | ESP32 |
|---|---|
| VDD | 3V3 |
| GND, L/R | GND |
| SCK | GPIO26 |
| WS | GPIO25 |
| SD | GPIO33 |

Команды сборки и прошивки живого режима приведены в [Инструкции по прошивке](docs/ПРОЕКТ.txt). Предыдущий проект [Wokwi](https://wokwi.com/projects/481424737108909057) использует шесть синтетических оценок для показа пороговой логики.

## Файлы

| Путь | Назначение |
|---|---|
| `results/experiment/4000hz/` | Модель для показа, модель Keras и метрики |
| `results/experiment/2000hz/`, `results/experiment/8000hz/` | Модели и метрики частотного сравнения |
| `src/train_mosquito.py` | Обучение с `--rate 2000\|4000\|8000`, оценка, экспорт INT8 |
| `src/simulate_esp32.py` | Симуляция цифрового аудиовхода на WAV |
| `firmware/esp32_demo/` | Прошивка, Wokwi и исполняемый файл настольного DSP |
| `results/simulation_report.json` | Измерения программной симуляции |
| `results/confusion_matrix.png`, `results/training_history.png` | Графики модели 4 кГц |

Для повторного обучения из корня комплекта:

```powershell
$repo = "$env:USERPROFILE\Documents\Edge-AI-Mosquito-Classifier"
& "$repo\.venv\Scripts\python.exe" .\src/train_mosquito.py --root $repo --rate 4000 --out .\repeat-4khz
```

## Проверка от 3 декабря 2026

- Повторно запущена симуляция Windows из исходной папки проекта. На 1 357 клипах точность 91,53%, совпадение классов с прямым запуском 100%.
- Проверен оригинальный проект Wokwi. Его Serial Monitor показал все шесть синтетических сценариев.
- ESP-IDF-версия с обученной CNN печатает `MOSQUITO_SELF_TEST_PASS` только если оба тестовых входа классифицированы правильно. Исходная сборка Xtensa GCC 14.2.0_20241119 на этом Windows возвращала WinError 623 ещё при запуске. У её EXE отсутствует таблица перемещения адресов, что согласуется с сообщением загрузчика. Официальный Xtensa GCC 14.4.0_20261030 содержит эту таблицу и запускается в той же среде.

ESP-IDF 5.5.1 собрал прошивку после исправления пути к заголовку схемы TensorFlow Lite Micro. Для этой сборки ESP-IDF принял новый компилятор с предупреждением о версии при `IDF_MAINTAINER=1`.

Wokwi вывел `MOSQUITO_SELF_TEST_PASS`. Значения INT8 совпали с эталоном Windows на обоих входах — −120 для фона и 16 для комара. Интерпретатор использовал 7 596 байт тензорной арены. Этот результат получен на двух готовых log-mel входах из отложенных WAV. Конфигурация с живым входом INMP441 также успешно собрана в firmware/esp32_demo/build-live. Проверка захвата звука на физической плате остаётся отдельным шагом.

## Данные и материалы защиты

Датасет: Kiskin et al. (2021), *HumBugDB: a large-scale acoustic mosquito dataset*, CC BY 4.0. Исходные WAV и метаданные находятся в `data/raw/` проекта. [HumBugDB на Zenodo](https://doi.org/10.5281/zenodo.4904800)

[Презентация PowerPoint с заметками для выступления](docs/Mosquito-Classifier-Final-Defense.pptx)

## Источники и подготовка данных

The primary candidate is **HumBugDB** (Kiskin et al.). It contains about 20 hours of labelled mosquito audio and 15 hours of corresponding background noise; species metadata is available for many mosquito recordings. The published dataset archive is split across four ZIP files (about 4.1 GB total) plus a metadata CSV. The dataset is licensed CC BY 4.0; provide attribution when reusing it.

- Dataset: https://zenodo.org/records/4904800
- Companion research/code repository: https://github.com/HumBug-Mosquito/HumBugDB
- Supplementary material (licensing and methodology): https://openreview.net/attachment?id=vhjsBtq9OxO&name=supplementary_material

Do not commit the raw dataset to this GitHub repository. Store it locally under `data/raw/` and cite the dataset in your documentation.

[Первичная настройка датасета](START_HERE_RU.md) · [План эксперимента](docs/EXPERIMENT_PLAN.md)

Инвентаризация охватила 9 295 WAV. Из них 600 исключены из бинарной классификации.

## Исходное видео проекта

Видео показывает подготовку датасета и пороговую логику на синтетических оценках. [Видео демонстрации](https://drive.google.com/file/d/1gsPw8XQDeJPJlzsQhw8s4UCdLEWOWsf5/view?usp=sharing)
