# TinyML sound event detection

Recognises **clapping**, **door knocks** and **breaking glass** directly on an Arduino Nano 33 BLE Sense. Audio capture, feature extraction and inference all run on the microcontroller (nRF52840, Cortex-M4F); nothing is sent to a PC or the cloud.

```mermaid
flowchart LR
    A["PDM microphone<br/>1 s at 16 kHz"] --> B["FFT + mel filters<br/>13 MFCCs per frame"]
    B --> C["Mean + std<br/>26 features"]
    C --> D["Neural network<br/>TFLite Micro"]
    D --> E["Class over<br/>serial"]
```

## Results

Measured on 144 one-second segments from 24 ESC-50 recordings that were not used for training:

| Class | Correctly recognised |
|---|---|
| Clapping | 89% |
| Door knock | 61% |
| Breaking glass | 81% |
| Unknown (rain, wind, sea, vacuum cleaner, washing machine) | 100% |
| **Overall** | **82.6%** |

- These segments are 16-bit audio, as on the board. The notebook reports 81.9% on the original floating-point audio, a difference of one segment.
- Recordings are split into train, validation and test **before** they are cut into segments, so parts of one recording never appear in two sets.
- The firmware's feature extraction (`mfcc_features.cpp`) was compiled on a PC and run on the same 144 segments. It led to the same prediction as the Python (librosa) pipeline on all of them.

| Resource | Used |
|---|---|
| Model | 17.9 KB (26 → 64 → 32 → 4, float32) |
| Flash | 493 KB of 983 KB |
| RAM | 217 KB of 262 KB |

## Repository

| Path | Content |
|---|---|
| `firmware/sound_detection/` | Arduino sketch, MFCC extraction in C++ (CMSIS-DSP), trained model |
| `training/` | Notebook: dataset preparation, training, evaluation, export to C |

## Build

1. In the Arduino IDE, install the **Arduino Mbed OS Nano Boards** core (built with 4.5.0).
2. Install the libraries **Chirale_TensorFlowLite** (2.0.0) and **Arduino_CMSIS-DSP** (5.7.0).
3. Open `firmware/sound_detection/sound_detection.ino`, select **Arduino Nano 33 BLE** and upload.
4. Open the serial monitor at 115200 baud. The sketch waits for it before starting.

The first build takes several minutes because it compiles TensorFlow Lite Micro.

## Training

Python 3.10. Extract [ESC-50](https://github.com/karolpiczak/ESC-50) into `training/ESC-50-master/`, then:

```
cd training
pip install -r requirements.txt jupyter
jupyter notebook train_sound_model.ipynb
```

The notebook writes the model and scaler files to `export/`. Copy the three source files into `firmware/sound_detection/`.

## Known limitations

- The accuracy is measured on dataset recordings, not on sounds captured by the board's own microphone.
- The test set is small (6 recordings per class), and door knocks are the weakest class.
- The board records one second, then classifies it. Sounds during classification are missed.

## Credits

Dataset: [ESC-50](https://github.com/karolpiczak/ESC-50) by Karol J. Piczak, CC BY-NC 3.0. It is not included here.
