# 🧠 ESP32-SLM: Embedded Transformer Inference on ESP32

> *Investigating whether a genuinely useful pretrained Transformer/SLM can run on a highly resource-constrained ESP32.*

## 🌟 Highlights

- **Real pretrained model on bare metal** — deploying `prajjwal1/bert-tiny` (not a toy network) on an ESP32 WROOM-32
- **INT4 quantization** — packing 2 weights per byte to fit a ~2.2 MB model into 4 MB Flash
- **Flash-resident weights** — weights live in Flash; scarce SRAM is reserved for activations and inference buffers only
- **Experimentally validated memory architecture** — contiguous RAM limit (168 KB), Flash→RAM→CPU pipeline proven live on hardware
- **Purpose-built synthetic dataset** — 30,000 washing-machine command examples (v5) with zero exact or semantic leakage across train/val/test splits
- **Application target** — embedded natural-language command understanding for appliance control (Havells washing machine use case)


## ℹ️ Overview

This project is a feasibility investigation and engineering build-out for running a small Transformer encoder on an ESP32 microcontroller. The intended real-world application is a **natural-language command-understanding system** that can be embedded inside an appliance (washing machine) to interpret user instructions without cloud connectivity.

The research question is:

> **Can a genuinely pretrained Transformer encoder be deployed on a resource-constrained ESP32 using aggressively quantized INT4 weights stored primarily in Flash, while keeping SRAM usage low enough for practical inference?**

The project is structured around two parallel tracks:

| Track | Focus |
|---|---|
| **Embedded Inference** | ESP32 + ESP-IDF + INT4 quantization + Flash-resident weights |
| **Dataset & Fine-tuning** | Synthetic washing-machine command dataset + SLM fine-tuning pipeline |

### 🏗️ System Architecture

```text
USER INPUT
     │
     ▼
CONTEXT BUILDER
(System prompt + user input + sensor data)
     │
     ▼
INFERENCE MODEL
(Encoder / SLM — bert-tiny, INT4, Flash-resident)
     │
     ▼
CANONICAL SEMANTIC COMMAND
     │
     ▼
DECISION LAYER
(Device registry + machine state + validation rules)
     │
     ▼
MACHINE-SPECIFIC COMMAND
     │
     ▼
HARDWARE INTERFACE → MACHINE
```


## 🚀 Project Phases

### ✅ Phase 0 — Infrastructure & Memory Architecture (Complete)

All foundational hardware and toolchain work is done:

- [x] ESP-IDF v5.5.5 installed and verified (`idf.py --version`)
- [x] Python 3.11.2 environment configured
- [x] ESP32 WROOM-32 flashed and serial monitor confirmed
- [x] Hello World running: `"Minimum free heap size: 304988 bytes"`
- [x] RAM baseline measured: **~298 KB free**, **168 KB max contiguous block**
- [x] RAM allocation experiment: confirmed 168 KB hard limit for single malloc
- [x] INT4 packing experiment: 200K params packed into ~98 KB
- [x] **Flash-resident INT4 experiment: weights in Flash, 16 KB working buffer in RAM — SUCCESS**

**Key validated memory principle:**
```
INT4 weights → Flash  (does NOT consume SRAM)
Activations  → SRAM   (small working window only)
```

### 🔄 Phase 1 — Real Model Inference (In Progress)

Deploying `prajjwal1/bert-tiny` (4.4M params, ~2.2 MB INT4):

- [ ] Download and inspect bert-tiny weights
- [ ] Verify tensor names/shapes
- [ ] Run FP32 inference on PC
- [ ] Design INT4 quantization scheme
- [ ] Validate INT4 vs FP32 output on PC
- [ ] Generate ESP32-compatible INT4 binary
- [ ] Embed weights in Flash (requires enabling 4 MB Flash config)
- [ ] Implement Transformer encoder inference on ESP32
- [ ] Measure RAM usage, latency, output correctness

### ⏳ Phase 2 — Command Understanding (Future)

Fine-tune bert-tiny with a command/intent classification head on the washing-machine dataset:

```
"start machine at 40 degrees"  →  Encoder  →  START_CYCLE {temp: 40}
```


## 🗂️ Dataset

A synthetic washing-machine command dataset was built to support SLM fine-tuning.

| Version | Description | Status |
|---|---|---|
| v3 | 30K examples, zero exact leakage | Superseded |
| v4 | Grouped/semantic-aware generation | Superseded |
| **v5** | **30K examples, zero exact + zero semantic leakage, template-family isolation** | **✅ Use this** |

### v5 Dataset Stats

```
Total examples : 30,000  (train: 24K / val: 3K / test: 3K)
Exact leakage  : 0 across all splits
Semantic leakage: 0 (START_CYCLE scenarios isolated per split)
Bad phrases    : 0
Label coverage : all labels appear in all splits (intentional)
```

Dataset covers: cycle start/stop/pause, temperature, spin speed, water level, rinse count, soak, dry, scheduling, negation, corrections, conversational/ASR-style phrasing.

Files live under `data/data_v5_leakage_controlled/`.


## ⚙️ Hardware

| Component | Value |
|---|---|
| Board | DOIT ESP32 WROOM-32 / ESP32-D0WD-V3 |
| CPU | Dual-core Xtensa LX6 @ 160 MHz |
| Internal SRAM | ~320 KB total, ~298 KB free at runtime |
| Max contiguous SRAM | **168 KB** |
| Flash (physical) | 4 MB |
| Flash (firmware config) | 2 MB (to be expanded for model) |
| Port | COM5 |


## 🧮 Model

| Property | Value |
|---|---|
| Model | `prajjwal1/bert-tiny` |
| Architecture | 2-layer Transformer encoder |
| Hidden size | 128 |
| Attention heads | 2 |
| FFN size | 512 |
| Vocabulary | 30,522 |
| Parameters | ~4.4M |
| FP32 size | ~17.6 MB |
| **INT4 size** | **~2.2 MB** |


## 🛠️ Toolchain

| Tool | Version |
|---|---|
| ESP-IDF | v5.5.5 |
| Python | 3.11.2 |
| Git (ESP tools) | 2.44.0.windows.1 |
| Target | `esp32` |
| Build system | CMake + Ninja |


## 📁 Repository Structure

```
esp32-slm/
├── README.md
├── context.md                        # Full project progress log
├── Proposed Architecture.md          # System architecture document
├── dataset-context.md                # Dataset generation history
├── data/
│   ├── generate_v5_metadata.py       # Metadata generation script
│   ├── data_v3/                      # Dataset v3 (30K, exact-leakage-free)
│   ├── data_v4_grouped/              # Dataset v4 (semantic grouping)
│   ├── data_v5_leakage_controlled/   # Dataset v5 (production-ready)
│   │   ├── washing_machine_synthetic_v5_train_24000.jsonl
│   │   ├── washing_machine_synthetic_v5_validation_3000.jsonl
│   │   ├── washing_machine_synthetic_v5_test_3000.jsonl
│   │   ├── generate_washing_machine_dataset_v5_leakage_controlled.py
│   │   └── washing_machine_synthetic_v5_leakage_report.txt
│   └── metadata/                     # v5 metadata CSVs
└── SLM.docx                          # Project planning document
```


## 🔭 Next Steps

1. **Enable 4 MB Flash** in ESP-IDF menuconfig (`CONFIG_ESPTOOLPY_FLASHSIZE_4MB`)
2. **Download and quantize bert-tiny** to INT4 on PC
3. **Validate INT4 inference on PC** against FP32 baseline
4. **Embed INT4 weights** into ESP-IDF firmware as a binary component
5. **Implement Transformer encoder operations** in C on ESP32 (attention, FFN, layer norm, embeddings)
6. **Benchmark** — RAM usage, inference latency, output correctness
7. **Fine-tune** bert-tiny + classification head on v5 dataset
8. **Distill** the fine-tuned model if needed to fit tighter memory constraints

## Browser AI Studio — Experiment 3D.6 Approach 2

The repository also contains the browser-based ESP32 AI Studio in [`esp32_ai_studio/`](esp32_ai_studio/). It provides a development interface for the encoder-based washing-machine pipeline: WordPiece tokenization, 31-head ONNX inference, output decoding, clause-aware rules, candidate resolution, the execution safety gate, diagnostics, and optional Web Serial communication with compatible firmware.

The Studio is a reference and diagnostic app. Its browser-side accepted proposal does not authorize hardware by itself; connected firmware must independently validate commands, current state and physical interlocks. The checked-in Studio code labels ESP32 compatibility as unverified until the matching model runtime and target hardware are validated.

To run the app, follow [`esp32_ai_studio/README.md`](esp32_ai_studio/README.md). Model weights are selected by the user and are not included in that app directory.


## 📄 License

Private research project. Not for public redistribution.
