# ESP32 Embedded SLM Project — Complete Progress & Handoff Context

## 1. Project GoaL

The project is investigating whether a genuinely useful small Transformer/SLM-style model can run on a highly resource-constrained ESP32.

Initial target hardware:

* **DOIT ESP32 WROOM 32 / ESP32-D0WD-V3**
* Dual-core Xtensa ESP32
* CPU currently running at **160 MHz**
* WiFi + Bluetooth
* Physical flash appears to be 4 MB, although the current ESP-IDF firmware configuration reports/uses **2 MB**
* Approximately 320 KB internal SRAM available on the chip

The long-term application is an embedded command-understanding system.

The conceptual architecture discussed previously is:

```text
USER INPUT
     │
     ▼
CONTEXT BUILDER
(System prompt + user input + sensor data)
     │
     ▼
INFERENCE MODEL
(Encoder / SLM)
     │
     ▼
CANONICAL SEMANTIC COMMAND
     │
     ▼
DECISION LAYER
(Capability registry + machine state + validation/rules)
     │
     ▼
MACHINE-SPECIFIC COMMAND
     │
     ▼
HARDWARE INTERFACE
     │
     ▼
MACHINE
```

The current work is focused specifically on the **embedded inference layer and memory architecture**.

---

# 2. Initial Model Discussion

We initially discussed deploying a TinyStories model, specifically **TinyStories-260K**, because it is small enough to investigate as an embedded SLM.

The idea was:

```text
TinyStories-260K
       ↓
INT4 quantization
       ↓
ESP32 Flash
       ↓
ESP32 inference
```

For INT4:

```text
1 parameter = 4 bits = 0.5 byte
```

Therefore:

```text
260,000 parameters × 0.5 byte
≈ 130 KB raw INT4 weights
```

However, we recognized that raw weight size is not the whole memory requirement. A real Transformer also needs:

* activations
* temporary buffers
* tokenizer data
* runtime state
* attention-related buffers
* KV/cache state if applicable
* inference stack/heap

So `130 KB` of INT4 weights does NOT automatically mean the complete TinyStories model will fit.

We then reconsidered the model choice based on the actual intended application.

---

# 3. Decision: Use an Encoder Model

The application is primarily about **understanding commands**, not generating arbitrary text.

Therefore, an encoder model is potentially a better architectural fit than a generative TinyStories decoder.

Conceptually:

```text
USER COMMAND
     │
     ▼
TOKENIZER
     │
     ▼
TRANSFORMER ENCODER
     │
     ▼
SEMANTIC REPRESENTATION
     │
     ▼
INTENT / COMMAND HEAD
     │
     ▼
CANONICAL SEMANTIC COMMAND
```

Example conceptual behavior:

```text
"turn on the machine"
          ↓
       Encoder
          ↓
    semantic vector
          ↓
       classifier
          ↓
    START_MACHINE
```

This fits the eventual machine-control architecture better than requiring a generative model to produce text.

We explicitly decided:

* Do **not** build a toy neural network from scratch merely for the sake of testing.
* Use an **existing pretrained encoder model**.
* Quantize that model to **INT4**.
* Put its weights in Flash.
* Run inference using limited RAM.
* Eventually adapt it for command/intent understanding.

---

# 4. Candidate Pretrained Encoder

The selected initial candidate is:

**`prajjwal1/bert-tiny`**

Hugging Face model:

https://huggingface.co/prajjwal1/bert-tiny

Architecture:

* 2 Transformer encoder layers
* Hidden size: 128
* Attention heads: 2
* Intermediate/FFN size: 512
* Vocabulary size: 30,522
* Maximum sequence length: 512
* Approximately 4.4 million parameters

Approximate raw weight sizes:

### FP32

```text
4.4M parameters × 4 bytes
≈ 17.6 MB
```

### INT4

```text
4.4M parameters × 0.5 byte
≈ 2.2 MB
```

This makes INT4 interesting for the ESP32 because the model's raw weights could potentially fit within the board's physical Flash.

Important caveat:

`bert-tiny` is a **generic pretrained encoder**, not automatically a command/intent classifier.

The intended progression is:

```text
PHASE 1
Pretrained BERT-Tiny
        ↓
INT4 quantization
        ↓
ESP32 inference
        ↓
Validate embedded Transformer inference
```

Then:

```text
PHASE 2
BERT-Tiny
+
command/intent classification head
        ↓
command understanding
        ↓
canonical semantic command
```

The immediate objective is therefore **not yet to make the model control a washing machine**. First prove that a real pretrained encoder can execute on the ESP32 under the proposed memory constraints.

---

# 5. ESP-IDF Installation

Initially, ESP-IDF installation failed.

The original installer was:

```text
esp-idf-tools-setup-online-2.4.1.exe
```

Target:

```text
ESP-IDF v5.5.5
```

Original intended installation locations:

```text
C:\Espressif\frameworks\esp-idf-v5.5.5
```

and tools under:

```text
C:\Users\simra\Documents\Espressif\
```

The first installation failed because the embedded Git installation was incomplete.

The embedded Git reported:

```text
git version 2.44.0.windows.1
```

but:

```text
git submodule
```

returned:

```text
git: 'submodule' is not a git command.
```

Inspection showed that the embedded Git's `git-core` directory did not contain `git-submodule.exe`.

The system Git, however, was:

```text
git version 2.51.2.windows.1
```

and supported `git submodule`.

The ESP-IDF repository itself was valid:

```text
git rev-parse --is-inside-work-tree
true
```

and:

```text
git submodule update --init --recursive
```

completed successfully.

The failed installer therefore did not mean the ESP-IDF source itself was corrupt; the main issue was the incomplete embedded Git.

---

# 6. Reinstallation

Everything was deleted and ESP-IDF was downloaded/installed again.

During the second installation, the Windows Long Paths warning was fixed/applied.

The successful environment now uses:

```text
Python:
C:\Users\simra\Documents\Espressif\python_env\idf5.5_py3.11_env\Scripts\

Python version:
3.11.2
```

and:

```text
Git:
C:\Users\simra\Documents\Espressif\tools\idf-git\2.44.0\cmd\

Git version:
2.44.0.windows.1
```

ESP-IDF:

```text
ESP-IDF v5.5.5
```

Environment activation output confirmed:

```text
Checking python version ... 3.11.2
Checking python dependencies ... OK
Establishing a new ESP-IDF environment ... OK
Detecting outdated tools in system ... OK
Done! You can now compile ESP-IDF projects.
```

---

# 7. `idf.py` Verification

Running:

```cmd
idf.py --version
```

returned:

```text
ESP-IDF v5.5.5
```

`where idf.py` showed:

```text
C:\Users\simra\Documents\Espressif\tools\idf-exe\1.0.3\idf.py.exe
C:\Espressif\frameworks\esp-idf-v5.5.5\tools\idf.py
```

Both were kept; nothing was deleted.

The active environment resolves correctly to ESP-IDF 5.5.5.

---

# 8. Hello World Build

The standard ESP-IDF example was used:

```text
C:\Espressif\frameworks\esp-idf-v5.5.5\examples\get-started\hello_world
```

The command:

```cmd
idf.py set-target esp32
```

was used.

Then:

```cmd
idf.py build
```

successfully compiled the project.

The build completed:

```text
[489/489] Completed 'bootloader'
Project build complete.
```

This verified that:

* ESP-IDF works
* C/C++ compilation works
* CMake/Ninja work
* ESP32 target configuration works
* Bootloader generation works
* Application binary generation works

---

# 9. Flashing ESP32

The ESP32 appeared on:

```text
COM5
```

The first flash attempt failed with:

```text
Failed to connect to ESP32:
Wrong boot mode detected (0x13)!
The chip needs to be in download mode.
```

This was resolved by using the ESP32 BOOT-button/manual bootloader procedure.

The board subsequently flashed successfully.

---

# 10. Serial Monitor Verification

Running:

```cmd
idf.py monitor
```

successfully connected to:

```text
COM5
```

The ESP32 booted correctly.

Important output:

```text
ESP-IDF v5.5.5 2nd stage bootloader
chip revision: v3.1
SPI Speed: 40MHz
SPI Mode: DIO
SPI Flash Size: 2MB
```

Application:

```text
Project name: hello_world
ESP-IDF: v5.5.5
```

and most importantly:

```text
Hello world!
This is esp32 chip with 2 CPU core(s), WiFi/BTBLE, silicon revision v3.1, 2MB external flash
Minimum free heap size: 304988 bytes
```

Therefore:

**ESP-IDF → compile → flash → boot → application → serial output is fully working.**

The monitor was later exited with Ctrl+].

The monitor's final `KeyboardInterrupt` was simply caused by stopping the monitor and was not an ESP32 failure.

---

# 11. Flash Size Observation

The boot log reported:

```text
Detected size(4096k) larger than the size in the binary image header(2048k).
Using the size in the binary image header.
```

So the hardware appears to physically have **4 MB Flash**, while the current firmware configuration is using **2 MB**.

For controlled experiments, the configuration was left unchanged rather than modifying it immediately.

This can be revisited later when the real model is deployed.

---

# 12. ESP32 Memory Baseline

A custom ESP-IDF memory test was written.

Measured results:

```text
CPU cores       : 2
CPU frequency   : 160 MHz
Silicon revision: 301
WiFi            : Yes
Bluetooth       : Yes
```

Memory:

```text
Free heap:
304988 bytes
≈ 297.84 KB
```

Largest contiguous internal RAM block:

```text
172032 bytes
≈ 168 KB
```

8-bit capable RAM:

```text
Free 8-bit RAM:
304768 bytes
≈ 297.62 KB

Largest 8-bit block:
172032 bytes
≈ 168 KB
```

Flash reported by the configured firmware:

```text
2 MB
```

Important conclusion:

```text
Total free RAM ≈ 298 KB

BUT

Largest contiguous block ≈ 168 KB
```

Therefore:

**Total free RAM is NOT the same as the maximum size of a single allocation.**

This distinction is central to the embedded model deployment work.

---

# 13. RAM Allocation Experiment

A second experiment progressively allocated RAM blocks:

```text
50 KB
100 KB
120 KB
140 KB
150 KB
160 KB
168 KB
170 KB
180 KB
200 KB
```

Results:

```text
50 KB   → SUCCESS
100 KB  → SUCCESS
120 KB  → SUCCESS
140 KB  → SUCCESS
150 KB  → SUCCESS
160 KB  → SUCCESS
168 KB  → SUCCESS
170 KB  → FAILED
180 KB  → FAILED
200 KB  → FAILED
```

At failure:

```text
Free heap:
≈ 297 KB

Largest block:
168 KB
```

This experimentally confirmed the contiguous-memory limit.

---

# 14. INT4 Representation Experiment

We then switched from INT8 to **INT4** as the target quantization scheme.

Decision:

**Use INT4. Do not pursue INT8 as the deployment target.**

INT4 properties:

```text
1 parameter = 4 bits
             = 0.5 byte
```

Examples:

```text
100K parameters → ~50 KB
200K parameters → ~100 KB
260K parameters → ~130 KB
500K parameters → ~250 KB
1M parameters   → ~500 KB
```

For TinyStories-260K:

```text
260K × 0.5 byte
≈ 130 KB raw INT4 weights
```

For the BERT-Tiny model (~4.4M parameters):

```text
4.4M × 0.5 byte
≈ 2.2 MB raw INT4 weights
```

---

# 15. INT4 Packing Experiment

A synthetic 200,000-parameter INT4 model was created.

Two 4-bit values are packed into one byte:

```text
weight0 = 4 bits
weight1 = 4 bits

       ↓

one byte
```

Therefore:

```text
200,000 parameters
× 4 bits
= 800,000 bits
= 100,000 bytes
≈ 97.66 KB
```

The ESP32 successfully:

* stored the packed weights
* unpacked INT4 values
* allocated a 16 KB working buffer
* wrote to the working buffer
* released the working buffer

Observed output:

```text
Number of parameters : 200000
INT4 storage          : 100000 bytes
INT4 storage          : 97.66 KB

Free RAM before test : 200 KB

INT4 weights created successfully.
Working buffer       : 16 KB
INT4 unpacking        : SUCCESS
```

After freeing the working buffer:

```text
Free RAM after free  : 200 KB
```

This test initially stored the model in RAM, which demonstrated that the 100 KB INT4 model itself consumed approximately 100 KB of RAM.

---

# 16. Final Flash-Resident INT4 Experiment

We then implemented the architecture we actually want.

Instead of putting the model in RAM:

```text
INT4 model → RAM
```

the model was embedded as a binary file into the ESP-IDF firmware and stored in Flash:

```text
INT4 model → Flash
```

The model was:

```text
200,000 parameters
100,000 bytes
97.66 KB
```

A small:

```text
16 KB
```

RAM working buffer was used.

The actual experiment successfully performed:

```text
Flash
  ↓
INT4 weight read
  ↓
16 KB RAM working buffer
  ↓
INT4 unpacking
```

Results:

```text
Parameters        : 200000
INT4 model size   : 100000 bytes
INT4 model size   : 97.66 KB

RAM BEFORE MODEL ACCESS
----------------------
Free RAM           : 297.62 KB
Largest RAM block  : 168.00 KB

RAM WORKSPACE
-------------
Working buffer    : 16.00 KB
Flash → RAM       : SUCCESS
INT4 unpacking    : SUCCESS

RAM AFTER MODEL ACCESS
---------------------
Free RAM           : 281.61 KB
Largest RAM block  : 152.00 KB

Working buffer freed.
Free RAM after free: 297.62 KB
```

This is a critical milestone.

It proves experimentally that:

**A ~98 KB INT4 weight set can reside in Flash without consuming ~98 KB of scarce internal RAM.**

Only the working buffer consumes RAM.

---

# 17. Agreed Memory Architecture

This is the architecture that should now be treated as the working/frozen memory architecture:

```text
                 ESP32 WROOM 32
                       │
        ┌──────────────┴──────────────┐
        │                             │
      FLASH                          RAM
        │                             │
   INT4 weights                  inference
   ~0.5 byte/param               buffers
        │                       activations
        │                       temp buffers
        │                             │
        └──────────────┬──────────────┘
                       ▼
                     CPU
                       │
                  INT4 unpack
                       │
                       ▼
                    compute
```

More concretely:

```text
                FLASH
                  │
          ┌───────┴────────┐
          │                │
      INT4 weights      tokenizer/model
          │                data
          │
          │ read only
          ▼
        small RAM workspace
          │
          ▼
         CPU
          │
      INT4 unpack
          │
          ▼
       inference
```

The fundamental principle is:

> **Keep the large quantized model weights in Flash; use scarce SRAM for activations, temporary buffers, runtime state, and only the currently needed working data.**

---

# 18. Why We Are Not Building a Toy Neural Network

At one point we considered implementing a tiny neural network from scratch:

```text
Input
 ↓
Linear
 ↓
ReLU
 ↓
Linear
 ↓
Output
```

We decided NOT to do this.

Reason:

The memory architecture has already been experimentally validated with synthetic INT4 weights.

A toy network would only demonstrate that a toy network works.

The more valuable next experiment is:

```text
Existing pretrained model
        ↓
INT4 quantization
        ↓
Flash-resident weights
        ↓
Real inference
        ↓
ESP32
```

This introduces the actual challenges:

* learned Transformer weights
* tensor dimensions
* attention
* FFN layers
* embeddings
* activations
* quantization effects
* tokenizer
* inference runtime
* latency
* RAM usage

---

# 19. TinyStories vs Encoder Decision

We initially wanted:

```text
TinyStories-260K
```

because it is a very small language model.

However, the project's actual application is command understanding.

TinyStories is a **generative decoder-style language model**, which means:

```text
input
 ↓
Transformer
 ↓
next token
 ↓
next token
 ↓
next token
 ...
```

The eventual application does not necessarily need arbitrary text generation.

We therefore discussed switching to a pretrained encoder.

Encoder architecture:

```text
USER COMMAND
     │
     ▼
TOKENIZER
     │
     ▼
TRANSFORMER ENCODER
     │
     ▼
SEMANTIC REPRESENTATION
     │
     ▼
COMMAND / INTENT HEAD
     │
     ▼
CANONICAL SEMANTIC COMMAND
```

Example:

```text
"turn on the machine"
        ↓
     Encoder
        ↓
 semantic representation
        ↓
 START_MACHINE
```

This maps much more naturally to the existing machine-control architecture.

---

# 20. Chosen Initial Real Model

The current candidate is:

```text
prajjwal1/bert-tiny
```

Hugging Face:

```text
https://huggingface.co/prajjwal1/bert-tiny
```

Architecture:

```text
2 Transformer encoder layers
hidden size = 128
attention heads = 2
FFN/intermediate size = 512
vocabulary = 30,522
maximum sequence length = 512
```

Approximately:

```text
4.4 million parameters
```

Raw FP32 weights:

```text
≈ 17.6 MB
```

Raw INT4 weights:

```text
≈ 2.2 MB
```

This is substantially larger than the synthetic 200K model, making it a meaningful next test.

The physical ESP32 appears to have 4 MB Flash, although the current ESP-IDF configuration uses 2 MB.

Therefore, the real BERT-Tiny experiment will force us to deal with:

* actual Flash capacity
* firmware size
* INT4 weight storage
* embedding weights
* attention weights
* FFN weights
* activation memory
* tokenizer storage
* inference runtime
* possibly sequence-length constraints

---

# 21. Important Caveat About BERT-Tiny

`prajjwal1/bert-tiny` is a **generic pretrained encoder**.

It is NOT already a machine-command classifier.

Therefore:

### Phase 1

Use the pretrained model simply to prove:

```text
BERT-Tiny
 ↓
INT4
 ↓
ESP32
 ↓
Transformer encoder inference
```

### Phase 2

Add/fine-tune a small command/intent classification head:

```text
BERT-Tiny
     +
command classification head
     ↓
command intent
     ↓
canonical semantic command
```

Eventually:

```text
"start machine at 40 degrees"
              ↓
           Encoder
              ↓
       semantic representation
              ↓
       command interpretation
              ↓
Canonical semantic command
```

---

# 22. Current Status

Completed:

```text
[✓] ESP-IDF 5.5.5 installation
[✓] Python 3.11.2 environment
[✓] Git environment
[✓] ESP32 target setup
[✓] ESP-IDF build
[✓] ESP32 flashing
[✓] Serial monitor
[✓] Hello World execution
[✓] RAM baseline
[✓] Largest contiguous RAM measurement
[✓] RAM allocation experiment
[✓] INT4 packing experiment
[✓] Flash-resident INT4 experiment
[✓] Flash → RAM → CPU memory architecture validated
[✓] Decision to use INT4
[✓] Decision to use an existing pretrained model
[✓] Decision to move from TinyStories to a pretrained encoder
[✓] Initial model selected: prajjwal1/bert-tiny
```

Current immediate task:

```text
[ ] Download bert-tiny
[ ] Inspect exact model files
[ ] Inspect tensor names/shapes
[ ] Calculate exact parameter count
[ ] Run original FP32 model on PC
[ ] Design INT4 quantization
[ ] Quantize weights
[ ] Validate INT4 output against FP32
[ ] Generate ESP32-compatible binary
[ ] Embed weights in Flash
[ ] Implement Transformer encoder inference on ESP32
[ ] Measure RAM
[ ] Measure latency
[ ] Measure output correctness
```

---

# 23. Recommended Immediate Workflow

Do NOT start by writing the entire ESP32 BERT implementation.

First:

```text
Hugging Face
    ↓
bert-tiny
    ↓
PC/Python
    ↓
inspect model
    ↓
FP32 inference
    ↓
INT4 conversion
    ↓
INT4 inference on PC
    ↓
compare FP32 vs INT4
```

Only once the INT4 model is validated on the PC should we move it to:

```text
ESP32
    ↓
Flash
    ↓
INT4 weight reader
    ↓
Transformer operations
    ↓
inference
```

This isolates problems.

If the ESP32 output is wrong, we can determine whether the problem is:

* quantization
* tensor layout
* Transformer implementation
* tokenizer
* Flash access
* RAM buffer management

rather than debugging all of those simultaneously.

---

# 24. Current Project Philosophy

The project is NOT simply:

> "Can an ESP32 run a neural network?"

The more specific research/engineering question is:

> **Can a genuinely pretrained Transformer encoder be deployed on a resource-constrained ESP32 using aggressively quantized INT4 weights stored primarily in Flash, while keeping SRAM usage low enough for practical inference?**

The architecture being investigated is therefore:

```text
              PRETRAINED ENCODER
                     │
                     ▼
              INT4 QUANTIZATION
                     │
                     ▼
             PACKED INT4 WEIGHTS
                     │
                     ▼
              ESP32 FLASH STORAGE
                     │
                     ▼
          ┌──────────────────────┐
          │      ESP32 RAM       │
          │                      │
          │ activations          │
          │ working buffers      │
          │ runtime state        │
          │ tokenizer/runtime    │
          └──────────┬───────────┘
                     │
                     ▼
                   CPU
                     │
              INT4 unpack/decode
                     │
                     ▼
             Transformer Encoder
                     │
                     ▼
              Semantic Output
                     │
                     ▼
          Command / Intent Layer
                     │
                     ▼
       Canonical Semantic Command
                     │
                     ▼
              Decision Layer
                     │
                     ▼
          Machine-Specific Command
```

The WROOM 32 is the **initial feasibility platform**. Once the architecture and runtime work, the same concept can be evaluated on an **ESP32-S3 with larger memory/PSRAM**, which is expected to provide substantially more headroom for a larger model.
