# 🏎️ LiquidFormer: The Liquid Neural Network Engine

**LiquidFormer** is a next-generation language model architecture that replaces standard Feed-Forward Networks (FFN) with **Liquid Time-Constant (LTC)** cells. By combining the adaptive temporal dynamics of Liquid Neural Networks with the global context of Transformers, LiquidFormer achieves state-of-the-art efficiency and sequence adaptation.

---

## 🏗️ Architecture: Under the Hood

### 1. Liquid Time-Constant (LTC) Layers
Unlike traditional transformers that treat every token with static weights, LiquidFormer uses **Neural ODE-based LTC cells**. 
- **Adaptive Flux**: The hidden state evolves according to a time-continuous integration step.
- **Dynamic Tau**: The model learns a per-neuron "time constant" ($\tau$) that dictates how fast it forgets or integrates new information.
- **Found in**: `architecture/ltc_cell.py`

### 2. Grouped-Query Attention (GQA)
To keep the memory footprint minimal for real-time deployment (e.g., in game engines or on low-VRAM GPUs), we use a high-performance **GQA setup**.
- **Ratio**: 8 Query heads share 2 Key-Value heads (4:1 Grouping).
- **Benefit**: Reduces KV-cache VRAM usage by **3-4x** compared to standard Multi-Head Attention.
- **Found in**: `architecture/attention.py`

### 3. Neural Schema Update (NSU)
The model features an integrated **self-improvement loop** that analyzes its own training logs and proposes architectural or hyperparameter updates (Tiers 1-3) to resolve bottlenecks.

---

## ⚡ The Engine Room: Multi-GPU Hacks

### The "Super Monkey Patch"
Pushing Kaggle's dual Tesla T4 GPUs to their limit was a core part of the development. Using standard `nn.DataParallel` resulted in significant overhead and bottlenecked the model at ~5,000 tok/s.

Our custom **Super Monkey Patch** (`training_scripts/multi_gpu_patch.py`) optimized the pipeline to hit **18,000 tok/s** by:
1. **Transparent Attribute Passthrough**: Allowing the trainer to call model methods (like `get_ltc_stats`) directly through the parallel wrapper without overhead.
2. **Minimal-Copy Gathering**: Reducing the tensor synchronization overhead for scalar losses.
3. **Buffer Synchronization Fixes**: Ensuring consistent state across dual T4s during mixed-precision training.

---

## 📈 Training Regime

We use a **dual-stage training regime** to achieve both broad knowledge and conversational alignment:

1.  **Stage 1: Foundation Pre-training**
    -   **Data**: Distilled knowledge from larger models (The Stack, Gemini-distilled blocks) + TinyStories for reasoning.
    -   **Goal**: Building a robust foundation of logic, code, and language.

2.  **Stage 2: Conversational Alignment**
    -   **Data**: OpenAssistant Guanaco + instructions.
    -   **Goal**: Aligning the model to follow user instructions and maintain personality context.

---

## 🚀 Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Run Validation Test
```bash
python main.py test
```

### Start Training
```bash
python main.py prepare
python main.py train
```

### Generate Text
```bash
python main.py generate --prompt "Write a Python function for binary search."
```

### Optimized GTX 1650 Inference
```bash
python main.py serve --checkpoint checkpoints/best
```

---

## 📁 Repository Structure
```text
├── architecture/       # Model definitions (LTC, GQA, Blocks)
├── training_scripts/   # Optimized training loops & multi-gpu patches
├── inference/          # Text generation & low-VRAM serving
├── self_improvement/   # Neural Schema Update (NSU) analyzer/proposer
├── data/               # Preprocessing & distillation pipelines
└── main.py             # Global CLI entry point
```

---
*Built with ❤️ for high-performance LNN research.*
