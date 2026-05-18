# Build and Train an LLM with JAX

A complete implementation of a mini GPT-style language model using JAX and Flax NNX. This project demonstrates the full machine learning pipeline from model architecture to training and inference.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Repository](#repository)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Inference](#inference)
- [Optional Features](#optional-features)

## 🎯 Overview

This project implements a transformer-based language model with the following features:

- **Model Architecture**: Mini GPT with multi-head attention and feed-forward layers
- **Data Loading**: Efficient data pipeline using Grain
- **Training**: Complete training loop with checkpointing using Orbax
- **Inference**: Text generation with temperature and top-k sampling
- **Interactive Demo**: Optional Gradio web interface

## 📁 Project Structure

```
├── L2.ipynb              # Model architecture definition
├── L3.ipynb              # Dataset loading and Grain dataloader
├── L4.ipynb              # Training loop with checkpoint saving
├── L5.ipynb              # Checkpoint restoration and text generation
├── helper.py             # Shared utilities for L3-L5
├── uvloop.py             # Windows compatibility shim for Orbax
├── requirements.txt      # Python dependencies
├── TinyStories-1000.txt  # Training dataset (1000 stories)
└── README.md             # This file
```

## 🔗 Repository

This project is available on GitHub:

```bash
git remote add origin https://github.com/MOHAMED-EL-HADDIOUI/Build-and-Train-an-LLM-with-JAX.git
git branch -M main
git push -u origin main
```

Clone the repository:

```bash
git clone https://github.com/MOHAMED-EL-HADDIOUI/Build-and-Train-an-LLM-with-JAX.git
cd Build-and-Train-an-LLM-with-JAX
```

## 🚀 Installation

### 1. Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Required Packages

The project uses the following main dependencies:

- `jax==0.9.1` - High-performance numerical computing
- `flax==0.12.5` - Neural network library for JAX
- `optax==0.2.6` - Gradient processing and optimization
- `orbax-checkpoint==0.11.33` - Model checkpointing
- `tiktoken==0.12.0` - Tokenization (GPT-2 tokenizer)
- `matplotlib==3.10.8` - Visualization
- `jupyterlab==4.5.5` - Notebook environment

## 📊 Dataset

The project includes `TinyStories-1000.txt`, a dataset of 1,000 short stories formatted with `<|endoftext|>` delimiters. This synthetic dataset allows you to run the complete pipeline immediately without additional downloads.

**Dataset Format:**
- Stories separated by `<|endoftext|>` tokens
- Pre-tokenized using GPT-2 tokenizer (vocabulary size: 50,257)
- Maximum sequence length: 128 tokens
- Padded sequences for batch processing

## 📖 Usage

### Run Notebooks in Order

Execute the notebooks sequentially to build, train, and test the model:

#### 1. **L2.ipynb** - Model Architecture
- Define the MiniGPT model
- Implement token and position embeddings
- Create transformer blocks with multi-head attention
- Build causal attention masks

#### 2. **L3.ipynb** - Data Loading
- Load and preprocess TinyStories dataset
- Create custom dataset class
- Build Grain dataloader with batching
- Tokenize text using tiktoken

#### 3. **L4.ipynb** - Training
- Define loss function (cross-entropy)
- Set up optimizer (AdamW with learning rate schedule)
- Implement training loop with JIT compilation
- Save model checkpoints using Orbax

#### 4. **L5.ipynb** - Inference
- Restore model from checkpoint
- Generate text with temperature sampling
- Implement top-k filtering
- Optional: Launch Gradio demo interface

## 🏗️ Model Architecture

**MiniGPT Configuration:**

```python
- Maximum sequence length: 128 tokens
- Vocabulary size: 50,257 (GPT-2 tokenizer)
- Embedding dimension: 192
- Number of attention heads: 6
- Feed-forward dimension: 512
- Number of transformer blocks: 6
- Total parameters: ~21.4M
```

**Key Components:**
- Token and position embeddings
- Multi-head self-attention with causal masking
- Layer normalization (pre-norm architecture)
- GELU activation functions
- Residual connections

## 🎓 Training

**Training Configuration:**

```python
- Batch size: 32
- Number of epochs: 3
- Learning rate: 3e-4 (peak)
- Optimizer: AdamW (weight decay: 0.01)
- LR schedule: Warmup + cosine decay
- Warmup steps: 10% of total steps
```

**Training Process:**
1. Load and batch data using Grain
2. Prepare input-target pairs (next token prediction)
3. Compute loss using softmax cross-entropy
4. Update model parameters using gradients
5. Save checkpoint to `model_checkpoint.orbax`

## 🔮 Inference

**Text Generation Features:**

- **Temperature Sampling**: Control randomness (default: 0.8)
- **Top-k Filtering**: Limit sampling to top k tokens (default: 40)
- **Greedy Decoding**: Set temperature to 0 for deterministic output
- **Stop on End Token**: Automatically stop at `<|endoftext|>`

**Example Usage:**

```python
from helper import MiniGPT, generate_story

model = MiniGPT()
# Restore checkpoint here

story = generate_story(
    model=model,
    story_prompt="Once upon a time",
    temperature=0.8,
    max_new_tokens=100
)
print(story)
```

## ✨ Optional Features

### Gradio Demo

`L5.ipynb` includes an interactive web interface for text generation.

**Install Gradio:**

```bash
pip install gradio
```

**Features:**
- Interactive text input
- Adjustable temperature and max tokens
- Real-time generation
- User-friendly web interface

## 🛠️ Technical Notes

### Windows Compatibility

- `uvloop.py` provides a compatibility shim for Windows systems
- Orbax imports `uvloop` unconditionally, which is not available on Windows
- The shim delegates to Python's built-in `asyncio`

### Grain Dataloader

- Lightweight local implementation included in `grain/python.py`
- No separate `grain` pip installation required
- Supports shuffling, batching, and multi-epoch training

### Checkpointing

- Uses Orbax for efficient checkpoint management
- Checkpoint path: `model_checkpoint.orbax`
- Saves complete model state including parameters

## 📝 License

This project is open source and available for educational purposes.

## 👤 Author

**Mohamed El Haddioui**

- GitHub: [@MOHAMED-EL-HADDIOUI](https://github.com/MOHAMED-EL-HADDIOUI)
- Repository: [Build-and-Train-an-LLM-with-JAX](https://github.com/MOHAMED-EL-HADDIOUI/Build-and-Train-an-LLM-with-JAX)

## 🙏 Acknowledgments

- Built with JAX and Flax NNX
- Uses GPT-2 tokenizer from tiktoken
- Inspired by modern transformer architectures

---

**Happy Training! 🚀**
