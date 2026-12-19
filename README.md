# ADM-LLM

**A Language Model Built From Scratch**

Developed by Pritam Das | Alwaysdigimedia LLP

## Overview

ADM-LLM is an experimental decoder-only transformer language model developed entirely using Python and NumPy without pretrained models, PyTorch, TensorFlow or external AI APIs.

## Model Architecture

| Component | Configuration |
|---|---|
| Version | v0.2.0-alpha |
| Trainable parameters | 955,648 |
| Tokenizer | Custom Byte-Level BPE |
| Vocabulary size | 512 |
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Context length | 256 |
| Feed-forward dimension | 512 |
| Optimizer | Custom Adam |
| Hardware | CPU |

## Key Features

- Custom BPE tokenizer
- Causal multi-head self-attention
- Manual forward and backward propagation
- GELU activation
- Layer normalization
- Residual connections
- Gradient clipping
- Model checkpoint management
- Temperature and Top-K sampling
- Offline inference

## Experimental Training Results

| Metric | Step 1 | Step 100 |
|---|---:|---:|
| Training loss | 6.2613 | 3.6684 |
| Validation loss | 6.1835 | 4.6989 |
| Perplexity | 484.67 | 109.82 |

Training duration: approximately 24.86 seconds on the developer's CPU.

## Installation

    pip install -r requirements.txt

## Training

Prepare your own legally usable training text and configure the dataset scripts before running:

    python prepare_dataset.py
    python train_tokenizer.py
    python train_v2.py

## Inference

After training:

    python generate_v2.py --prompt "Artificial intelligence" --tokens 50

## Development Roadmap

- [x] Custom transformer architecture
- [x] BPE tokenization
- [x] Manual backpropagation
- [x] Training pipeline
- [x] Local inference engine
- [ ] One-million-character training corpus
- [ ] Resumable training
- [ ] Instruction fine-tuning
- [ ] KV caching
- [ ] Bengali language support
- [ ] RAG integration
- [ ] FastAPI deployment

## Limitations

ADM-LLM is currently an experimental research model. Its limited training corpus results in incoherent text generation. It is not yet suitable for reliable question answering or production applications.

## Developer

Pritam Das

Alwaysdigimedia LLP

## Project Vision

To develop a lightweight, independently trained language model for specialized media intelligence, regional language processing and business automation.