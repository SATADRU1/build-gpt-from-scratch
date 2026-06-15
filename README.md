# Build GPT from Scratch

A from-scratch implementation of a character-level Transformer language model that learns to generate Shakespearean text. This project demonstrates core deep learning concepts and the fundamental architecture behind modern large language models.

## Overview

This project implements two versions of a GPT-style language model, trained on the complete works of Shakespeare to generate coherent character-level text. The implementation covers all the essential components of the Transformer architecture, including self-attention mechanisms, multi-head attention, feed-forward networks, and positional encoding.

## Architecture

### Bigram Model (`bigram.py`)

A lightweight baseline model that uses a single attention head with the following configuration:
- Embedding dimension: 64
- Number of layers: 4
- Attention heads: 4
- Context window: 32 tokens
- Total parameters: ~190K

### GPT Model (`gpt.py`)

A full Transformer-based language model with enhanced architecture:
- Embedding dimension: 384
- Number of layers: 6
- Attention heads: 6
- Context window: 256 tokens
- Dropout rate: 0.2
- Weight initialization scheme
- Total parameters: ~10M

## Key Components Implemented

### Self-Attention Mechanism
The core of the Transformer architecture, allowing each token to attend to all other tokens in the sequence. The implementation uses scaled dot-product attention with causal masking to prevent looking at future tokens.

### Multi-Head Attention
Multiple attention heads operating in parallel, enabling the model to capture different types of relationships between tokens simultaneously. Each head learns different attention patterns.

### Feed-Forward Networks
Two-layer neural networks applied after each attention block, providing non-linear transformation and increased model capacity.

### Layer Normalization
Applied before each attention and feed-forward sub-block for stable training and faster convergence.

### Positional Embeddings
Learned position embeddings added to token embeddings to give the model awareness of token order in the sequence.

## Training Details

- **Optimizer**: AdamW
- **Learning Rate**: 1e-3 (bigram), 3e-4 (GPT)
- **Training Iterations**: 5,000
- **Evaluation Interval**: 100-500 iterations
- **Loss Function**: Cross-entropy for next-token prediction
- **Device**: Automatic GPU/CPU detection

## Getting Started

### Prerequisites

```bash
pip install torch
```

### Training

Train the bigram model:
```bash
python bigram.py
```

Train the full GPT model:
```bash
python gpt.py
```

### Generating Text

Both models include text generation capabilities. After training, the model will automatically generate 500-2000 characters of Shakespearean text.

## Technical Skills Demonstrated

- **Deep Learning Fundamentals**: Backpropagation, gradient descent, loss functions
- **PyTorch Proficiency**: Custom nn.Module implementations, optimizers, tensor operations
- **Transformer Architecture**: Complete understanding of attention mechanisms and their variants
- **Natural Language Processing**: Character-level language modeling, tokenization strategies
- **Model Training**: Hyperparameter tuning, validation, loss monitoring, regularization
- **Performance Optimization**: GPU acceleration, batch processing

## Project Structure

```
build-gpt-from-scratch/
├── bigram.py        # Bigram language model implementation
├── gpt.py           # Full Transformer language model
├── input.txt        # Training corpus (Shakespeare)
├── more.txt         # Sample generated output
└── README.md        # This file
```

## Sample Output

The model learns to generate text that captures Shakespearean writing patterns, including dialogue structure, period-appropriate vocabulary, and dramatic formatting:

```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?
```

## References

Inspired by Andrej Karpathy's nanoGPT and "Building a GPT from Scratch" tutorial. The training corpus is sourced from Shakespeare's complete works.

