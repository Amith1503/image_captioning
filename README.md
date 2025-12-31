# Image Captioning with CLIP and Transformer

A PyTorch implementation of an image captioning system using OpenAI's CLIP as an encoder and a custom Transformer decoder. This project demonstrates fine-tuning of pre-trained vision models for caption generation tasks.

## Features

- **CLIP-based Image Encoder**: Leverages OpenAI's pre-trained CLIP model with selective layer fine-tuning
- **Transformer Decoder**: Multi-layer transformer decoder with cross-attention mechanisms
- **BPE Tokenization**: Efficient Byte-Pair Encoding for text tokenization
- **Dual Feature Modes**: Supports both global pooled features and spatial features
- **Modular Design**: Clean, reusable code structure suitable for extension and research
- **Training Utilities**: Includes warmup scheduling, gradient clipping, and early stopping

## Table of Contents

- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Quick Start](#quick-start)
- [Training](#training)
- [Inference](#inference)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Configuration](#configuration)
- [Results](#results)
- [License](#license)

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 16GB+ RAM

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/image-captioning.git
cd image-captioning
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r image_captioning/requirements.txt
```

## Dataset Setup

This project uses the Flickr30k dataset. Follow these steps to set it up:

1. Download the Flickr30k dataset from [official source](http://shannon.cs.illinois.edu/DenotationGraph/)

2. Organize the dataset as follows:
```
flickr30k/
└── flickr30k_images/
    ├── results.csv          # Captions file
    └── flickr30k_images/    # Image directory
        ├── image1.jpg
        ├── image2.jpg
        └── ...
```

3. Update paths in `image_captioning/config.py` if your dataset is in a different location:
```python
captions_file: str = "your/path/to/results.csv"
images_dir: str = "your/path/to/flickr30k_images"
```

## Quick Start

### Training a Model

From the `image_captioning` directory:

```bash
# Train with global features (default)
python train.py

# Train with spatial features
python train.py --spatial

# Resume training from checkpoint
python train.py --resume
```

### Generating Captions

For a single image:
```bash
python inference.py --image path/to/image.jpg
```

For a directory of images:
```bash
python inference.py --image_dir path/to/images/
```

With a specific checkpoint:
```bash
python inference.py --image image.jpg --checkpoint chkpt_unfrozen_clip_bpe/best_transformer_model.pth
```

## 🏋️ Training

### Configuration

Training hyperparameters are managed through the `TrainingConfig` class in `config.py`. Key parameters:

```python
# Model architecture
embed_dim: int = 512
num_heads: int = 4
num_layers: int = 2

# Training
batch_size: int = 256
learning_rate_decoder: float = 1e-4
learning_rate_clip: float = 5e-7
num_epochs: int = 500

# Early stopping
patience: int = 10
```

### Training Process

The training script handles:
- Automatic BPE tokenizer training (on first run)
- Model checkpoint saving and resumption
- Learning rate warmup scheduling
- Gradient clipping for stability
- Early stopping based on validation loss

### Monitoring Training

Training progress is displayed with:
- Per-epoch train and validation loss
- Current learning rate
- NaN detection and counting
- Early stopping countdown

Example output:
```
Epoch 10/500 - Train Loss: 2.3456, Val Loss: 2.4123, LR: 0.000100
✓ Saved best model to chkpt_unfrozen_clip_bpe/best_transformer_model.pth (val_loss: 2.4123)
```

## Inference

The inference script supports multiple modes:

### Single Image
```bash
python inference.py --image sample.jpg
```
Output:
```
 Caption: a dog sitting on a bench in a park
```

### Batch Processing
```bash
python inference.py --image_dir ./test_images/
```
Generates captions for all images and saves to `generated_captions.txt`

### CPU Inference
```bash
python inference.py --image sample.jpg --device cpu
```

## Project Structure

```
image_captioning/
├── models/
│   ├── __init__.py
│   ├── encoder.py          # CLIP-based image encoder
│   └── decoder.py          # Transformer decoder
├── data/
│   ├── __init__.py
│   └── dataset.py          # Flickr30k dataset loader
├── utils/
│   ├── __init__.py
│   ├── tokenizer_utils.py  # BPE tokenizer utilities
│   └── training_utils.py   # Training and validation functions
├── config.py               # Configuration management
├── train.py               # Main training script
├── inference.py           # Inference script
├── requirements.txt       # Python dependencies
├── .gitignore            # Git exclusions
├── LICENSE               # MIT License
└── __init__.py           # Package initialization
```

## Model Architecture

### Image Encoder (CLIP)

- Base: OpenAI's CLIP ViT-B/32
- Modifications:
  - Last transformer block unfrozen for fine-tuning
  - Final layer norm and projection unfrozen
  - Conservative learning rate (5e-7) to prevent catastrophic forgetting

### Caption Decoder (Transformer)

- Multi-layer transformer decoder architecture
- Components per layer:
  1. **Masked Self-Attention**: Prevents looking at future tokens
  2. **Cross-Attention**: Attends to image features
  3. **Feed-Forward Network**: 2x expansion with ReLU
  4. **Layer Normalization**: After each sub-layer
  5. **Residual Connections**: Skip connections throughout

### Tokenization

- BPE (Byte-Pair Encoding) tokenizer
- Vocabulary size: 5000 tokens
- Special tokens: `<PAD>`, `<START>`, `<END>`, `<UNK>`

## Configuration

### Global vs. Spatial Features

**Global Features** (default):
- Uses CLIP's pooled image representation
- Single 512-dimensional vector per image
- Faster training, lower memory usage

**Spatial Features** (`--spatial` flag):
- Preserves spatial information from image patches
- ~50 vectors per image (7×7 grid + CLS token)
- Better for spatially-grounded captions

### Customization

Modify `config.py` to adjust:
- Model architecture (layers, heads, dimensions)
- Training hyperparameters
- Data splits and augmentation
- Checkpoint locations

##  Results

Performance metrics on Flickr30k:

| Configuration | Val Loss | Parameters (trainable) |
|--------------|----------|------------------------|
| Global Features | ~2.1 | ~8.5M (decoder) + ~3M (CLIP) |
| Spatial Features | ~2.0 | ~8.5M (decoder) + ~3M (CLIP) |

*Note: Results may vary based on training duration and hyperparameters*

### Sample Captions

```
Image: park_dog.jpg
Caption: a dog is running through a grassy field

Image: beach_sunset.jpg  
Caption: a person standing on a beach at sunset

Image: city_street.jpg
Caption: a crowd of people walking down a busy street
```

## Technical Details

### Training Optimizations

- **Mixed Learning Rates**: Decoder (1e-4) and CLIP (5e-7) have separate learning rates
- **Warmup Schedule**: 3-epoch linear warmup prevents early instability
- **Gradient Clipping**: Maximum norm of 1.0 prevents exploding gradients
- **Label Smoothing**: 0.1 smoothing reduces overconfidence
- **Early Stopping**: Patience of 10 epochs with minimum improvement delta

### Memory Management

- **Pin Memory**: Faster CPU-to-GPU transfers
- **Multi-Worker Loading**: 16 workers for data loading
- **Batch Size**: 256 (adjust based on GPU memory)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

##  License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI for the CLIP model
- Hugging Face for the tokenizers library
- PyTorch team for the deep learning framework
- Flickr30k dataset creators

## Contact

For questions or feedback, please open an issue on GitHub or contact [your-email@example.com]

## 🔗 References

- [CLIP Paper](https://arxiv.org/abs/2103.00020) - Learning Transferable Visual Models From Natural Language Supervision
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [Flickr30k Dataset](http://shannon.cs.illinois.edu/DenotationGraph/)

---

**Note**: This project is for educational and research purposes. Please ensure you comply with the dataset licenses and model usage terms.
