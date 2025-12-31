"""
Configuration management for image captioning training.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """
    Configuration class for training the image captioning model.
    
    This class uses dataclasses to provide a clean interface for managing
    all training hyperparameters and paths.
    """
    
    # Data paths
    captions_file: str = "../../flickr30k/flickr30k_images/results.csv"
    images_dir: str = "../../flickr30k/flickr30k_images/flickr30k_images"
    checkpoint_dir: str = "chkpt_unfrozen_clip_bpe"
    checkpoint_filename: str = "best_transformer_model.pth"
    tokenizer_filename: str = "bpe_tokenizer.json"
    
    # Model architecture
    clip_model_name: str = "ViT-B/32"
    embed_dim: int = 512
    max_caption_length: int = 25
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    spatial_features: bool = False
    
    # Tokenizer
    vocab_size: int = 5000
    min_frequency: int = 2
    
    # Training hyperparameters
    batch_size: int = 256
    learning_rate_decoder: float = 1e-4
    learning_rate_clip: float = 5e-7
    num_epochs: int = 500
    warmup_epochs: int = 3
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    
    # Data splits
    train_split: float = 0.8
    val_split: float = 0.1
    # test_split is automatically calculated as 1 - train_split - val_split
    
    # DataLoader
    num_workers: int = 16
    pin_memory: bool = True
    
    # Early stopping
    patience: int = 10
    min_delta: float = 0.0001
    
    # Device
    device: str = field(default_factory=lambda: "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    
    @property
    def checkpoint_path(self) -> str:
        """Full path to the checkpoint file."""
        return os.path.join(self.checkpoint_dir, self.checkpoint_filename)
    
    @property
    def tokenizer_path(self) -> str:
        """Full path to the tokenizer file."""
        return os.path.join(self.checkpoint_dir, self.tokenizer_filename)
    
    @property
    def test_split(self) -> float:
        """Calculate test split from train and val splits."""
        return 1.0 - self.train_split - self.val_split
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.train_split + self.val_split >= 1.0:
            raise ValueError(
                f"train_split ({self.train_split}) + val_split ({self.val_split}) "
                f"must be less than 1.0"
            )
        
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
    
    def to_dict(self):
        """Convert configuration to dictionary."""
        return {
            'captions_file': self.captions_file,
            'images_dir': self.images_dir,
            'checkpoint_dir': self.checkpoint_dir,
            'clip_model_name': self.clip_model_name,
            'embed_dim': self.embed_dim,
            'max_caption_length': self.max_caption_length,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'spatial_features': self.spatial_features,
            'vocab_size': self.vocab_size,
            'batch_size': self.batch_size,
            'learning_rate_decoder': self.learning_rate_decoder,
            'learning_rate_clip': self.learning_rate_clip,
            'num_epochs': self.num_epochs,
            'train_split': self.train_split,
            'val_split': self.val_split,
        }


def get_spatial_config() -> TrainingConfig:
    """
    Get configuration for training with spatial features.
    
    Returns:
        TrainingConfig instance configured for spatial features
    """
    config = TrainingConfig()
    config.spatial_features = True
    config.checkpoint_dir = "chkpt_unfrozen_clip_bpe_spatial"
    return config
