"""
Training utilities for the image captioning model.

This module provides functions for training, validation, and checkpoint management.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Tuple, Optional


def train_epoch(
    clip_encoder: nn.Module,
    transformer_decoder: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epoch: int,
    total_epochs: int,
    warmup_steps: Optional[int] = None,
    current_global_step: int = 0,
    max_grad_norm: float = 1.0,
    spatial_features: bool = False
) -> Tuple[float, int]:
    """
    Train for one epoch.
    
    Args:
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        train_loader: Training data loader
        optimizer: Optimizer instance
        criterion: Loss criterion
        device: Device to train on
        epoch: Current epoch number
        total_epochs: Total number of epochs
        warmup_steps: Number of warmup steps for learning rate
        current_global_step: Current global training step
        max_grad_norm: Maximum gradient norm for clipping
        spatial_features: Whether using spatial features
        
    Returns:
        Tuple of (average_loss, nan_count)
    """
    clip_encoder.train()
    transformer_decoder.train()

    total_loss = 0.0
    nan_count = 0

    for batch_idx, (images, captions, lengths) in enumerate(
        tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")
    ):
        images = images.to(device)
        input_captions = captions[:, :-1].to(device)
        target_captions = captions[:, 1:].to(device)

        # Get image features
        image_features = clip_encoder(images).float()
        
        # Remove CLS token if using spatial features
        if spatial_features and len(image_features.shape) == 3:
            image_features = image_features[:, 1:, :]

        optimizer.zero_grad()

        # Forward pass
        outputs = transformer_decoder(input_captions, image_features, teacher_forcing=True)

        # Calculate loss
        B, T, V = outputs.size()
        loss = criterion(outputs.reshape(-1, V), target_captions.reshape(-1))

        # Check for NaN
        if torch.isnan(loss) or torch.isinf(loss):
            nan_count += 1
            continue
            
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(transformer_decoder.parameters(), max_grad_norm)
        torch.nn.utils.clip_grad_norm_(clip_encoder.parameters(), max_grad_norm)

        optimizer.step()
        
        # Warmup scheduler
        if warmup_steps is not None:
            step = current_global_step + batch_idx
            if step < warmup_steps:
                warmup_factor = (step + 1) / warmup_steps
                for param_group in optimizer.param_groups:
                    base_lr = param_group.get('initial_lr', param_group['lr'])
                    param_group['lr'] = base_lr * warmup_factor

        total_loss += loss.item()

    avg_loss = total_loss / max(len(train_loader) - nan_count, 1)
    return avg_loss, nan_count


def validate_epoch(
    clip_encoder: nn.Module,
    transformer_decoder: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: str,
    spatial_features: bool = False
) -> Tuple[float, int]:
    """
    Validate for one epoch.
    
    Args:
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        val_loader: Validation data loader
        criterion: Loss criterion
        device: Device to validate on
        spatial_features: Whether using spatial features
        
    Returns:
        Tuple of (average_loss, nan_count)
    """
    clip_encoder.eval()
    transformer_decoder.eval()
    
    total_loss = 0.0
    nan_count = 0
    
    with torch.no_grad():
        for images, captions, lengths in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            input_captions = captions[:, :-1].to(device)
            target_captions = captions[:, 1:].to(device)

            # Get image features
            img_features = clip_encoder(images).float()
            
            # Remove CLS token if using spatial features
            if spatial_features and len(img_features.shape) == 3:
                img_features = img_features[:, 1:, :]
                
            outputs = transformer_decoder(input_captions, img_features)

            # Calculate loss
            B, T, V = outputs.size()
            loss = criterion(outputs.reshape(-1, V), target_captions.reshape(-1))
            
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
            else:
                total_loss += loss.item()

    avg_loss = total_loss / max(len(val_loader) - nan_count, 1)
    return avg_loss, nan_count


def save_checkpoint(
    checkpoint_path: str,
    epoch: int,
    clip_encoder: nn.Module,
    transformer_decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    val_loss: float,
    vocab_size: int,
    **kwargs
) -> None:
    """
    Save model checkpoint to disk.
    
    Args:
        checkpoint_path: Path where checkpoint should be saved
        epoch: Current epoch number
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        optimizer: Optimizer instance
        val_loss: Validation loss
        vocab_size: Vocabulary size
        **kwargs: Additional data to save in checkpoint
    """
    checkpoint_data = {
        'epoch': epoch,
        'model_state_dict': transformer_decoder.state_dict(),
        'clip_state_dict': clip_encoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'vocab_size': vocab_size,
        **kwargs
    }
    
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save(checkpoint_data, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path} (val_loss: {val_loss:.4f})")


def load_checkpoint(
    checkpoint_path: str,
    clip_encoder: nn.Module,
    transformer_decoder: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cuda"
) -> Dict:
    """
    Load model checkpoint from disk.
    
    Args:
        checkpoint_path: Path to checkpoint file
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        optimizer: Optimizer instance (optional)
        device: Device to load checkpoint on
        
    Returns:
        Dictionary containing checkpoint metadata
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    transformer_decoder.load_state_dict(checkpoint['model_state_dict'])
    clip_encoder.load_state_dict(checkpoint['clip_state_dict'])
    
    if optimizer is not None:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except Exception as e:
            print(f"Could not load optimizer state: {e}")
    
    epoch = checkpoint.get('epoch', 0)
    val_loss = checkpoint.get('val_loss', float('inf'))
    
    print(f"Loaded checkpoint from epoch {epoch} with val loss {val_loss:.4f}")
    
    return checkpoint
