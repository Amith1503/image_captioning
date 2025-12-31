"""
Main training script for image captioning model.

This script trains a CLIP-based image captioning model using a transformer decoder.
It supports both global and spatial image features, and uses BPE tokenization.

Usage:
    python train.py [--spatial] [--resume]
    
Arguments:
    --spatial: Use spatial features instead of global pooled features
    --resume: Resume training from checkpoint if available
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from config import TrainingConfig, get_spatial_config
from models import ClipEncoder, CaptionTransformer
from data import Flickr30kDataset
from utils import (
    build_or_load_tokenizer,
    train_epoch,
    validate_epoch,
    save_checkpoint,
    load_checkpoint
)


def setup_dataloaders(config: TrainingConfig, tokenizer):
    """
    Set up train, validation, and test data loaders.
    
    Args:
        config: Training configuration
        tokenizer: BPE tokenizer instance
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create dataset
    dataset = Flickr30kDataset(
        config.captions_file,
        config.images_dir,
        tokenizer,
        max_caption_len=config.max_caption_length,
        device="cpu"  # Always use CPU for dataset to avoid CUDA issues
    )

    # Split dataset
    total = len(dataset)
    train_size = int(config.train_split * total)
    val_size = int(config.val_split * total)
    test_size = total - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    print(f"Dataset splits - Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )

    return train_loader, val_loader, test_loader


def setup_models(config: TrainingConfig, vocab_size: int, device: str):
    """
    Set up encoder and decoder models.
    
    Args:
        config: Training configuration
        vocab_size: Size of the vocabulary
        device: Device to load models on
        
    Returns:
        Tuple of (clip_encoder, transformer_decoder)
    """
    clip_encoder = ClipEncoder(
        model_name=config.clip_model_name,
        device=device,
        spatial_features=config.spatial_features
    ).to(device)
    
    transformer_decoder = CaptionTransformer(
        vocab_size=vocab_size,
        embed_dim=config.embed_dim,
        max_length=config.max_caption_length,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout
    ).to(device)

    print(" Models initialized")
    print(f"Transformer Decoder parameters: "
          f"{transformer_decoder.get_total_parameters():,}")
    print(f"CLIP Encoder parameters (trainable): "
          f"{clip_encoder.get_trainable_parameters():,}")

    return clip_encoder, transformer_decoder


def setup_optimizer(config: TrainingConfig, clip_encoder, transformer_decoder):
    """
    Set up optimizer with different learning rates for encoder and decoder.
    
    Args:
        config: Training configuration
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        
    Returns:
        Optimizer instance
    """
    # Store initial learning rates for warmup
    optimizer = torch.optim.Adam([
        {
            'params': transformer_decoder.parameters(),
            'lr': config.learning_rate_decoder,
            'initial_lr': config.learning_rate_decoder
        },
        {
            'params': filter(lambda p: p.requires_grad, clip_encoder.parameters()),
            'lr': config.learning_rate_clip,
            'initial_lr': config.learning_rate_clip
        }
    ])
    
    return optimizer


def main():
    """Main training function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train image captioning model')
    parser.add_argument('--spatial', action='store_true',
                        help='Use spatial features instead of global features')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from checkpoint if available')
    args = parser.parse_args()

    # Disable tokenizers parallelism to avoid fork issues with DataLoader
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Load configuration
    config = get_spatial_config() if args.spatial else TrainingConfig()
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config.device = device
    print(f"Using device: {device}")

    # Build or load tokenizer
    tokenizer, vocab_size = build_or_load_tokenizer(
        tokenizer_path=config.tokenizer_path,
        captions_file=config.captions_file,
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency
    )

    # Setup data loaders
    train_loader, val_loader, test_loader = setup_dataloaders(config, tokenizer)

    # Setup models
    clip_encoder, transformer_decoder = setup_models(config, vocab_size, device)

    # Setup optimizer
    optimizer = setup_optimizer(config, clip_encoder, transformer_decoder)

    # Setup loss criterion
    pad_token_id = tokenizer.token_to_id("<PAD>")
    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_token_id,
        label_smoothing=config.label_smoothing
    )

    # Training state
    best_val_loss = float('inf')
    start_epoch = 0
    patience_counter = 0

    # Load checkpoint if resuming and checkpoint exists
    if args.resume and os.path.exists(config.checkpoint_path):
        checkpoint = load_checkpoint(
            config.checkpoint_path,
            clip_encoder,
            transformer_decoder,
            optimizer,
            device
        )
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))

    # Calculate warmup steps
    warmup_steps = len(train_loader) * config.warmup_epochs

    # Training loop
    end_epoch = start_epoch + config.num_epochs
    
    print(f"\n Training Configuration:")
    print(f"   Model: {config.clip_model_name}")
    print(f"   Spatial features: {config.spatial_features}")
    print(f"   Batch size: {config.batch_size}")
    print(f"   Learning rates: Decoder={config.learning_rate_decoder}, "
          f"CLIP={config.learning_rate_clip}")
    print(f"   Training for {config.num_epochs} epochs "
          f"(from {start_epoch} to {end_epoch})")
    print(f"   Checkpoint directory: {config.checkpoint_dir}\n")

    for epoch in range(start_epoch, end_epoch):
        # Training
        current_global_step = epoch * len(train_loader)
        avg_train_loss, train_nan_count = train_epoch(
            clip_encoder=clip_encoder,
            transformer_decoder=transformer_decoder,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=end_epoch,
            warmup_steps=warmup_steps,
            current_global_step=current_global_step,
            max_grad_norm=config.max_grad_norm,
            spatial_features=config.spatial_features
        )

        # Validation
        avg_val_loss, val_nan_count = validate_epoch(
            clip_encoder=clip_encoder,
            transformer_decoder=transformer_decoder,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            spatial_features=config.spatial_features
        )

        current_lr = optimizer.param_groups[0]['lr']

        # Logging
        nan_info = ""
        if train_nan_count > 0 or val_nan_count > 0:
            nan_info = f" [Train NaN: {train_nan_count}, Val NaN: {val_nan_count}]"
        
        print(f"Epoch {epoch+1}/{end_epoch} - "
              f"Train Loss: {avg_train_loss:.4f}, "
              f"Val Loss: {avg_val_loss:.4f}, "
              f"LR: {current_lr:.6f}{nan_info}")

        # Save best model
        if avg_val_loss < best_val_loss - config.min_delta:
            best_val_loss = avg_val_loss
            patience_counter = 0
            save_checkpoint(
                checkpoint_path=config.checkpoint_path,
                epoch=epoch,
                clip_encoder=clip_encoder,
                transformer_decoder=transformer_decoder,
                optimizer=optimizer,
                val_loss=avg_val_loss,
                vocab_size=vocab_size,
                config=config.to_dict()
            )
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter}/{config.patience} epochs")
            
            if patience_counter >= config.patience:
                print(f"\n Early stopping triggered! "
                      f"No improvement for {config.patience} epochs.")
                print(f"Best validation loss: {best_val_loss:.4f}")
                break

    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
