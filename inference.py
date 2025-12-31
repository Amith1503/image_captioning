"""
Inference script for generating captions from images.

This script loads a trained model and generates captions for images.

Usage:
    python inference.py --image path/to/image.jpg [--checkpoint path/to/checkpoint.pth]
    python inference.py --image_dir path/to/images/ [--checkpoint path/to/checkpoint.pth]
"""

import os
import argparse
import torch
from PIL import Image
from pathlib import Path
from typing import List

from config import TrainingConfig, get_spatial_config
from models import ClipEncoder, CaptionTransformer
from utils.tokenizer_utils import build_or_load_tokenizer, decode_caption


def load_model_from_checkpoint(checkpoint_path: str, device: str = "cuda"):
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        
    Returns:
        Tuple of (clip_encoder, transformer_decoder, tokenizer, config)
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Determine if spatial features were used
    checkpoint_dir = os.path.dirname(checkpoint_path)
    spatial_features = "spatial" in checkpoint_dir.lower()
    
    # Load configuration
    if spatial_features:
        config = get_spatial_config()
    else:
        config = TrainingConfig()
    
    # Override checkpoint_dir to match the actual checkpoint location
    config.checkpoint_dir = checkpoint_dir
    
    # Load tokenizer
    tokenizer, vocab_size = build_or_load_tokenizer(
        tokenizer_path=config.tokenizer_path
    )
    
    # Initialize models
    clip_encoder = ClipEncoder(
        model_name=config.clip_model_name,
        device=device,
        spatial_features=spatial_features
    ).to(device)
    
    transformer_decoder = CaptionTransformer(
        vocab_size=vocab_size,
        embed_dim=config.embed_dim,
        max_length=config.max_caption_length,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout
    ).to(device)
    
    # Load weights
    clip_encoder.load_state_dict(checkpoint['clip_state_dict'])
    transformer_decoder.load_state_dict(checkpoint['model_state_dict'])
    
    # Set to evaluation mode
    clip_encoder.eval()
    transformer_decoder.eval()
    
    epoch = checkpoint.get('epoch', 'unknown')
    val_loss = checkpoint.get('val_loss', 'unknown')
    print(f"✓ Loaded model from epoch {epoch} with val_loss {val_loss}")
    
    return clip_encoder, transformer_decoder, tokenizer, config


def generate_caption_for_image(
    image_path: str,
    clip_encoder: ClipEncoder,
    transformer_decoder: CaptionTransformer,
    tokenizer,
    device: str = "cuda",
    spatial_features: bool = False
) -> str:
    """
    Generate caption for a single image.
    
    Args:
        image_path: Path to image file
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        tokenizer: BPE tokenizer
        device: Device to run inference on
        spatial_features: Whether model uses spatial features
        
    Returns:
        Generated caption string
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image = clip_encoder.preprocess(image).unsqueeze(0).to(device)
    
    # Extract image features
    with torch.no_grad():
        img_features = clip_encoder(image).float()
        
        # Remove CLS token if using spatial features
        if spatial_features and len(img_features.shape) == 3:
            img_features = img_features[:, 1:, :]
        
        # Generate caption
        start_token_id = tokenizer.token_to_id("<START>")
        end_token_id = tokenizer.token_to_id("<END>")
        
        generated_ids = transformer_decoder.generate(
            img_features,
            start_token_id=start_token_id,
            end_token_id=end_token_id,
            max_seq_length=50
        )
        
        # Decode caption
        caption_ids = generated_ids[0].cpu().tolist()
        caption = decode_caption(tokenizer, caption_ids, skip_special_tokens=True)
    
    return caption


def generate_captions_batch(
    image_paths: List[str],
    clip_encoder: ClipEncoder,
    transformer_decoder: CaptionTransformer,
    tokenizer,
    device: str = "cuda",
    spatial_features: bool = False
) -> List[str]:
    """
    Generate captions for multiple images.
    
    Args:
        image_paths: List of image file paths
        clip_encoder: CLIP encoder model
        transformer_decoder: Transformer decoder model
        tokenizer: BPE tokenizer
        device: Device to run inference on
        spatial_features: Whether model uses spatial features
        
    Returns:
        List of generated caption strings
    """
    captions = []
    
    for image_path in image_paths:
        try:
            caption = generate_caption_for_image(
                image_path,
                clip_encoder,
                transformer_decoder,
                tokenizer,
                device,
                spatial_features
            )
            captions.append(caption)
            print(f"✓ {os.path.basename(image_path)}: {caption}")
        except Exception as e:
            print(f"✗ Error processing {image_path}: {e}")
            captions.append("")
    
    return captions


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Generate captions for images')
    parser.add_argument('--image', type=str, help='Path to a single image')
    parser.add_argument('--image_dir', type=str, help='Path to directory of images')
    parser.add_argument('--checkpoint', type=str, 
                        default='chkpt_unfrozen_clip_bpe/best_transformer_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to run inference on')
    args = parser.parse_args()

    # Validate arguments
    if not args.image and not args.image_dir:
        parser.error("Must provide either --image or --image_dir")
    
    if args.image and args.image_dir:
        parser.error("Cannot provide both --image and --image_dir")
    
    # Check device availability
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️ CUDA not available, falling back to CPU")
        device = 'cpu'

    # Load model
    clip_encoder, transformer_decoder, tokenizer, config = load_model_from_checkpoint(
        args.checkpoint, device
    )
    
    spatial_features = config.spatial_features

    # Generate captions
    if args.image:
        # Single image
        print(f"\n📸 Generating caption for: {args.image}")
        caption = generate_caption_for_image(
            args.image,
            clip_encoder,
            transformer_decoder,
            tokenizer,
            device,
            spatial_features
        )
        print(f"\n💬 Caption: {caption}\n")
    
    elif args.image_dir:
        # Directory of images
        image_dir = Path(args.image_dir)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        image_paths = [
            str(p) for p in image_dir.iterdir() 
            if p.suffix.lower() in image_extensions
        ]
        
        if not image_paths:
            print(f"No images found in {args.image_dir}")
            return
        
        print(f"\n📸 Generating captions for {len(image_paths)} images...\n")
        captions = generate_captions_batch(
            image_paths,
            clip_encoder,
            transformer_decoder,
            tokenizer,
            device,
            spatial_features
        )
        
        # Save results
        output_file = image_dir / "generated_captions.txt"
        with open(output_file, 'w') as f:
            for img_path, caption in zip(image_paths, captions):
                f.write(f"{os.path.basename(img_path)}: {caption}\n")
        
        print(f"\n✓ Saved captions to {output_file}")


if __name__ == "__main__":
    main()
