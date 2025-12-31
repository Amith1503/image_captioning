"""
CLIP-based image encoder module.

This module provides a fine-tunable CLIP encoder that can extract image features
for caption generation. The encoder allows unfreezing of specific layers for
task-specific fine-tuning.
"""

import torch
import torch.nn as nn
import clip
from typing import Literal


class ClipEncoder(nn.Module):
    """
    CLIP-based image encoder with selective layer unfreezing.
    
    This encoder wraps OpenAI's CLIP model and allows fine-tuning of specific layers
    while keeping the majority of the model frozen to prevent catastrophic forgetting.
    
    Args:
        model_name: Name of the CLIP model to load (e.g., "ViT-B/32", "ViT-B/16")
        device: Device to load the model on ("cuda" or "cpu")
        spatial_features: Whether to extract spatial features or global pooled features
        
    Attributes:
        model: The CLIP model instance
        preprocess: CLIP's preprocessing transform for images
    """
    
    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = "cuda",
        spatial_features: bool = False
    ):
        super().__init__()
        # Load CLIP with jit=False for fine-tuning
        self.model, self.preprocess = clip.load(model_name, device, jit=False)
        # Convert to float32 for numerical stability
        self.model = self.model.float()
        self.spatial_features = spatial_features

        # Freeze most layers
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Unfreeze the last transformer block of the visual encoder
        # CLIP's visual encoder is a Vision Transformer (ViT-B/32 has 12 blocks)
        for param in self.model.visual.transformer.resblocks[-1].parameters():
            param.requires_grad = True
            
        # Also unfreeze the final layer norm and projection
        for param in self.model.visual.ln_post.parameters():
            param.requires_grad = True
            
        if self.model.visual.proj is not None:
            # proj is a parameter, not a module, so we set requires_grad directly
            self.model.visual.proj.requires_grad = True

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract image features from input images.
        
        Args:
            image: Preprocessed image tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Image features tensor. Shape depends on spatial_features:
            - If spatial_features=False: (batch_size, embed_dim)
            - If spatial_features=True: (batch_size, n_patches + 1, embed_dim)
        """
        if not self.spatial_features:
            # Global pooled features (original implementation)
            image = image.float()
            image_features = self.model.encode_image(image)
            return image_features
        else:
            # Spatial features preserving spatial information
            x = self.model.visual.conv1(image.type(self.model.dtype))
            x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
            x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
            
            # Add class token
            x = torch.cat([
                self.model.visual.class_embedding.to(x.dtype) + 
                torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), 
                x
            ], dim=1)
            x = x + self.model.visual.positional_embedding.to(x.dtype)
            x = self.model.visual.ln_pre(x)
            
            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.model.visual.transformer(x)
            x = x.permute(1, 0, 2)  # LND -> NLD
            
            x = self.model.visual.ln_post(x)
            
            if self.model.visual.proj is not None:
                x = x @ self.model.visual.proj
            
            # x shape: (batch_size, n_patches + 1, embed_dim)
            return x

    def get_trainable_parameters(self):
        """
        Get the number of trainable parameters in the encoder.
        
        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
