"""
Transformer-based caption decoder module.

This module provides a multi-layer transformer decoder for generating captions
from image features. It uses masked self-attention and cross-attention mechanisms.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class TransformerDecoderLayer(nn.Module):
    """
    Single transformer decoder layer with self-attention and cross-attention.
    
    This layer implements the standard transformer decoder architecture with:
    1. Masked multi-head self-attention
    2. Multi-head cross-attention with image features
    3. Feed-forward network
    Each sub-layer has residual connections and layer normalization.
    
    Args:
        embed_dim: Dimension of token embeddings
        num_heads: Number of attention heads
        dropout: Dropout probability
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_mha = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_mha = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        img_features: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the decoder layer.
        
        Args:
            x: Input token embeddings of shape (batch_size, seq_len, embed_dim)
            img_features: Image features for cross-attention
            tgt_mask: Causal mask for self-attention
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        # 1. Masked Multi-Head Self-Attention
        attn_output, _ = self.self_mha(x, x, x, attn_mask=tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 2. Multi-Head Cross-Attention
        # Handle both spatial and global features
        if len(img_features.shape) == 2:
            # Global features: (batch_size, embed_dim) -> (batch_size, 1, embed_dim)
            img_features = img_features.unsqueeze(1)
        # Spatial features already have shape (batch_size, n_patches, embed_dim)
        
        cross_attn_output, _ = self.cross_mha(x, img_features, img_features)
        x = self.norm2(x + self.dropout(cross_attn_output))

        # 3. Feed-Forward Network
        ffn_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x


class CaptionTransformer(nn.Module):
    """
    Multi-layer transformer decoder for image captioning.
    
    This model generates captions autoregressively using a stack of transformer
    decoder layers. It supports both teacher forcing during training and
    autoregressive generation during inference.
    
    Args:
        vocab_size: Size of the vocabulary
        embed_dim: Dimension of token embeddings
        max_length: Maximum sequence length
        num_heads: Number of attention heads in each layer
        num_layers: Number of decoder layers
        dropout: Dropout probability
        
    Attributes:
        embed_tokens: Token embedding layer
        pos_embed: Positional embedding layer
        decoder_layers: Stack of TransformerDecoderLayer modules
        projection: Final projection layer to vocabulary
    """
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        max_length: int = 50,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.num_layers = num_layers

        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_length, embed_dim)
        self.dropout_input = nn.Dropout(dropout)

        # Stack multiple TransformerDecoderLayers
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads, dropout) 
            for _ in range(num_layers)
        ])

        self.projection = nn.Linear(embed_dim, vocab_size)

    def forward(
        self,
        captions: torch.Tensor,
        img_features: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        teacher_forcing: bool = True
    ) -> torch.Tensor:
        """
        Forward pass through the decoder.
        
        Args:
            captions: Input caption token IDs of shape (batch_size, seq_len)
            img_features: Image features from encoder
            tgt_mask: Causal mask for self-attention
            teacher_forcing: Whether using teacher forcing (unused, for compatibility)
            
        Returns:
            Logits tensor of shape (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_length = captions.shape

        # Generate positional indices
        pos = torch.arange(seq_length, device=captions.device).unsqueeze(0).expand(
            batch_size, seq_length
        )

        # Combine token and positional embeddings
        x = self.embed_tokens(captions) + self.pos_embed(pos)
        x = self.dropout_input(x)

        # Generate causal mask for masked self-attention
        if tgt_mask is None:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                seq_length, device=captions.device
            )

        # Pass through each decoder layer
        for layer in self.decoder_layers:
            x = layer(x, img_features, tgt_mask)

        # Final projection to vocabulary size
        x = self.projection(x)
        return x

    def generate(
        self,
        img_features: torch.Tensor,
        start_token_id: int = 0,
        end_token_id: int = 1,
        max_seq_length: int = 50
    ) -> torch.Tensor:
        """
        Generate captions autoregressively using greedy decoding.
        
        Args:
            img_features: Image features from encoder
            start_token_id: Token ID for sequence start
            end_token_id: Token ID for sequence end
            max_seq_length: Maximum generation length
            
        Returns:
            Generated caption token IDs of shape (batch_size, seq_len)
        """
        self.eval()
        device = img_features.device
        batch_size = img_features.size(0)

        # Initialize with start token
        generated_caption_ids = torch.full(
            (batch_size, 1), start_token_id, dtype=torch.long, device=device
        )

        for _ in range(max_seq_length - 1):
            output = self.forward(generated_caption_ids, img_features, teacher_forcing=False)
            next_token_logits = output[:, -1, :]
            next_token_ids = next_token_logits.argmax(dim=-1, keepdim=True)
            generated_caption_ids = torch.cat([generated_caption_ids, next_token_ids], dim=1)

            if (next_token_ids == end_token_id).all():
                break

        self.train()
        return generated_caption_ids

    def get_total_parameters(self) -> int:
        """
        Get the total number of parameters in the decoder.
        
        Returns:
            Total number of parameters
        """
        return sum(p.numel() for p in self.parameters())
