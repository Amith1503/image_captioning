"""
Tokenizer utilities for BPE tokenization.

This module provides functions to build or load BPE tokenizers for caption processing.
"""

import os
import csv
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from typing import List, Tuple


def build_or_load_tokenizer(
    tokenizer_path: str,
    captions_file: str = None,
    vocab_size: int = 5000,
    min_frequency: int = 2
) -> Tuple[Tokenizer, int]:
    """
    Build a new BPE tokenizer or load an existing one from disk.
    
    If the tokenizer file exists, it will be loaded. Otherwise, a new tokenizer
    will be trained on the provided captions and saved to disk.
    
    Args:
        tokenizer_path: Path where tokenizer should be saved/loaded
        captions_file: Path to CSV file containing captions (required if building new)
        vocab_size: Vocabulary size for the tokenizer
        min_frequency: Minimum frequency for BPE merges
        
    Returns:
        Tuple of (tokenizer, vocab_size)
        
    Raises:
        ValueError: If tokenizer doesn't exist and captions_file is not provided
    """
    if os.path.exists(tokenizer_path):
        print(f"Loading BPE tokenizer from {tokenizer_path}...")
        tokenizer = Tokenizer.from_file(tokenizer_path)
        vocab_size = tokenizer.get_vocab_size()
        print(f"✓ Loaded tokenizer with vocab size: {vocab_size}")
        return tokenizer, vocab_size
    
    if captions_file is None:
        raise ValueError(
            "Tokenizer not found and no captions_file provided for training"
        )
    
    print("✨ Training BPE tokenizer from scratch...")
    
    # Initialize BPE tokenizer
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = Whitespace()
    
    # Configure trainer
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<PAD>", "<START>", "<END>", "<UNK>"],
        min_frequency=min_frequency
    )
    
    # Collect all captions for training
    captions_list = _extract_captions(captions_file)
    
    print(f"Training BPE on {len(captions_list)} captions...")
    
    # Train from iterator
    tokenizer.train_from_iterator(captions_list, trainer=trainer)
    final_vocab_size = tokenizer.get_vocab_size()
    
    # Save tokenizer
    os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
    tokenizer.save(tokenizer_path)
    
    print(f"BPE tokenizer trained with vocab size: {final_vocab_size}")
    print(f"Saved tokenizer to {tokenizer_path}")
    print(f"Special tokens: "
          f"PAD={tokenizer.token_to_id('<PAD>')}, "
          f"START={tokenizer.token_to_id('<START>')}, "
          f"END={tokenizer.token_to_id('<END>')}, "
          f"UNK={tokenizer.token_to_id('<UNK>')}")
    
    return tokenizer, final_vocab_size


def _extract_captions(captions_file: str) -> List[str]:
    """
    Extract captions from a CSV file.
    
    Args:
        captions_file: Path to CSV file with captions
        
    Returns:
        List of caption strings
    """
    captions_list = []
    with open(captions_file, 'r') as f:
        reader = csv.reader(f, delimiter='|')
        next(reader)  # Skip header
        for row in reader:
            if len(row) < 3:
                continue
            captions_list.append(row[2].strip().lower())
    return captions_list


def decode_caption(
    tokenizer: Tokenizer,
    token_ids: List[int],
    skip_special_tokens: bool = True
) -> str:
    """
    Decode token IDs back to text.
    
    Args:
        tokenizer: BPE tokenizer instance
        token_ids: List of token IDs to decode
        skip_special_tokens: Whether to skip special tokens in output
        
    Returns:
        Decoded caption string
    """
    caption = tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    return caption
