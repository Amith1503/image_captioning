"""
Flickr30k dataset module.

This module provides a PyTorch Dataset implementation for the Flickr30k dataset
with support for BPE tokenization and CLIP preprocessing.
"""

import os
import csv
import torch
from torch.utils.data import Dataset
from PIL import Image
import clip
from tokenizers import Tokenizer
from typing import Tuple, List


class Flickr30kDataset(Dataset):
    """
    PyTorch Dataset for Flickr30k image captioning.
    
    This dataset loads images and their corresponding captions from the Flickr30k
    dataset, applies CLIP preprocessing to images, and tokenizes captions using
    a BPE tokenizer.
    
    Args:
        captions_file: Path to the CSV file containing captions
        images_dir: Directory containing the image files
        tokenizer: BPE tokenizer instance
        max_caption_len: Maximum length for captions (will truncate longer captions)
        device: Device for CLIP preprocessing (typically "cpu" for data loading)
        
    Attributes:
        captions: List of caption strings
        image_paths: List of image file paths
        tokenizer: BPE tokenizer
        preprocess: CLIP image preprocessing transform
    """
    
    def __init__(
        self,
        captions_file: str,
        images_dir: str,
        tokenizer: Tokenizer,
        max_caption_len: int = 50,
        device: str = "cpu"
    ):
        self.captions = []
        self.image_paths = []
        self.max_caption_len = max_caption_len
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.token_to_id("<PAD>")
        self.start_token_id = tokenizer.token_to_id("<START>")
        self.end_token_id = tokenizer.token_to_id("<END>")

        # Read caption file
        self._load_captions(captions_file, images_dir)

        # Load preprocessing on CPU to avoid CUDA issues in DataLoader workers
        _, self.preprocess = clip.load("ViT-B/32", device="cpu")

    def _load_captions(self, captions_file: str, images_dir: str) -> None:
        """
        Load captions from CSV file and verify image paths.
        
        Args:
            captions_file: Path to the CSV file
            images_dir: Directory containing images
        """
        with open(captions_file, 'r') as f:
            reader = csv.reader(f, delimiter='|')
            next(reader)  # Skip header

            for row in reader:
                if len(row) < 3:
                    continue

                img_name = row[0].strip()
                caption = row[2].strip()

                img_path = os.path.join(images_dir, img_name)
                if not os.path.exists(img_path):
                    continue

                self.captions.append(caption)
                self.image_paths.append(img_path)

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.captions)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (preprocessed_image, tokenized_caption)
            - preprocessed_image: Tensor of shape (3, H, W)
            - tokenized_caption: Tensor of shape (seq_len,)
        """
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        image = self.preprocess(image)

        caption = self.captions[idx]
        # Tokenize with BPE
        encoding = self.tokenizer.encode(caption.lower())
        ids = [self.start_token_id] + encoding.ids + [self.end_token_id]

        # Truncate if too long
        if len(ids) > self.max_caption_len:
            ids = ids[:self.max_caption_len-1] + [self.end_token_id]

        return image, torch.tensor(ids, dtype=torch.long)

    def collate_fn(self, batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Collate function for DataLoader to handle variable-length captions.
        
        Args:
            batch: List of (image, caption) tuples
            
        Returns:
            Tuple of (images, padded_captions, lengths)
            - images: Tensor of shape (batch_size, 3, H, W)
            - padded_captions: Tensor of shape (batch_size, max_len)
            - lengths: Tensor of shape (batch_size,)
        """
        images, captions = zip(*batch)
        images = torch.stack(images, dim=0)

        lengths = [len(cap) for cap in captions]
        max_length = max(lengths)

        padded = torch.full(
            (len(captions), max_length), 
            self.pad_token_id, 
            dtype=torch.long
        )

        for i, cap in enumerate(captions):
            padded[i, :lengths[i]] = cap

        return images, padded, torch.tensor(lengths, dtype=torch.long)
