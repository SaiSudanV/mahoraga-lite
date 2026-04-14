"""
PyTorch Dataset for LiquidFormer training.

Loads pre-tokenized binary data (from preprocessing.py) and serves
sequences for training with proper input/target alignment.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple


class LiquidFormerDataset(Dataset):
    """
    Memory-mapped dataset for efficient loading of pre-tokenized data.
    
    Reads from binary files created by preprocessing.prepare_training_data().
    Each sample is a pair of (input_ids, targets) where targets are
    shifted by one position for next-token prediction.
    """

    def __init__(
        self,
        data_path: str,
        seq_length: int = 2048,
        split: str = "train",
        val_ratio: float = 0.05,
    ):
        """
        Args:
            data_path: path to .bin file or directory containing train.bin
            seq_length: sequence length
            split: "train" or "val"
            val_ratio: fraction of data to use for validation
        """
        # Resolve data path
        if os.path.isdir(data_path):
            bin_path = os.path.join(data_path, "train.bin")
        else:
            bin_path = data_path

        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Data file not found: {bin_path}")

        # Memory-map the data for efficient access
        self.data = np.memmap(bin_path, dtype=np.uint16, mode='r')
        self.seq_length = seq_length
        self.n_sequences = len(self.data) // seq_length

        # Split into train/val
        n_val = max(1, int(self.n_sequences * val_ratio))
        if split == "train":
            self.start_idx = 0
            self.length = self.n_sequences - n_val
        elif split == "val":
            self.start_idx = self.n_sequences - n_val
            self.length = n_val
        else:
            raise ValueError(f"Unknown split: {split}")

        print(f"Dataset ({split}): {self.length} sequences of length {seq_length}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            input_ids: (seq_length,) tensor
            targets: (seq_length,) tensor (shifted by 1 for next-token prediction)
        """
        actual_idx = self.start_idx + idx
        start = actual_idx * self.seq_length
        end = start + self.seq_length

        # Read the sequence
        tokens = self.data[start:end].astype(np.int64)
        input_ids = torch.from_numpy(tokens)

        # Targets = input shifted by 1 (loss ignores the last prediction)
        targets = input_ids.clone()

        return input_ids, targets


def create_dataloaders(
    data_path: str,
    seq_length: int = 2048,
    batch_size: int = 4,
    num_workers: int = 2,
    val_ratio: float = 0.05,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        data_path: path to processed data
        seq_length: sequence length
        batch_size: batch size per device
        num_workers: dataloader workers
        val_ratio: validation split ratio
        
    Returns:
        (train_loader, val_loader)
    """
    train_dataset = LiquidFormerDataset(data_path, seq_length, split="train", val_ratio=val_ratio)
    val_dataset = LiquidFormerDataset(data_path, seq_length, split="val", val_ratio=val_ratio)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader
