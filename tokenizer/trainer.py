"""
BPE Tokenizer Trainer.

Trains a Byte-Pair Encoding tokenizer on conversation + code data
using HuggingFace's tokenizers library for speed.
"""

import os
import json
from pathlib import Path
from typing import List, Iterator

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors


# Special tokens used by LiquidFormer
SPECIAL_TOKENS = [
    "[PAD]",      # Padding
    "[BOS]",      # Beginning of sequence
    "[EOS]",      # End of sequence
    "[UNK]",      # Unknown token
    "[USER]",     # User turn marker
    "[ASSISTANT]",# Assistant turn marker
    "[CODE]",     # Code block start
    "[/CODE]",    # Code block end
    "[SYSTEM]",   # System prompt marker
]

# Token IDs (must match order in SPECIAL_TOKENS)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
CODE_ID = 6
CODE_END_ID = 7
SYSTEM_ID = 8


def train_tokenizer(
    data_files: List[str] = None,
    data_iterator: Iterator[str] = None,
    vocab_size: int = 32000,
    min_frequency: int = 2,
    save_path: str = "tokenizer/tokenizer.json",
) -> Tokenizer:
    """
    Train a BPE tokenizer from text files or an iterator.

    Args:
        data_files: list of text file paths to train on
        data_iterator: iterator yielding text strings (alternative to files)
        vocab_size: vocabulary size
        min_frequency: minimum token frequency to keep
        save_path: where to save the trained tokenizer

    Returns:
        Trained Tokenizer object
    """
    # Initialize BPE model
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

    # Pre-tokenizer: split on whitespace + punctuation + digits
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # Decoder (must match pre-tokenizer)
    tokenizer.decoder = decoders.ByteLevel()

    # Post-processor: add BOS/EOS
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] [BOS] $B [EOS]",
        special_tokens=[
            ("[BOS]", BOS_ID),
            ("[EOS]", EOS_ID),
        ],
    )

    # Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # Train
    print(f"Training BPE tokenizer (vocab_size={vocab_size})...")
    if data_files:
        tokenizer.train(data_files, trainer)
    elif data_iterator:
        tokenizer.train_from_iterator(data_iterator, trainer)
    else:
        raise ValueError("Must provide either data_files or data_iterator")

    # Enable padding
    tokenizer.enable_padding(pad_id=PAD_ID, pad_token="[PAD]")

    # Save
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    tokenizer.save(save_path)
    print(f"Tokenizer saved to {save_path}")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")

    return tokenizer


def quick_train_from_texts(texts: List[str], vocab_size: int = 32000, save_path: str = "tokenizer/tokenizer.json"):
    """
    Convenience: train tokenizer directly from a list of strings.
    """
    return train_tokenizer(
        data_iterator=iter(texts),
        vocab_size=vocab_size,
        save_path=save_path,
    )


if __name__ == "__main__":
    # Quick test with sample data
    sample_texts = [
        "[USER] Hello, how are you? [ASSISTANT] I'm doing well, thanks for asking!",
        "[USER] Can you write a Python function? [ASSISTANT] [CODE] def hello(): print('Hello!') [/CODE]",
        "def fibonacci(n):\n    if n <= 1: return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "The quick brown fox jumps over the lazy dog.",
    ] * 100  # Repeat for minimum training data

    tokenizer = quick_train_from_texts(sample_texts, vocab_size=1000, save_path="tokenizer/test_tokenizer.json")

    # Test encoding
    test = "[USER] Write a hello world function [ASSISTANT] [CODE] def hello(): print('hello') [/CODE]"
    encoded = tokenizer.encode(test)
    print(f"\nTest encoding:")
    print(f"  Input:  {test}")
    print(f"  Tokens: {encoded.tokens[:20]}...")
    print(f"  IDs:    {encoded.ids[:20]}...")
    decoded = tokenizer.decode(encoded.ids)
    print(f"  Decoded: {decoded}")
