"""
Data Preprocessing.

Cleans, formats, and chunks text data for training.
Handles both conversation and code formats.
"""

import json
import os
import re
from typing import List, Iterator, Tuple, Optional


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    # Normalize whitespace (but preserve code indentation)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    # Remove null bytes and other control chars (except newlines/tabs)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    # Normalize multiple blank lines to max 2
    text = re.sub(r'\n{4,}', '\n\n\n', text)
    return text.strip()


def format_conversation(messages: List[dict]) -> str:
    """
    Format a multi-turn conversation for training.
    
    Input: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    Output: "[USER] ... [ASSISTANT] ..."
    """
    parts = []
    for msg in messages:
        role = msg.get("role", "").lower()
        content = clean_text(msg.get("content", ""))
        if not content:
            continue
        if role in ("user", "prompter", "human"):
            parts.append(f"[USER] {content}")
        elif role in ("assistant", "bot", "chatbot"):
            parts.append(f"[ASSISTANT] {content}")
        elif role == "system":
            parts.append(f"[SYSTEM] {content}")
    return " ".join(parts)


def format_code(code: str, language: str = "") -> str:
    """Format code for training."""
    code = clean_text(code)
    if not code:
        return ""
    return f"[CODE] {code} [/CODE]"


def chunk_texts(
    texts: Iterator[str],
    tokenizer,
    max_length: int = 2048,
    overlap: int = 128,
) -> Iterator[List[int]]:
    """
    Tokenize and chunk texts into fixed-length sequences.
    
    Uses sequence packing: concatenates all texts with EOS separators,
    then splits into chunks of max_length. This is more efficient than
    padding each sequence individually.
    
    Args:
        texts: iterator of text strings
        tokenizer: LiquidTokenizer instance
        max_length: target sequence length
        overlap: how much sequences overlap (for context continuity)
        
    Yields:
        Lists of token IDs, each of length max_length
    """
    buffer = []
    eos_id = tokenizer.eos_id

    for text in texts:
        if not text.strip():
            continue
        # Encode without adding BOS/EOS (we add EOS as separator)
        ids = tokenizer.encode(text, add_special_tokens=True)
        buffer.extend(ids)

        # Yield full chunks from buffer
        while len(buffer) >= max_length:
            yield buffer[:max_length]
            buffer = buffer[max_length - overlap:]

    # Yield final partial chunk if substantial
    if len(buffer) > max_length // 4:
        # Pad to max_length
        buffer.extend([tokenizer.pad_id] * (max_length - len(buffer)))
        yield buffer[:max_length]


def load_jsonl_texts(file_path: str) -> Iterator[str]:
    """Load texts from a JSONL file."""
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                text = item.get("text", "")
                if text:
                    yield text
            except json.JSONDecodeError:
                continue


def prepare_training_data(
    data_files: List[str],
    tokenizer,
    max_length: int = 2048,
    output_dir: str = "data/processed",
) -> str:
    """
    Process raw data files into chunked, tokenized binary files for training.
    
    Args:
        data_files: list of JSONL file paths
        tokenizer: LiquidTokenizer instance
        max_length: sequence length
        output_dir: where to save processed data
        
    Returns:
        Path to the processed data file
    """
    import numpy as np

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "train.bin")

    all_chunks = []

    for data_file in data_files:
        print(f"Processing: {data_file}")
        texts = load_jsonl_texts(data_file)
        chunks = list(chunk_texts(texts, tokenizer, max_length=max_length))
        all_chunks.extend(chunks)
        print(f"  Generated {len(chunks)} chunks of length {max_length}")

    # Save as memory-mapped numpy array for fast loading
    if all_chunks:
        data = np.array(all_chunks, dtype=np.uint16)
        data.tofile(output_path)
        print(f"\nSaved {len(all_chunks)} sequences to {output_path}")
        print(f"Total tokens: {len(all_chunks) * max_length:,}")

        # Save metadata
        meta = {
            "num_sequences": len(all_chunks),
            "seq_length": max_length,
            "total_tokens": len(all_chunks) * max_length,
            "source_files": data_files,
        }
        meta_path = os.path.join(output_dir, "meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    return output_path
