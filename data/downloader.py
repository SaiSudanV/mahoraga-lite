"""
Dataset Downloader.

Downloads conversation and code datasets from HuggingFace Hub
and saves them locally for tokenizer training and model training.
"""

import os
import json
from typing import List, Iterator, Optional
from pathlib import Path


def download_datasets(
    data_dir: str = "data",
    conversation_datasets: Optional[List[str]] = None,
    code_datasets: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> dict:
    """
    Download datasets from HuggingFace Hub.

    Args:
        data_dir: directory to save downloaded data
        conversation_datasets: HF dataset names for conversation data
        code_datasets: HF dataset names for code data
        max_samples: limit samples per dataset (for testing)

    Returns:
        dict with paths to downloaded data files
    """
    from datasets import load_dataset

    if conversation_datasets is None:
        conversation_datasets = ["timdettmers/openassistant-guanaco"]
    if code_datasets is None:
        code_datasets = ["bigcode/the-stack-smol"]

    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    result = {"conversation": [], "code": []}

    # ── Download conversation datasets ─────────────────────────────────
    for ds_name in conversation_datasets:
        print(f"Downloading conversation dataset: {ds_name}")
        safe_name = ds_name.replace("/", "_")
        out_path = os.path.join(raw_dir, f"{safe_name}_conversations.jsonl")

        if os.path.exists(out_path):
            print(f"  Already exists: {out_path}")
            result["conversation"].append(out_path)
            continue

        try:
            ds = load_dataset(ds_name, split="train")
            count = 0
            with open(out_path, "w", encoding="utf-8") as f:
                for item in ds:
                    # Handle OpenAssistant Guanaco format
                    text = _extract_oasst_text(item) if "oasst" in ds_name.lower() or "guanaco" in ds_name.lower() else str(item)
                    if text:
                        f.write(json.dumps({"text": text, "type": "conversation"}) + "\n")
                        count += 1
                        if max_samples and count >= max_samples:
                            break

            print(f"  Saved {count} conversations to {out_path}")
            result["conversation"].append(out_path)
        except Exception as e:
            print(f"  Error downloading {ds_name}: {e}")
            print(f"  Creating placeholder for offline use...")
            _create_placeholder_conversations(out_path)
            result["conversation"].append(out_path)

    # ── Download code datasets ─────────────────────────────────────────
    for ds_name in code_datasets:
        print(f"Downloading code dataset: {ds_name}")
        safe_name = ds_name.replace("/", "_")
        out_path = os.path.join(raw_dir, f"{safe_name}_code.jsonl")

        if os.path.exists(out_path):
            print(f"  Already exists: {out_path}")
            result["code"].append(out_path)
            continue

        try:
            # The Stack: load specific languages
            languages = ["python", "javascript", "typescript"]
            count = 0
            with open(out_path, "w", encoding="utf-8") as f:
                for lang in languages:
                    try:
                        ds = load_dataset(ds_name, data_dir=lang, split="train", streaming=True)
                        for item in ds:
                            content = item.get("content", "")
                            if content and len(content) > 50:  # Skip very short files
                                f.write(json.dumps({
                                    "text": content,
                                    "type": "code",
                                    "language": lang,
                                }) + "\n")
                                count += 1
                                if max_samples and count >= max_samples:
                                    break
                    except Exception as e:
                        print(f"    Skipping {lang}: {e}")

            print(f"  Saved {count} code samples to {out_path}")
            result["code"].append(out_path)
        except Exception as e:
            print(f"  Error downloading {ds_name}: {e}")
            print(f"  Creating placeholder for offline use...")
            _create_placeholder_code(out_path)
            result["code"].append(out_path)

    return result


def _extract_oasst_text(item: dict) -> Optional[str]:
    """Extract text from OpenAssistant Guanaco format."""
    text = item.get("text", "")
    if not text:
        return None
    # Replace Guanaco special tokens with our format
    text = text.replace("### Human:", "[USER]").replace("### Assistant:", "[ASSISTANT]")
    return text.strip()


def _create_placeholder_conversations(path: str):
    """Create placeholder conversation data for offline development."""
    samples = [
        {"text": "[USER] Hello, how are you? [ASSISTANT] I'm doing well, thanks for asking! How can I help you today?", "type": "conversation"},
        {"text": "[USER] Can you explain what a neural network is? [ASSISTANT] A neural network is a computing system inspired by biological neural networks. It consists of interconnected nodes (neurons) organized in layers that process information.", "type": "conversation"},
        {"text": "[USER] Write a Python function to sort a list [ASSISTANT] [CODE] def sort_list(lst): return sorted(lst) [/CODE] This function uses Python's built-in sorted() function.", "type": "conversation"},
        {"text": "[USER] What is machine learning? [ASSISTANT] Machine learning is a subset of artificial intelligence where systems learn patterns from data without being explicitly programmed. It involves algorithms that improve through experience.", "type": "conversation"},
        {"text": "[USER] How do I read a file in Python? [ASSISTANT] [CODE] with open('filename.txt', 'r') as f: content = f.read() [/CODE] The with statement ensures the file is properly closed after reading.", "type": "conversation"},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples * 200:  # Repeat for minimum training data
            f.write(json.dumps(sample) + "\n")
    print(f"  Created placeholder with {len(samples) * 200} samples")


def _create_placeholder_code(path: str):
    """Create placeholder code data for offline development."""
    samples = [
        {"text": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n", "type": "code", "language": "python"},
        {"text": "class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, item):\n        self.items.append(item)\n    def pop(self):\n        return self.items.pop()\n    def is_empty(self):\n        return len(self.items) == 0\n", "type": "code", "language": "python"},
        {"text": "function fetchData(url) {\n    return fetch(url)\n        .then(response => response.json())\n        .catch(error => console.error(error));\n}\n", "type": "code", "language": "javascript"},
        {"text": "import numpy as np\n\ndef matrix_multiply(a, b):\n    return np.dot(a, b)\n\ndef transpose(matrix):\n    return matrix.T\n", "type": "code", "language": "python"},
        {"text": "async function processItems(items: string[]): Promise<void> {\n    for (const item of items) {\n        await process(item);\n    }\n}\n", "type": "code", "language": "typescript"},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples * 200:
            f.write(json.dumps(sample) + "\n")
    print(f"  Created placeholder with {len(samples) * 200} samples")


def text_iterator(data_files: List[str]) -> Iterator[str]:
    """
    Iterate over all text in the given JSONL data files.
    Used for tokenizer training.
    """
    for path in data_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    text = item.get("text", "")
                    if text:
                        yield text
                except json.JSONDecodeError:
                    continue


if __name__ == "__main__":
    # Download datasets (with placeholders if offline)
    result = download_datasets(max_samples=1000)
    print(f"\nDownloaded files:")
    for category, files in result.items():
        for f in files:
            size = os.path.getsize(f) / 1024
            print(f"  [{category}] {f} ({size:.1f} KB)")
