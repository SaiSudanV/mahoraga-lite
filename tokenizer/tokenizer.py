"""
Tokenizer Wrapper.

Provides a clean interface around the HuggingFace tokenizer
for encoding/decoding with LiquidFormer's special tokens.
"""

import os
from typing import List, Optional, Union
from tokenizers import Tokenizer as HFTokenizer

from .trainer import (
    SPECIAL_TOKENS, PAD_ID, BOS_ID, EOS_ID, UNK_ID,
    USER_ID, ASSISTANT_ID, CODE_ID, CODE_END_ID, SYSTEM_ID,
)


class LiquidTokenizer:
    """
    Tokenizer wrapper for LiquidFormer.
    
    Handles:
      - Encoding text to token IDs
      - Decoding token IDs back to text
      - Conversation formatting ([USER] / [ASSISTANT] turns)
      - Code block formatting ([CODE] ... [/CODE])
    """

    def __init__(self, tokenizer_path: str = "tokenizer/tokenizer.json"):
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(
                f"Tokenizer not found at {tokenizer_path}. "
                f"Train one first with: python -m tokenizer.trainer"
            )
        self.tokenizer = HFTokenizer.from_file(tokenizer_path)
        self._pad_id = PAD_ID
        self._bos_id = BOS_ID
        self._eos_id = EOS_ID
        self._unk_id = UNK_ID

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """Encode text to token IDs."""
        encoded = self.tokenizer.encode(text)
        ids = encoded.ids

        if max_length and len(ids) > max_length:
            ids = ids[:max_length]
            # Ensure EOS at end
            if add_special_tokens:
                ids[-1] = self._eos_id

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        if skip_special_tokens:
            ids = [i for i in ids if i not in {self._pad_id, self._bos_id, self._eos_id}]
        return self.tokenizer.decode(ids)

    def encode_batch(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
    ) -> List[List[int]]:
        """Encode multiple texts."""
        return [self.encode(t, max_length=max_length) for t in texts]

    def format_conversation(self, turns: List[dict]) -> str:
        """
        Format a conversation into the training format.
        
        Args:
            turns: list of {"role": "user"|"assistant"|"system", "content": "..."}
            
        Returns:
            Formatted string ready for tokenization.
        """
        parts = []
        for turn in turns:
            role = turn["role"].lower()
            content = turn["content"]

            if role == "user":
                parts.append(f"[USER] {content}")
            elif role == "assistant":
                parts.append(f"[ASSISTANT] {content}")
            elif role == "system":
                parts.append(f"[SYSTEM] {content}")

        return " ".join(parts)

    def format_code(self, code: str, language: str = "") -> str:
        """Format code for tokenization."""
        return f"[CODE] {code} [/CODE]"
