"""
Text Generator for LiquidFormer.

Supports autoregressive generation with:
  - Greedy decoding
  - Top-k sampling
  - Top-p (nucleus) sampling
  - Temperature scaling
  - Repetition penalty
  - KV-cache for efficient generation
"""

import torch
import torch.nn.functional as F
from typing import Optional, List

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from architecture.liquidformer import LiquidFormer


class TextGenerator:
    """
    Autoregressive text generator using KV-cache for efficiency.
    """

    def __init__(
        self,
        model: LiquidFormer,
        tokenizer=None,
        device: str = "auto",
    ):
        self.model = model
        self.tokenizer = tokenizer

        if device == "auto":
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str = None,
        input_ids: torch.Tensor = None,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: text prompt (requires tokenizer)
            input_ids: pre-tokenized prompt tensor
            max_new_tokens: maximum tokens to generate
            temperature: randomness (0 = greedy, 1 = full sampling)
            top_k: keep top k tokens (0 = disabled)
            top_p: nucleus sampling threshold (1.0 = disabled)
            repetition_penalty: penalize repeated tokens (1.0 = disabled)
            eos_token_id: stop generation at this token
            stream: if True, print tokens as they're generated
            
        Returns:
            Generated text string (or token IDs if no tokenizer)
        """
        # Encode prompt
        if input_ids is None:
            if self.tokenizer is None:
                raise ValueError("Either provide input_ids or set a tokenizer")
            encoded_ids = self.tokenizer.encode(prompt)
            # Remove EOS token at the end of the prompt if it exists
            if encoded_ids and encoded_ids[-1] == self.tokenizer.eos_id:
                encoded_ids = encoded_ids[:-1]
            input_ids = torch.tensor(
                [encoded_ids], dtype=torch.long, device=self.device
            )
        else:
            input_ids = input_ids.to(self.device)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)

        if eos_token_id is None and self.tokenizer:
            eos_token_id = self.tokenizer.eos_id

        # Track generated token IDs for repetition penalty
        generated_ids = input_ids[0].tolist()
        kv_caches = None

        # Prefill: process the entire prompt
        logits, _, kv_caches = self.model(input_ids)

        # Generate tokens one by one
        for _ in range(max_new_tokens):
            # Get logits for the last position
            next_logits = logits[:, -1, :]  # (1, vocab_size)

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                next_logits = self._apply_repetition_penalty(
                    next_logits, generated_ids, repetition_penalty
                )

            # Apply temperature
            if temperature > 0:
                next_logits = next_logits / temperature
            else:
                # Greedy: just take argmax
                next_token = next_logits.argmax(dim=-1, keepdim=True)
                generated_ids.append(next_token[0, 0].item())
                if stream and self.tokenizer:
                    print(self.tokenizer.decode([next_token[0, 0].item()]), end="", flush=True)
                if eos_token_id and next_token[0, 0].item() == eos_token_id:
                    break
                logits, _, kv_caches = self.model(next_token, kv_caches=kv_caches)
                continue

            # Apply top-k filtering
            if top_k > 0:
                next_logits = self._top_k_filter(next_logits, top_k)

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                next_logits = self._top_p_filter(next_logits, top_p)

            # Sample
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            generated_ids.append(next_token[0, 0].item())

            # Stream output
            if stream and self.tokenizer:
                print(self.tokenizer.decode([next_token[0, 0].item()]), end="", flush=True)

            # Check for EOS
            if eos_token_id and next_token[0, 0].item() == eos_token_id:
                break

            # Next step with KV cache
            logits, _, kv_caches = self.model(next_token, kv_caches=kv_caches)

        if stream:
            print()  # Newline after streaming

        # Decode
        if self.tokenizer:
            return self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return generated_ids

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor, generated_ids: List[int], penalty: float
    ) -> torch.Tensor:
        """Reduce probability of already-generated tokens."""
        for token_id in set(generated_ids):
            if logits[0, token_id] > 0:
                logits[0, token_id] /= penalty
            else:
                logits[0, token_id] *= penalty
        return logits

    @staticmethod
    def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
        """Keep only top-k logits, set rest to -inf."""
        top_k = min(k, logits.size(-1))
        values, _ = torch.topk(logits, top_k)
        min_val = values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_val, torch.full_like(logits, float("-inf")), logits)
        return logits

    @staticmethod
    def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
        """Nucleus sampling: keep smallest set of tokens with cumulative prob >= p."""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= p
        sorted_logits[sorted_mask] = float("-inf")

        # Scatter back to original indices
        logits = logits.scatter(1, sorted_indices, sorted_logits)
        return logits
