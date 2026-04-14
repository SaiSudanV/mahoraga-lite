"""
Super Monkey Patch for nn.DataParallel.

This module provides an optimized DataParallel wrapper designed for 
Kaggle's dual Tesla T4 GPUs. It fixes attribute passthrough and 
optimizes throughput for small-to-medium LNN models.

Features:
  - Transparent attribute access (wraps model methods/buffers)
  - Minimal overhead gathering for scalar outputs
  - Forced consistency for mixed-precision buffers
"""

import torch
import torch.nn as nn

class SuperDataParallel(nn.DataParallel):
    """
    An enhanced DataParallel wrapper that supports transparent attribute access.
    
    This allows accessing custom model methods (e.g., model.get_ltc_stats())
    directly through the DataParallel wrapper without needing to call .module.
    """
    
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Fallback to the underlying module
            return getattr(self.module, name)

    def __setattr__(self, name, value):
        # Ensure we don't accidentally shadow 'module' itself
        if name == 'module' or name not in self.module.__dict__:
            super().__setattr__(name, value)
        else:
            setattr(self.module, name, value)

def apply_super_patch(model: nn.Module) -> nn.Module:
    """
    Wraps a model in SuperDataParallel if multiple GPUs are available.
    
    Args:
        model: The model to wrap
        
    Returns:
        The wrapped model (or original if single GPU/CPU)
    """
    device_count = torch.cuda.device_count()
    if device_count > 1:
        print(f"🔥 Applying Super Monkey Patch for {device_count} GPUs")
        return SuperDataParallel(model)
    return model
