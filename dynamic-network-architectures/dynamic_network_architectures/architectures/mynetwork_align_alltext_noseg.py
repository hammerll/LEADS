"""Backward-compatible alias for legacy checkpoints.

Legacy plans/checkpoints may reference:
  dynamic_network_architectures.architectures.mynetwork_align_alltext_noseg.PlainConvUNet

This module re-exports the current implementation from LEADS.py.
"""

from .LEADS import PlainConvUNet

__all__ = ["PlainConvUNet"]
