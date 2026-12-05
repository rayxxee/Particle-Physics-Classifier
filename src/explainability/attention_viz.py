"""
Attention map extraction and aggregation for the Particle Transformer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch


class AttentionVisualizer:
    """Extract and aggregate self-attention weights from the Particle Transformer."""

    def __init__(self, model_wrapper: Any) -> None:
        if getattr(model_wrapper, "model_name", "") != "transformer":
            raise ValueError("AttentionVisualizer requires a transformer model.")
        self.model_wrapper = model_wrapper

    def get_attention_maps(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Extract attention weights of shape
        (batch_size, n_layers, n_heads, seq_len, seq_len).
        """
        net = getattr(self.model_wrapper, "_net", None)
        if net is None or not getattr(self.model_wrapper, "_is_fitted", False):
            raise RuntimeError(
                "TransformerModel must be fitted/loaded before extracting attention."
            )
        if not hasattr(net, "get_attention_weights"):
            raise RuntimeError(
                "Underlying Transformer network does not expose get_attention_weights()."
            )

        X_np = (
            self.model_wrapper._to_numpy(X)
            if hasattr(X, "values")
            else np.asarray(X, dtype=np.float32)
        )
        if X_np.ndim == 1:
            X_np = X_np.reshape(1, -1)
        X_3d = self.model_wrapper._reshape_input(X_np)

        device = getattr(self.model_wrapper, "_device", None) or torch.device("cpu")
        X_tensor = torch.from_numpy(X_3d).to(device)
        net.eval()
        with torch.no_grad():
            attn_weights = net.get_attention_weights(X_tensor)
        return attn_weights.cpu().numpy().astype(np.float32)

    def aggregate_attention(self, X: pd.DataFrame | np.ndarray) -> dict[str, Any]:
        """
        Return head-averaged and overall-averaged particle attention matrix
        with token labels `[CLS, p0, p1, ...]`.
        """
        attn = self.get_attention_maps(X)  # (B, L, H, S, S)
        # Mean over batch, layers, heads -> (S, S)
        mean_matrix = attn.mean(axis=(0, 1, 2))
        last_layer_matrix = attn[:, -1].mean(axis=(0, 1))
        seq_len = mean_matrix.shape[0]
        tokens = ["CLS"] + [f"particle_{i}" for i in range(seq_len - 1)]
        return {
            "tokens": tokens,
            "mean_attention": mean_matrix.tolist(),
            "last_layer_attention": last_layer_matrix.tolist(),
            "cls_importance": mean_matrix[0, 1:].tolist(),
        }
