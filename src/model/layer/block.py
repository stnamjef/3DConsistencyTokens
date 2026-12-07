import torch
import torch.nn as nn

from typing import Callable
from timm.layers import DropPath
from torch.utils.checkpoint import checkpoint

from .mlp import MLP
from .attention import (
    SelfAttention,
    CrossAttention,
    VarlenSelfAttention,
    VarlenCrossAttention,
)


# attention_mode -> (has_self_attention, cross_attention_mode)
#   cross_attention_mode: "none" | "uni" (x <- c only) | "bi" (also c <- x)
_ATTENTION_MODES = {
    "self-bicross": (True,  "bi"),
    "self-cross":   (True,  "uni"),
    "self":         (True,  "none"),
    "cross":        (False, "uni"),
    "bicross":      (False, "bi"),
}


class ProxyAttentionBlock(nn.Module):
    """
    Dense proxy attention block. Per-layer behavior is selected by ``attention_mode``:

        "self-bicross": SA(x) + FFN -> SA(c) + FFN -> CA(x<-c) + CA(c<-x) -> FFN(x) + FFN(c)
        "self-cross":   SA(x) + FFN -> SA(c) + FFN -> CA(x<-c) -> FFN(x)
        "self":         SA(x) + FFN -> SA(c) + FFN
        "cross":        CA(x<-c) -> FFN(x)
        "bicross":      CA(x<-c) + CA(c<-x) -> FFN(x) + FFN(c)

    Shapes:
        x: (B, V, L, D) — dense, batched.
        c: (B, N, D)    — dense, batched.

    Other flags:
        enable_multiview_attention: when SA(x) is present, x's SA spans (B, V*L, D)
                                    if True, else frame-wise (B*V, L, D).
                                    Ignored when ``attention_mode`` has no SA stage.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        qk_norm: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
        attention_mode: str = "self-cross",
        enable_checkpoint: bool = False,
        enable_multiview_attention: bool = False,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
    ):
        super().__init__()
        assert attention_mode in _ATTENTION_MODES, (
            f"attention_mode must be one of {list(_ATTENTION_MODES)}, got {attention_mode!r}"
        )
        has_sa, ca_mode = _ATTENTION_MODES[attention_mode]

        self.attention_mode = attention_mode
        self._has_sa = has_sa
        self._ca_mode = ca_mode  # "none" | "uni" | "bi"
        self.enable_checkpoint = enable_checkpoint
        self.enable_multiview_attention = enable_multiview_attention

        attn_kwargs = dict(
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        ffn_kwargs = dict(
            hidden_dim=int(dim * mlp_ratio),
            out_dim=dim,
            bias=ffn_bias,
            act_layer=act_layer,
            drop=proj_drop,
        )

        # Self-attention stage (on x and c) + paired FFNs
        if has_sa:
            self.norm_sa_x = norm_layer(dim)
            self.sa_x = SelfAttention(dim=dim, **attn_kwargs)
            self.norm_ff_sa_x = norm_layer(dim)
            self.ff_sa_x = MLP(in_dim=dim, **ffn_kwargs)

            self.norm_sa_c = norm_layer(dim)
            self.sa_c = SelfAttention(dim=dim, **attn_kwargs)
            self.norm_ff_sa_c = norm_layer(dim)
            self.ff_sa_c = MLP(in_dim=dim, **ffn_kwargs)

        # Cross-attention stage
        if ca_mode != "none":
            # x <- c (always present when CA stage exists) + paired FFN
            self.norm_ca_x = norm_layer(dim)
            self.norm_ca_c = norm_layer(dim)
            self.ca_x = CrossAttention(q_dim=dim, kv_dim=dim, **attn_kwargs)
            self.norm_ff_ca_x = norm_layer(dim)
            self.ff_ca_x = MLP(in_dim=dim, **ffn_kwargs)

            # c <- x (only for bicross variants) + paired FFN
            if ca_mode == "bi":
                self.ca_c = CrossAttention(q_dim=dim, kv_dim=dim, **attn_kwargs)
                self.norm_ff_ca_c = norm_layer(dim)
                self.ff_ca_c = MLP(in_dim=dim, **ffn_kwargs)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
    ):
        B, V, L, D = x.shape

        def _inner_forward(x, c):
            # ---- SA stage (optional) ----
            if self._has_sa:
                # SA on x (multi-view or frame-wise) + FFN
                if self.enable_multiview_attention:
                    x = x.reshape(B, V * L, D)
                    x = x + self.drop_path(self.sa_x(self.norm_sa_x(x)))
                else:
                    x = x.reshape(B * V, L, D)
                    x = x + self.drop_path(self.sa_x(self.norm_sa_x(x)))
                x = x + self.drop_path(self.ff_sa_x(self.norm_ff_sa_x(x)))

                # SA on c + FFN
                c = c + self.drop_path(self.sa_c(self.norm_sa_c(c)))
                c = c + self.drop_path(self.ff_sa_c(self.norm_ff_sa_c(c)))

            # ---- CA stage (optional) ----
            if self._ca_mode != "none":
                # Cross-attention expects (B, V*L, D) for x
                x = x.reshape(B, V * L, D)
                _x, _c = self.norm_ca_x(x), self.norm_ca_c(c)
                x = x + self.drop_path(self.ca_x(_x, _c))
                if self._ca_mode == "bi":
                    c = c + self.drop_path(self.ca_c(_c, _x))

                # FFNs paired with cross-attention
                x = x + self.drop_path(self.ff_ca_x(self.norm_ff_ca_x(x)))
                if self._ca_mode == "bi":
                    c = c + self.drop_path(self.ff_ca_c(self.norm_ff_ca_c(c)))

            x = x.reshape(B, V, L, D)
            return x, c

        if self.enable_checkpoint and x.requires_grad:
            x, c = checkpoint(_inner_forward, x, c, use_reentrant=False)
        else:
            x, c = _inner_forward(x, c)
        return x, c


class VarlenProxyAttentionBlock(nn.Module):
    """
    Varlen variant of ``ProxyAttentionBlock``. Per-layer behavior is selected by
    ``attention_mode`` (same vocabulary as ``ProxyAttentionBlock``):

        "self-bicross" | "self-cross" | "self" | "cross" | "bicross"

    Shapes:
        x: (B, V, L, D)  — dense, batched.
        c: (total_N, D)  — varlen-packed across batch (total_N = sum of per-batch N).
        cu_seqlens_q:    (B+1,) cumulative seqlens for x (each batch contributes V*L).
        cu_seqlens_k:    (B+1,) cumulative seqlens for c.

    Other flags:
        enable_multiview_attention: when SA(x) is present, x's SA spans (B, V*L, D)
                                    if True, else frame-wise (B*V, L, D).
                                    Ignored when ``attention_mode`` has no SA stage.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        qk_norm: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
        attention_mode: str = "self-cross",
        enable_checkpoint: bool = False,
        enable_multiview_attention: bool = False,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
    ):
        super().__init__()
        assert attention_mode in _ATTENTION_MODES, (
            f"attention_mode must be one of {list(_ATTENTION_MODES)}, got {attention_mode!r}"
        )
        has_sa, ca_mode = _ATTENTION_MODES[attention_mode]

        self.attention_mode = attention_mode
        self._has_sa = has_sa
        self._ca_mode = ca_mode  # "none" | "uni" | "bi"
        self.enable_checkpoint = enable_checkpoint
        self.enable_multiview_attention = enable_multiview_attention

        attn_kwargs = dict(
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        ffn_kwargs = dict(
            hidden_dim=int(dim * mlp_ratio),
            out_dim=dim,
            bias=ffn_bias,
            act_layer=act_layer,
            drop=proj_drop,
        )

        # Self-attention stage (dense SA on x, varlen SA on c) + paired FFNs
        if has_sa:
            self.norm_sa_x = norm_layer(dim)
            self.sa_x = SelfAttention(dim=dim, **attn_kwargs)
            self.norm_ff_sa_x = norm_layer(dim)
            self.ff_sa_x = MLP(in_dim=dim, **ffn_kwargs)

            self.norm_sa_c = norm_layer(dim)
            self.sa_c = VarlenSelfAttention(dim=dim, **attn_kwargs)
            self.norm_ff_sa_c = norm_layer(dim)
            self.ff_sa_c = MLP(in_dim=dim, **ffn_kwargs)

        # Varlen cross-attention stage
        if ca_mode != "none":
            # x <- c (always present when CA stage exists) + paired FFN
            self.norm_ca_x = norm_layer(dim)
            self.norm_ca_c = norm_layer(dim)
            self.ca_x = VarlenCrossAttention(q_dim=dim, kv_dim=dim, **attn_kwargs)
            self.norm_ff_ca_x = norm_layer(dim)
            self.ff_ca_x = MLP(in_dim=dim, **ffn_kwargs)

            # c <- x (only for bicross variants) + paired FFN
            if ca_mode == "bi":
                self.ca_c = VarlenCrossAttention(q_dim=dim, kv_dim=dim, **attn_kwargs)
                self.norm_ff_ca_c = norm_layer(dim)
                self.ff_ca_c = MLP(in_dim=dim, **ffn_kwargs)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,             # (B, V, L, D)
        c: torch.Tensor,             # (total_N, D)
        cu_seqlens_q: torch.Tensor,  # (B+1,)
        cu_seqlens_k: torch.Tensor,  # (B+1,)
        max_seqlen_q: int,
        max_seqlen_k: int,
    ):
        B, V, L, D = x.shape

        def _inner_forward(x, c):
            # ---- SA stage (optional) ----
            if self._has_sa:
                # SA on x (multi-view or frame-wise) + FFN
                if self.enable_multiview_attention:
                    x = x.reshape(B, V * L, D)
                    x = x + self.drop_path(self.sa_x(self.norm_sa_x(x)))
                else:
                    x = x.reshape(B * V, L, D)
                    x = x + self.drop_path(self.sa_x(self.norm_sa_x(x)))
                x = x + self.drop_path(self.ff_sa_x(self.norm_ff_sa_x(x)))

                # Varlen SA on c + FFN
                c = c + self.drop_path(self.sa_c(self.norm_sa_c(c), cu_seqlens_k, max_seqlen_k))
                c = c + self.drop_path(self.ff_sa_c(self.norm_ff_sa_c(c)))

            # ---- CA stage (optional) ----
            if self._ca_mode != "none":
                # Varlen cross-attention expects flat (total, D) for q and kv
                x = x.reshape(B * V * L, D)
                _x, _c = self.norm_ca_x(x), self.norm_ca_c(c)
                x = x + self.drop_path(self.ca_x(_x, _c, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))
                if self._ca_mode == "bi":
                    c = c + self.drop_path(self.ca_c(_c, _x, cu_seqlens_k, cu_seqlens_q, max_seqlen_k, max_seqlen_q))

                # FFNs paired with cross-attention
                x = x + self.drop_path(self.ff_ca_x(self.norm_ff_ca_x(x)))
                if self._ca_mode == "bi":
                    c = c + self.drop_path(self.ff_ca_c(self.norm_ff_ca_c(c)))

            x = x.reshape(B, V, L, D)
            return x, c

        if self.enable_checkpoint and x.requires_grad:
            x, c = checkpoint(_inner_forward, x, c, use_reentrant=False)
        else:
            x, c = _inner_forward(x, c)
        return x, c
