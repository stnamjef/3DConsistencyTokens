import torch
import torch.nn as nn
import flash_attn


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.qk_norm = qk_norm
        self.attn_drop = attn_drop

        self.qkv = torch.nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.proj = torch.nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x):
        assert x.ndim == 3, "B, L, D"
        B, L, D = x.shape
        H = self.num_heads
        qkv = self.qkv(x).reshape(B, L, 3, H, D//H)
        if self.qk_norm:
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q, k = self.q_norm(q), self.k_norm(k)
            x = flash_attn.flash_attn_func(
                q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(B, L, D).to(q.dtype)
        else:
            x = flash_attn.flash_attn_qkvpacked_func(
                qkv.to(torch.bfloat16),
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(B, L, D).to(qkv.dtype)
        return self.proj_drop(self.proj(x))


class CrossAttention(nn.Module):
    def __init__(
        self,
        q_dim: int,
        kv_dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert q_dim % num_heads == 0

        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.num_heads = num_heads
        self.qk_norm = qk_norm
        self.attn_drop = attn_drop

        self.q = torch.nn.Linear(q_dim, q_dim, bias=qkv_bias)
        self.kv = torch.nn.Linear(kv_dim, q_dim * 2, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(q_dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(q_dim // num_heads) if qk_norm else nn.Identity()
        self.proj = torch.nn.Linear(q_dim, q_dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x, c):
        assert x.ndim == c.ndim == 3, "B, L, D"
        B, L1, _ = x.shape
        B, L2, _ = c.shape
        D = self.q_dim
        H = self.num_heads
        q = self.q(x).reshape(B, L1, H, D//H)
        kv = self.kv(c).reshape(B, L2, 2, H, D//H)
        if self.qk_norm:
            k, v = kv[:, :, 0], kv[:, :, 1]
            q, k = self.q_norm(q), self.k_norm(k)
            x = flash_attn.flash_attn_func(
                q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(B, L1, D).to(q.dtype)
        else:
            x = flash_attn.flash_attn_kvpacked_func(
                q.to(torch.bfloat16),
                kv.to(torch.bfloat16),
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(B, L1, D).to(q.dtype)
        return self.proj_drop(self.proj(x))


class VarlenSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.qk_norm = qk_norm
        self.attn_drop = attn_drop

        self.qkv = torch.nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.proj = torch.nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x, cu_seqlens, max_seqlen):
        assert x.ndim == 2, "L, D"
        L, D = x.shape
        H = self.num_heads
        qkv = self.qkv(x).reshape(L, 3, H, D//H)
        if self.qk_norm:
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q, k = self.q_norm(q), self.k_norm(k)
            x = flash_attn.flash_attn_varlen_func(
                q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(L, D).to(q.dtype)
        else:
            x = flash_attn.flash_attn_varlen_qkvpacked_func(
                qkv=qkv.to(torch.bfloat16),
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(L, D).to(qkv.dtype)
        return self.proj_drop(self.proj(x))


class VarlenCrossAttention(nn.Module):
    def __init__(
        self,
        q_dim: int,
        kv_dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert q_dim % num_heads == 0

        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.num_heads = num_heads
        self.qk_norm = qk_norm
        self.attn_drop = attn_drop

        self.q = torch.nn.Linear(q_dim, q_dim, bias=qkv_bias)
        self.kv = torch.nn.Linear(kv_dim, q_dim * 2, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(q_dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(q_dim // num_heads) if qk_norm else nn.Identity()
        self.proj = torch.nn.Linear(q_dim, q_dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x, c, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
        assert x.ndim == c.ndim == 2, "L, D"
        L1, _ = x.shape
        L2, _ = c.shape
        D = self.q_dim
        H = self.num_heads
        q = self.q(x).reshape(L1, H, D//H)
        kv = self.kv(c).reshape(L2, 2, H, D//H)
        if self.qk_norm:
            k, v = kv[:, 0], kv[:, 1]
            q, k = self.q_norm(q), self.k_norm(k)
            x = flash_attn.flash_attn_varlen_func(
                q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(L1, D).to(q.dtype)
        else:
            x = flash_attn.flash_attn_varlen_kvpacked_func(
                q.to(torch.bfloat16),
                kv.to(torch.bfloat16),
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=self.attn_drop if self.training else 0,
            ).reshape(L1, D).to(q.dtype)
        return self.proj_drop(self.proj(x))
