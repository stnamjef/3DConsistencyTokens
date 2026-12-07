import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import List
from easydict import EasyDict

from .layer.dpt import DPTHead
from .layer.utils.structure import Point
from .layer.utils.misc import offset2bincount
from .layer.block import VarlenProxyAttentionBlock


class ConsistencyTokens(nn.Module):

    # General
    name: str

    # Serialization
    order: str
    grid_size: float

    # Transformer
    img_in_dim: int
    img_patch_size: int
    img_num_registers: int
    pnt_in_dim: int
    pnt_patch_size: int
    pnt_num_registers: int
    embed_dim: int
    num_heads: int
    depth: int
    enable_dpt_head: bool
    enable_checkpoint: bool
    attention_block_modes: List[str]
    mv_attention_block_indices: List[int]
    dpt_block_indices: List[int]
    dpt_out_channels: List[int]    # DPT head channels       [shallowest, ..., deepest]
    dpt_scale_factors: List[float] # DPT per-tap upsample x  [shallowest, ..., deepest]

    # Gaussian Head
    sh_degree: int
    opacity_degree: int
    scale_max: float
    scale_bias: float
    opacity_bias: float

    def __init__(self, cfg: EasyDict):
        super().__init__()
        assert len(cfg.dpt_block_indices) == 3
        assert all(0 <= i < cfg.depth for i in cfg.mv_attention_block_indices), (
            f"mv_attention_block_indices entries must be in [0, depth={cfg.depth}), "
            f"got {list(cfg.mv_attention_block_indices)}"
        )
        _valid_attn_modes = {"self-bicross", "self-cross", "self", "cross", "bicross"}
        assert all(m in _valid_attn_modes for m in cfg.attention_block_modes), (
            f"attention_block_modes entries must be in {sorted(_valid_attn_modes)}, "
            f"got {list(cfg.attention_block_modes)}"
        )
        assert len(cfg.attention_block_modes) == cfg.depth
        # The point stream `c` produced by the final block is not consumed downstream,
        # so bicross variants on the last layer would waste compute on dead output.
        assert cfg.attention_block_modes[-1] not in ("self-bicross", "bicross"), (
            f"attention_block_modes[-1] must not be a bicross variant (got {cfg.attention_block_modes[-1]!r}); "
            f"use 'self-cross' or 'cross' instead since the final c is unused."
        )

        # Config
        self.cfg = cfg

        # For convenience
        self.sh_dim = (cfg.sh_degree+1)**2
        self.opacity_dim = (cfg.opacity_degree+1)**2
        self.gs_dim = 1 + 3 + 4 + (1 * self.opacity_dim) + (3 * self.sh_dim)

        # Act & Norm layer
        act_layer = nn.GELU
        norm_layer = nn.LayerNorm

        # Register tokens
        if cfg.img_num_registers > 0:
            self.img_register_tokens = nn.Parameter(torch.randn(cfg.img_num_registers, cfg.embed_dim) * 2e-2)
        if cfg.pnt_num_registers > 0:
            self.pnt_register_tokens = nn.Parameter(torch.randn(cfg.pnt_num_registers, cfg.embed_dim) * 2e-2)

        # Input & output layer
        self.proj_pnt_in = nn.Linear(cfg.pnt_in_dim * cfg.pnt_patch_size, cfg.embed_dim, bias=False)
        self.proj_img_in = nn.Linear(cfg.img_in_dim * cfg.img_patch_size**2, cfg.embed_dim, bias=False)
        if cfg.enable_dpt_head:
            assert len(cfg.dpt_out_channels) == 3, (
                f"dpt_out_channels must have length 3, got {list(cfg.dpt_out_channels)}"
            )
            assert len(cfg.dpt_scale_factors) == 3, (
                f"dpt_scale_factors must have length 3, got {list(cfg.dpt_scale_factors)}"
            )
            dpt_out_dim = int(cfg.dpt_out_channels[0])
            # DPT outputs at (dpt_scale_factors[0] * h) x (dpt_scale_factors[0] * w);
            # `proj_img_out` then paints a `decoder_patch_size` x `decoder_patch_size`
            # pixel tile per location, where decoder_patch_size = img_patch_size / scale_factors[0]
            # so the full H x W is recovered.
            dpt_top_scale = float(cfg.dpt_scale_factors[0])
            assert cfg.img_patch_size % dpt_top_scale == 0 and dpt_top_scale > 0, (
                f"img_patch_size={cfg.img_patch_size} must be divisible by "
                f"dpt_scale_factors[0]={dpt_top_scale}"
            )
            self._dpt_decoder_patch_size = int(cfg.img_patch_size // dpt_top_scale)
            self.dpt = DPTHead(
                in_channels=cfg.embed_dim,
                out_channels=list(cfg.dpt_out_channels),
                scale_factors=list(cfg.dpt_scale_factors),
                enable_checkpoint=cfg.enable_checkpoint,
                act_layer=act_layer,
            )
            self.proj_img_out = nn.Sequential(
                norm_layer(dpt_out_dim, bias=False),
                nn.Linear(dpt_out_dim, self.gs_dim * self._dpt_decoder_patch_size ** 2, bias=False)
            )
        else:
            self.proj_img_out = nn.Sequential(
                norm_layer(cfg.embed_dim, bias=False),
                nn.Linear(cfg.embed_dim, self.gs_dim * cfg.img_patch_size**2, bias=False)
            )

        # Proxy attention blocks (one per layer; bundles SA(x), SA(c), and cross-attn)
        mv_block_set = set(cfg.mv_attention_block_indices)

        self.blocks = nn.ModuleList([
            VarlenProxyAttentionBlock(
                dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                act_layer=act_layer,
                norm_layer=norm_layer,
                enable_checkpoint=cfg.enable_checkpoint,
                attention_mode=cfg.attention_block_modes[i],
                enable_multiview_attention=(i in mv_block_set),
            )
            for i in range(cfg.depth)
        ])

        # Initialize
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.trunc_normal_(module.weight, std=2e-2)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    @torch.no_grad()
    def _construct_pnt_feats(
        self,
        pc_xyzs: List[torch.Tensor],
        pc_rgbs: List[torch.Tensor],
    ):
        # Make divisible by pnt_patch_size
        if self.cfg.pnt_patch_size > 1:
            _pc_xyzs = [x[: len(x) - (len(x) % self.cfg.pnt_patch_size)] for x in pc_xyzs]
            _pc_rgbs = [c[: len(c) - (len(c) % self.cfg.pnt_patch_size)] for c in pc_rgbs]
        else:
            _pc_xyzs = pc_xyzs
            _pc_rgbs = pc_rgbs

        # Concatenate all
        pnt_xyzs = torch.cat(_pc_xyzs, dim=0)
        pnt_rgbs = torch.cat(_pc_rgbs, dim=0)
        pnt_feats = torch.cat([pnt_xyzs, pnt_rgbs], dim=-1)
        num_points = torch.tensor([len(xyz) for xyz in _pc_xyzs], device=pnt_xyzs.device)
        pnt_offsets = F.pad(num_points.cumsum(0), (1, 0), "constant", 0).to(torch.int64)

        return pnt_xyzs, pnt_feats, pnt_offsets
    
    @torch.no_grad()
    def _construct_img_feats(
        self,
        images: torch.Tensor,
        camtoworlds: torch.Tensor,
        intrinsics: torch.Tensor,
    ):
        def _build_rays(c2ws, ixts):
            ixts = ixts.clone()
            # un-normalize intrinsic
            ixts[:, :, 0, :] *= W
            ixts[:, :, 1, :] *= H
            # (B, V, 1, 3) --> (B, V, HW, 3)
            ray_o = c2ws[:, :, None, :3, 3].repeat(1, 1, H*W, 1)
            x = torch.arange(W, dtype=c2ws.dtype, device=c2ws.device)
            y = torch.arange(H, dtype=c2ws.dtype, device=c2ws.device)
            x, y = torch.meshgrid(x, y, indexing="xy")
            x = (x + 0.5).view(1, 1, -1).expand(B, V, -1).contiguous()
            y = (y + 0.5).view(1, 1, -1).expand(B, V, -1).contiguous()
            x = (x - ixts[:, :, 0:1, 2]) / ixts[:, :, 0:1, 0]
            y = (y - ixts[:, :, 1:2, 2]) / ixts[:, :, 1:2, 1]
            ray_d = torch.stack([x, y, torch.ones_like(x)], dim=-1)
            ray_d = torch.nn.functional.normalize(ray_d, p=2, dim=-1)
            ray_d = ray_d @ c2ws[:, :, :3, :3].mT.contiguous()
            ray_o = ray_o.reshape(B, V, H, W, 3)
            ray_d = ray_d.reshape(B, V, H, W, 3)
            return ray_o, ray_d
        
        # Shape
        B, V, H, W, C = images.shape
        assert C == 3, "channel must be the last"

        # Construct rays
        ro, rd = _build_rays(camtoworlds, intrinsics)

        # Image features: rgb, ray origin, ray direction, and moment
        img_feats = torch.cat([images, ro, rd, torch.cross(ro, rd, dim=-1)], dim=-1)
        
        return ro, rd, img_feats
    
    @torch.no_grad()
    def _get_padding_and_inverse(self, offset):
        bincount = offset2bincount(offset)
        bincount_pad = (
            torch.div(
                bincount + self.cfg.pnt_patch_size - 1,
                self.cfg.pnt_patch_size,
                rounding_mode="trunc",
            )
            * self.cfg.pnt_patch_size
        )
        # only pad point when num of points larger than pnt_patch_size
        mask_pad = bincount > self.cfg.pnt_patch_size
        bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
        _offset = nn.functional.pad(offset, (1, 0))
        _offset_pad = nn.functional.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
        pad = torch.arange(_offset_pad[-1], device=offset.device)
        unpad = torch.arange(_offset[-1], device=offset.device)
        for i in range(len(offset)):
            unpad[_offset[i] : _offset[i + 1]] += _offset_pad[i] - _offset[i]
            if bincount[i] != bincount_pad[i]:
                pad[
                    _offset_pad[i + 1]
                    - self.cfg.pnt_patch_size
                    + (bincount[i] % self.cfg.pnt_patch_size) : _offset_pad[i + 1]
                ] = pad[
                    _offset_pad[i + 1]
                    - 2 * self.cfg.pnt_patch_size
                    + (bincount[i] % self.cfg.pnt_patch_size) : _offset_pad[i + 1]
                    - self.cfg.pnt_patch_size
                ]
            pad[_offset_pad[i] : _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
        return pad, unpad, bincount_pad

    def _run_transformer(
        self, 
        img_feats: torch.Tensor,            # (B, V, H, W, img_in_dim)
        pnt_feats: torch.Tensor,            # (total N, pnt_in_dim)
        pnt_coords: torch.Tensor,           # (total N, 3)
        pnt_offsets: torch.Tensor,          # (B+1,)
    ):
        def _patchify_img(x):
            D = x.shape[-1]
            P = self.cfg.img_patch_size
            assert H % P == 0 and W % P == 0
            h, w = H // P, W // P
            x = x.reshape(B, V, h, P, w, P, D)
            x = x.permute(0, 1, 2, 4, 3, 5, 6)
            x = x.reshape(B, V, h*w, P**2 * D)
            return x
        
        def _unpatchify_img(x, patch_size):
            P = patch_size
            h, w = H // P, W // P
            x = x.reshape(B, V, h, w, P, P, self.gs_dim)
            x = x.permute(0, 1, 2, 4, 3, 5, 6)
            x = x.reshape(B, V*H*W, self.gs_dim)
            return x
        
        def _patchify_pnt(pnt_feats, order):
            P = self.cfg.pnt_patch_size
            x = pnt_feats[order]
            x = x.reshape(len(order)//P, P * self.cfg.pnt_in_dim)
            return x
        
        def _tokenize_img(img_feats):
            # Patchify: (B, V, h*w, embed_dim)
            x = self.proj_img_in(_patchify_img(img_feats))
            # Append register tokens: (B, V, num_registers + h*w, embed_dim)
            num_tokens_per_view = x.shape[2]
            if self.cfg.img_num_registers > 0:
                r = self.img_register_tokens[None, None, :, :].expand(B, V, -1, -1)
                x = torch.cat([r, x], dim=2)
                num_tokens_per_view += self.cfg.img_num_registers
            # cu_seqlens (batch-wise, all views flattened)
            num_tokens_per_batch = V * num_tokens_per_view
            seqlens = torch.tensor([num_tokens_per_batch] * B, device=x.device)
            max_seqlen = num_tokens_per_batch
            cu_seqlens = F.pad(seqlens.cumsum(0), (1, 0), "constant", 0).to(torch.int32)
            return x, cu_seqlens, max_seqlen
        
        def _tokenize_pnt(pnt_feats, pnt_coords, pnt_offsets):
            if self.cfg.pnt_patch_size > 1:
                PP = self.cfg.pnt_patch_size
                with torch.no_grad():
                    point = Point(coord=pnt_coords, offset=pnt_offsets[1:], grid_size=self.cfg.grid_size)
                    point.serialization([self.cfg.order,])
                    pad, _, pnt_pad_bincounts = self._get_padding_and_inverse(point.offset)
                c = self.proj_pnt_in(_patchify_pnt(pnt_feats, point.serialized_order[0][pad]))
                seqlens = pnt_pad_bincounts // PP
            else:
                c = self.proj_pnt_in(pnt_feats)
                seqlens = torch.diff(pnt_offsets)
            # Number of point tokens after serialization, patchification, and linear projection
            # (i.e., the consistency tokens, excluding register tokens)
            num_pnt_tokens = c.shape[0]
            # Append register tokens
            if self.cfg.pnt_num_registers > 0:
                begin, clst = 0, []
                for end in torch.cumsum(seqlens, dim=0):
                    clst += [self.pnt_register_tokens, c[begin:end]]
                    begin = end
                c = torch.cat(clst, dim=0)
                seqlens += self.cfg.pnt_num_registers
            max_seqlen = torch.amax(seqlens).item()
            cu_seqlens = F.pad(seqlens.cumsum(0), (1, 0), "constant", 0).to(torch.int32)
            return c, cu_seqlens, max_seqlen, num_pnt_tokens
        
        # Original shape
        B, V, H, W, _ = img_feats.shape

        # Tokenize image and point features
        x, img_cu_seqlens, img_max_seqlen = _tokenize_img(img_feats)
        c, pnt_cu_seqlens, pnt_max_seqlen, num_pnt_tokens = _tokenize_pnt(pnt_feats, pnt_coords, pnt_offsets)

        dpt_features = [] if self.cfg.enable_dpt_head else None

        # Per-layer forward
        for i in range(self.cfg.depth):
            x, c = self.blocks[i](
                x, c,
                cu_seqlens_q=img_cu_seqlens,
                cu_seqlens_k=pnt_cu_seqlens,
                max_seqlen_q=img_max_seqlen,
                max_seqlen_k=pnt_max_seqlen,
            )

            # Collect DPT features
            if dpt_features is not None and i in self.cfg.dpt_block_indices:
                dpt_features.append(x[:, :, self.cfg.img_num_registers:, :])
        
        # Unpatchify
        if self.cfg.enable_dpt_head:
            dpt_feat = self.dpt(dpt_features, H//self.cfg.img_patch_size, W//self.cfg.img_patch_size)
            raw_gaussians = _unpatchify_img(self.proj_img_out(dpt_feat), patch_size=self._dpt_decoder_patch_size)
        else:
            x = x[:, :, self.cfg.img_num_registers:, :]
            raw_gaussians = _unpatchify_img(self.proj_img_out(x), self.cfg.img_patch_size)
        
        return raw_gaussians, num_pnt_tokens

    def _to_gaussians(self, raw_gaussians, rays_o, rays_d, near, far):
        # Shape
        B, VHW, _ = raw_gaussians.shape

        # Convert to Gaussian primitives
        w, scales, quats, opacities, shs = torch.split(
            raw_gaussians, (1, 3, 4, 1 * self.opacity_dim, 3 * self.sh_dim), dim=-1
        )
        w = torch.sigmoid(w)
        depths = near * (1 - w) + far * w
        means = rays_o + rays_d * depths
        scales = (scales + self.cfg.scale_bias).clamp_max(self.cfg.scale_max)
        shs = shs.reshape(B, VHW, self.sh_dim, 3)

        if self.cfg.opacity_degree > 0:
            opacities = opacities.reshape(B, VHW, self.opacity_dim, 1)
        else:
            opacities = opacities.reshape(B, VHW) + self.cfg.opacity_bias

        # Split along batch axis
        gaussians=[
            EasyDict(
                means=means[i],
                scales=scales[i],
                quats=quats[i],
                opacities=opacities[i],
                shs=shs[i],
            )
            for i in range(B)
        ]
        
        return depths, gaussians

    def forward(
        self, 
        context: EasyDict, 
        pc_xyz_list: List[torch.Tensor], 
        pc_rgb_list: List[torch.Tensor],
        **kwargs
    ):
        assert context.images.ndim == 5, "B, V, C, H, W"

        # Shape
        B, V, C, H, W = context.images.shape

        with torch.autocast(device_type="cuda", enabled=False):
            # Reorder image; to channel last
            images = context.images.permute(0, 1, 3, 4, 2).contiguous()

            # Point coordinates and features
            pnt_coords, pnt_feats, pnt_offsets = \
            self._construct_pnt_feats(
                pc_xyzs=pc_xyz_list, 
                pc_rgbs=pc_rgb_list,
            )

            # World rays and image features
            rays_o, rays_d, img_feats = \
            self._construct_img_feats(
                images=images,
                camtoworlds=context.camtoworlds,
                intrinsics=context.intrinsics,
            )
        
        # Run Transformer
        raw_gaussians, num_consistency_tokens = self._run_transformer(
            img_feats=img_feats, 
            pnt_feats=pnt_feats, 
            pnt_coords=pnt_coords, 
            pnt_offsets=pnt_offsets, 
        )
        raw_gaussians = raw_gaussians.to(torch.float32)

        # Post processing
        with torch.autocast(device_type="cuda", enabled=False):
            depths, gaussians = self._to_gaussians(
                raw_gaussians=raw_gaussians,
                rays_o=rays_o.view(B, V*H*W, 3),
                rays_d=rays_d.view(B, V*H*W, 3),
                near=context.near,
                far=context.far,
            )

            # Output diectionary
            output = EasyDict(
                depths=depths,
                gaussians=gaussians,
                num_consistency_tokens=num_consistency_tokens,
            )
        
        return output
