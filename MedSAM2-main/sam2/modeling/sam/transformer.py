# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import math
import warnings
from functools import partial
from typing import Tuple, Type, Optional, Dict, Any

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from sam2.modeling.position_encoding import apply_rotary_enc, compute_axial_cis
from sam2.modeling.sam2_utils import MLP
from sam2.utils.misc import get_sdpa_settings

from torch.nn.init import constant_, xavier_uniform_

warnings.simplefilter(action="ignore", category=FutureWarning)
# Check whether Flash Attention is available (and use it by default)
OLD_GPU, USE_FLASH_ATTN, MATH_KERNEL_ON = get_sdpa_settings()
# A fallback setting to allow all available kernels if Flash Attention fails
ALLOW_ALL_KERNELS = False

class SAMDecoderAdapter(nn.Module):
    """
    SAM-DA module placed inside the TwoWayAttentionBlock.
    It computes a correction factor from learnable prompts A_l and dense embeddings T_l.
    T_l acts as Query, A_l acts as Key/Value.
    """
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        prompt_token_num: int = 2,  # N, number of adapter tokens
        adapter_dim: int = 512,  # D, adapter embedding dimension
        kv_dim: int = 256,  # D_k and D_v, attention internal dimensions
        activation: Type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        # Use existing Attention class, but customize projection dims
        # T_l (Query) is embedding_dim, A_l (K/V) is adapter_dim
        self.attn = Attention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            downsample_rate=embedding_dim // kv_dim, # Set internal_dim = kv_dim
            kv_in_dim=adapter_dim,
        )
        self.kv_dim = kv_dim
        self.adapter_dim = adapter_dim
        self.embedding_dim = embedding_dim

        # Learnable adaptation prompts A_l
        self.adapter_prompts = nn.Parameter(
            torch.empty(1, prompt_token_num, adapter_dim)
        )
        xavier_uniform_(self.adapter_prompts)

        # Output projection (Linear_l^o in paper, but applied after gating)
        # The output of attention (S_l) is B x N_tokens x D_v. It needs to be proj to embed_dim (D).
        # We reuse the out_proj in Attention which maps internal_dim (D_v) to embedding_dim.
        
        # Linear layer for T_l' = Linear(T_l + g_l * S_l')
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)
        self.activation = activation()
        
        # Learnable gating factor g_l, initialized to 0
        self.gating_factor = nn.Parameter(torch.zeros(1))
        constant_(self.gating_factor, 0.)

        # Use an MLP for final projection (S_l' projection in the paper is Linear_l^o(S_l))
        # We model S_l' projection using Attention's out_proj, and then the final skip connection:
        # T_l' = Linear(T_l + g_l * S_l')
        # However, the paper equation 5 is T_l' = Linear(T_l + g_l * S_l'), where S_l' is the projected attention output.
        # Let's align closer to implementation by adding the MLP after normalization, as is common in transformers.
        self.mlp = MLP(
            embedding_dim, embedding_dim, embedding_dim, num_layers=2, activation=activation
        )
        self.norm = nn.LayerNorm(embedding_dim)


    def forward(self, queries: Tensor) -> Tensor:
        """
        Args:
          queries (torch.Tensor): T_l from the decoder block output. Shape: B x N_tokens x D.
        Returns:
          queries (torch.Tensor): T_l', the modified queries. Shape: B x N_tokens x D.
        """
        B, N_tokens, D = queries.shape
        # A_l shape: 1 x N x D_adapter -> B x N x D_adapter
        adapter_prompts = self.adapter_prompts.expand(B, -1, -1)
        
        # S_l = Attention(Q=T_l, K=A_l, V=A_l)
        # Note: The 'Attention' class handles Q/K/V linear projections internally.
        # Q is projected from D(embedding_dim) to D_k(internal_dim)
        # K, V are projected from D_adapter(kv_in_dim) to D_k(internal_dim)
        attn_out = self.attn(q=queries, k=adapter_prompts, v=adapter_prompts) # S_l

        # Apply the gating factor (g_l * S_l')
        # Here, attn_out is S_l' after Attention's internal output projection (self.out_proj)
        gated_attn_out = self.gating_factor * attn_out
        
        # Apply the skip connection and final output projection/MLP (Equation 5 equivalent)
        # T_l_temp = queries + gated_attn_out
        # T_l' = self.output_proj(T_l_temp)
        # A full MLP block following T_l:
        
        queries = queries + gated_attn_out
        queries = self.norm(queries)
        
        queries = queries + self.mlp(queries)
        queries = self.norm(queries)
        
        return queries


def sdp_kernel_context(dropout_p):
    """
    Get the context for the attention scaled dot-product kernel. We use Flash Attention
    by default, but fall back to all available kernels if Flash Attention fails.
    """
    if ALLOW_ALL_KERNELS:
        return contextlib.nullcontext()

    return torch.backends.cuda.sdp_kernel(
        enable_flash=USE_FLASH_ATTN,
        # if Flash attention kernel is off, then math kernel needs to be enabled
        enable_math=(OLD_GPU and dropout_p > 0.0) or MATH_KERNEL_ON,
        enable_mem_efficient=OLD_GPU,
    )


class TwoWayTransformer(nn.Module):
    def __init__(
        self,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        use_sam_da: bool = False,
        sam_da_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        A transformer decoder that attends to an input image using
        queries whose positional embedding is supplied.

        Args:
          depth (int): number of layers in the transformer
          embedding_dim (int): the channel dimension for the input embeddings
          num_heads (int): the number of heads for multihead attention. Must
            divide embedding_dim
          mlp_dim (int): the channel dimension internal to the MLP block
          activation (nn.Module): the activation to use in the MLP block
        """
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList()

        for i in range(depth):
            self.layers.append(
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                    # Pass adapter arguments to the block
                    use_sam_da=use_sam_da,
                    sam_da_kwargs=sam_da_kwargs,
                )
            )

        self.final_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        image_embedding: Tensor,
        image_pe: Tensor,
        point_embedding: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
          image_embedding (torch.Tensor): image to attend to. Should be shape
            B x embedding_dim x h x w for any h and w.
          image_pe (torch.Tensor): the positional encoding to add to the image. Must
            have the same shape as image_embedding.
          point_embedding (torch.Tensor): the embedding to add to the query points.
            Must have shape B x N_points x embedding_dim for any N_points.

        Returns:
          torch.Tensor: the processed point_embedding
          torch.Tensor: the processed image_embedding
        """
        # BxCxHxW -> BxHWxC == B x N_image_tokens x C
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)

        # Prepare queries
        queries = point_embedding
        keys = image_embedding

        # Apply transformer blocks and final layernorm
        for layer in self.layers:
            queries, keys = layer(
                queries=queries,
                keys=keys,
                query_pe=point_embedding,
                key_pe=image_pe,
            )

        # Apply the final attention layer from the points to the image
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)

        return queries, keys


class TwoWayAttentionBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
        use_sam_da: bool = False,
        sam_da_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        A transformer block with four layers: (1) self-attention of sparse
        inputs, (2) cross attention of sparse inputs to dense inputs, (3) mlp
        block on sparse inputs, and (4) cross attention of dense inputs to sparse
        inputs.

        Arguments:
          embedding_dim (int): the channel dimension of the embeddings
          num_heads (int): the number of heads in the attention layers
          mlp_dim (int): the hidden dimension of the mlp block
          activation (nn.Module): the activation of the mlp block
          skip_first_layer_pe (bool): skip the PE on the first layer
        """
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        self.cross_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = MLP(
            embedding_dim, mlp_dim, embedding_dim, num_layers=2, activation=activation
        )
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )

        self.skip_first_layer_pe = skip_first_layer_pe

        self.use_sam_da = use_sam_da
        if self.use_sam_da:
            # Adapter after Self-Attention
            self.sam_da_1 = SAMDecoderAdapter(
                embedding_dim=embedding_dim, num_heads=num_heads, **(sam_da_kwargs or {})
            )
            # Adapter after Cross-Attention (Token-to-Image)
            # Typically one adapter per transformer layer is sufficient, but supporting two is safer
            # and follows the structure of common adapter implementations in NLP/Vision.
            # Let's keep it simple with one adapter acting on the input tokens for the next block.
            # The original SAM-DA paper suggests positioning it to modify embeddings.
            
            # The structure of TwoWayAttentionBlock is:
            # 1. Self-Attention (Queries: Tokens)
            # 2. Cross-Attention (Queries: Tokens -> Keys: Image)
            # 3. MLP block (on Tokens)
            # 4. Cross-Attention (Queries: Image -> Keys: Tokens)
            
            # The logical insertion point based on the SAM-DA paper's diagram is after 
            # the combined Cross-Attention, before the next layer.
            self.sam_da_2 = SAMDecoderAdapter(
                embedding_dim=embedding_dim, num_heads=num_heads, **(sam_da_kwargs or {})
            )

    def forward(
        self, queries: Tensor, keys: Tensor, query_pe: Tensor, key_pe: Tensor
    ) -> Tuple[Tensor, Tensor]:
        # Self attention block
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        if self.use_sam_da:
            queries = self.sam_da_1(queries)

        # Cross attention block, tokens attending to image embedding
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        if self.use_sam_da:
            queries = self.sam_da_2(queries)

        # MLP block
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # Cross attention block, image embedding attending to tokens
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys


class Attention(nn.Module):
    """
    An attention layer that allows for downscaling the size of the embedding
    after projection to queries, keys, and values.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        downsample_rate: int = 1,
        dropout: float = 0.0,
        kv_in_dim: int = None,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.kv_in_dim = kv_in_dim if kv_in_dim is not None else embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert (
            self.internal_dim % num_heads == 0
        ), "num_heads must divide embedding_dim."

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(self.kv_in_dim, self.internal_dim)
        self.v_proj = nn.Linear(self.kv_in_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

        self.dropout_p = dropout

    def _separate_heads(self, x: Tensor, num_heads: int) -> Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)  # B x N_heads x N_tokens x C_per_head

    def _recombine_heads(self, x: Tensor) -> Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)  # B x N_tokens x C

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # Input projections
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # Separate into heads
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)

        dropout_p = self.dropout_p if self.training else 0.0
        # Attention
        try:
            with sdp_kernel_context(dropout_p):
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        except Exception as e:
            # Fall back to all kernels if the Flash attention kernel fails
            warnings.warn(
                f"Flash Attention kernel failed due to: {e}\nFalling back to all available "
                f"kernels for scaled_dot_product_attention (which may have a slower speed).",
                category=UserWarning,
                stacklevel=2,
            )
            global ALLOW_ALL_KERNELS
            ALLOW_ALL_KERNELS = True
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

        out = self._recombine_heads(out)
        out = self.out_proj(out)

        return out


class RoPEAttention(Attention):
    """Attention with rotary position encoding."""

    def __init__(
        self,
        *args,
        rope_theta=10000.0,
        # whether to repeat q rope to match k length
        # this is needed for cross-attention to memories
        rope_k_repeat=False,
        feat_sizes=(32, 32),  # [w, h] for stride 16 feats at 512 resolution
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.compute_cis = partial(
            compute_axial_cis, dim=self.internal_dim // self.num_heads, theta=rope_theta
        )
        freqs_cis = self.compute_cis(end_x=feat_sizes[0], end_y=feat_sizes[1])
        self.freqs_cis = freqs_cis
        self.rope_k_repeat = rope_k_repeat

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, num_k_exclude_rope: int = 0
    ) -> Tensor:
        # Input projections
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # Separate into heads
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)

        # Apply rotary position encoding
        w = h = math.sqrt(q.shape[-2])
        self.freqs_cis = self.freqs_cis.to(q.device)
        if self.freqs_cis.shape[0] != q.shape[-2]:
            self.freqs_cis = self.compute_cis(end_x=w, end_y=h).to(q.device)
        if q.shape[-2] != k.shape[-2]:
            assert self.rope_k_repeat

        num_k_rope = k.size(-2) - num_k_exclude_rope
        q, k[:, :, :num_k_rope] = apply_rotary_enc(
            q,
            k[:, :, :num_k_rope],
            freqs_cis=self.freqs_cis,
            repeat_freqs_k=self.rope_k_repeat,
        )

        dropout_p = self.dropout_p if self.training else 0.0
        # Attention
        try:
            with sdp_kernel_context(dropout_p):
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        except Exception as e:
            # Fall back to all kernels if the Flash attention kernel fails
            warnings.warn(
                f"Flash Attention kernel failed due to: {e}\nFalling back to all available "
                f"kernels for scaled_dot_product_attention (which may have a slower speed).",
                category=UserWarning,
                stacklevel=2,
            )
            global ALLOW_ALL_KERNELS
            ALLOW_ALL_KERNELS = True
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

        out = self._recombine_heads(out)
        out = self.out_proj(out)

        return out
