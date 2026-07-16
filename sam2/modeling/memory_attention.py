# sam2/modeling/memory_attention.py
# Two-end-independent RoPE for cross-attn:
# - fix RoPE base length L_base = Lq * (1 - drop_ratio_ca_kv)
# - keep real q length unchanged
# - apply "rope_repeat" by reshaping q/k into (repeat, L_base)

from typing import Optional, Dict, Tuple, Any
import math
import time
import torch
from torch import nn, Tensor

from sam2.modeling.sam.transformer import RoPEAttention
from sam2.modeling.sam2_utils import get_activation_fn, get_clones
from sam2.modeling.merge import merge_helper
from sam2.modeling.position_encoding import apply_rotary_enc


# ------------------------- helpers -------------------------

def _move_freqs_to(freqs: Any, device: torch.device, dtype: torch.dtype) -> Any:
    # freqs_cis is complex; don't cast dtype if complex
    if freqs is None:
        return None
    if torch.is_tensor(freqs):
        if freqs.is_complex():
            return freqs.to(device=device)
        return freqs.to(device=device, dtype=dtype)
    if isinstance(freqs, (tuple, list)):
        out = []
        for t in freqs:
            if torch.is_tensor(t):
                out.append(t.to(device=device) if t.is_complex() else t.to(device=device, dtype=dtype))
            else:
                out.append(t)
        return tuple(out) if isinstance(freqs, tuple) else out
    return freqs


def _is_square(n: int) -> bool:
    if n <= 0:
        return False
    r = int(math.isqrt(n))
    return r * r == n


def _largest_square_divisor_leq(n: int, limit: int) -> int:
    """
    Find largest perfect-square divisor d of n such that d <= limit.
    If none found, return 1.
    """
    if n <= 0:
        return 1
    limit = min(limit, n)
    # brute from isqrt(limit)^2 downward (fast enough at these sizes)
    r0 = int(math.isqrt(limit))
    for r in range(r0, 0, -1):
        d = r * r
        if n % d == 0:
            return d
    return 1


def build_toma_ops_batchfirst(
    x: Tensor,
    drop_ratio: float = 0.0,
    r_override: Optional[int] = None,
    num_tiles: int = 64,
    dst_selection: str = "local_tile_wise_facility",
):
    """
    ToMA merge/unmerge wrapper for (B, L, C).
    Returns: merge_fn, unmerge_fn
    """
    B, L, C = x.shape
    if L <= 1:
        def merge_fn(y: Tensor):
            return y, None, None
        def unmerge_fn(y: Tensor):
            return y
        return merge_fn, unmerge_fn

    if r_override is not None:
        r = int(r_override)
    else:
        r = int(L * float(drop_ratio))

    r = max(0, min(r, L - 1))
    if r <= 0:
        def merge_fn(y: Tensor):
            return y, None, None
        def unmerge_fn(y: Tensor):
            return y
        return merge_fn, unmerge_fn

    merge_fn, unmerge_fn = merge_helper(
        x=x,
        r=r,
        num_of_tiles=num_tiles,
        dst_selection=dst_selection,
        merge_scheduler=None,
        key_word="image",
        rope_emb=None,
        attention_scale=1000.0,
    )
    return merge_fn, unmerge_fn


def _apply_rotary_repeat_2d(
    x: Tensor,                    # (B, H, L, Dh)
    freqs_cis_base: Tensor,       # (L_base, Dh_complex) == (L_base, Dh/2) in complex domain
    L_base: int,
) -> Tensor:
    """
    Apply rotary with "repeat" along seq dimension:
    Treat seq length L = repeat * L_base, reshape into (repeat, L_base),
    multiply by freqs_cis_base broadcasted on repeat.

    x is real-valued with last dim Dh (even), RoPE acts on complex pairs.
    """
    B, H, L, Dh = x.shape
    assert Dh % 2 == 0, "RoPE requires even head dim"
    assert L % L_base == 0, f"L({L}) must be divisible by L_base({L_base})"
    repeat = L // L_base

    # (B,H,L,Dh) -> complex (B,H,L,Dh/2)
    x_c = torch.view_as_complex(x.float().reshape(B, H, L, Dh // 2, 2))

    # reshape seq: (B,H,repeat,L_base,Dh/2)
    x_c = x_c.view(B, H, repeat, L_base, Dh // 2)

    # freqs: (L_base, Dh/2) -> (1,1,1,L_base,Dh/2)
    freqs = freqs_cis_base.to(x.device)
    freqs = freqs.view(1, 1, 1, L_base, Dh // 2)

    out_c = x_c * freqs
    out = torch.view_as_real(out_c).reshape(B, H, repeat * L_base, Dh // 2, 2).flatten(-2)
    return out.type_as(x).to(x.device)


def _repeat_freqs_for_k(freqs_cis_base: Tensor, k_repeat: int) -> Tensor:
    """
    Build freqs_cis for K by repeating base freqs along seq_len dim.
    base: (L_base, D)
    out : (L_base * k_repeat, D)
    """
    if k_repeat == 1:
        return freqs_cis_base
    if freqs_cis_base.is_cuda:
        return freqs_cis_base.repeat(k_repeat, 1)
    # CPU complex repeat can be funky in some builds; use expand + flatten
    return freqs_cis_base.unsqueeze(1).expand(-1, k_repeat, -1).reshape(-1, freqs_cis_base.shape[-1])


def _attn_usage_from_probs(attn_probs: Optional[Tensor]) -> Optional[Tensor]:
    """
    Convert main-attention probabilities [B, H, Lq, Lk] into per-key usage [Lk].
    """
    if attn_probs is None or (not torch.is_tensor(attn_probs)):
        return None
    if attn_probs.ndim != 4:
        return None
    if attn_probs.shape[-1] == 0:
        return torch.zeros(0, device=attn_probs.device, dtype=torch.float32)
    return attn_probs.detach().float().mean(dim=(0, 1, 2))


# ------------------------- main modules -------------------------

class MemoryAttentionLayer(nn.Module):
    def __init__(
        self,
        activation: str,
        cross_attention: nn.Module,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
        pos_enc_at_attn: bool,
        pos_enc_at_cross_attn_keys: bool,
        pos_enc_at_cross_attn_queries: bool,
        self_attention: nn.Module,
        rope_enabled: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.dropout_value = dropout

        self.self_attn = self_attention
        self.cross_attn_image = cross_attention

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation_str = activation
        self.activation = get_activation_fn(activation)

        # pos enc flags
        self.pos_enc_at_attn = pos_enc_at_attn
        self.pos_enc_at_cross_attn_queries = pos_enc_at_cross_attn_queries
        self.pos_enc_at_cross_attn_keys = pos_enc_at_cross_attn_keys
        self.rope_enabled = rope_enabled

        # -------- ToMA knobs --------
        self.toma_drop_ratio_sa = 0.0
        self.toma_num_tiles_sa = 64
        self.toma_dst_selection_sa = "local_tile_wise_facility"

        # Cross-attn: prune memory(KV) only
        self.toma_drop_ratio_ca_kv = 0.0
        self.toma_num_tiles_ca_kv = 64
        self.toma_dst_selection_ca_kv = "local_tile_wise_facility"

        # Cross-attn: enable "two-end independent RoPE" (q stays unmerged)
        self.toma_enable_ca_q_align = True  # keep your original flag name
        # optional: force base_len; if None -> L_base = int(Lq*(1-drop))
        self.ca_rope_base_len_override: Optional[int] = None

        # RoPE cis cache keyed by (device, dtype, end_x, end_y)
        self._cis_cache_ca: Dict[Tuple[str, str, int, int], Tensor] = {}
        self._printed_sa = False
        self._printed_ca = False
        self.obj_ptr_layout_mode = "prefix"
        self.obj_ptr_layout_guard = False
        self.obj_ptr_layout_debug = False
        self._printed_obj_ptr_layout = False
        self.enable_timing_sync = False

    def _should_sync_timing(self) -> bool:
        return bool(
            getattr(self, "enable_timing_sync", False)
            or getattr(self, "obj_ptr_layout_debug", False)
        )

    def _sync_cuda_if_needed(self, device: Optional[torch.device] = None) -> None:
        if not self._should_sync_timing():
            return
        if device is None:
            return
        if not torch.cuda.is_available():
            return
        if not torch.is_tensor(device):
            device = torch.device(device)
        if device.type != "cuda":
            return
        torch.cuda.synchronize(device)

    @staticmethod
    def _split_attn_output(output: Any) -> Tuple[Tensor, Optional[Tensor]]:
        if not isinstance(output, (tuple, list)):
            return output, None
        out = output[0]
        attn_pack = output[1] if len(output) > 1 else None
        attn_probs = None
        if isinstance(attn_pack, (tuple, list)) and len(attn_pack) >= 3:
            candidate = attn_pack[2]
            if torch.is_tensor(candidate):
                attn_probs = candidate
        return out, attn_probs

    @staticmethod
    def _explicit_attention(
        q: Tensor, k: Tensor, v: Tensor, dropout_p: float
    ) -> Tuple[Tensor, Tensor]:
        scale_factor = 1.0 / math.sqrt(q.size(-1))
        attn_weight = q @ k.transpose(-2, -1) * scale_factor
        attn_weight_prob = torch.softmax(attn_weight, dim=-1)
        attn_weight_drop = torch.dropout(attn_weight_prob, dropout_p, train=True)
        out = attn_weight_drop @ v
        return out, attn_weight_prob

    def _get_cis_2d_cached(self, attn: RoPEAttention, end_x: int, end_y: int, device, dtype) -> Tensor:
        key = (str(device), str(dtype), int(end_x), int(end_y))
        if key in self._cis_cache_ca:
            return self._cis_cache_ca[key]
        with torch.no_grad():
            freqs = attn.compute_cis(end_x=int(end_x), end_y=int(end_y))
            freqs = _move_freqs_to(freqs, device=device, dtype=dtype)
        self._cis_cache_ca[key] = freqs
        return freqs

    # ---------------- Self-Attention ----------------
    def _forward_sa(self, tgt: Tensor, query_pos: Optional[Tensor]) -> Tensor:
        tgt2 = self.norm1(tgt)
        qk = tgt2 + query_pos if (self.pos_enc_at_attn and query_pos is not None) else tgt2
        out = self.self_attn(qk, qk, v=tgt2)
        return tgt + self.dropout1(out)

    # ---------------- Cross-Attention (KV ToMA + two-end-independent RoPE) ----------------
    def _forward_ca(
        self,
        tgt: Tensor,
        memory: Tensor,
        query_pos: Optional[Tensor],
        pos: Optional[Tensor],
        num_k_exclude_rope: int = 0,
        return_attn_stat: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        tgt:    (B, Lq, C)
        memory: (B, Lm, C)
        num_k_exclude_rope: pointer tokens count that must NOT be rotary/pruned
        """
        use_cuda = torch.cuda.is_available() and tgt.is_cuda
        if use_cuda:
            self._sync_cuda_if_needed(tgt.device)
        t0 = time.time()
        usage = None

        tgt2 = self.norm2(tgt)
        q_in = tgt2 + query_pos if (self.pos_enc_at_cross_attn_queries and query_pos is not None) else tgt2

        B, Lm, C = memory.shape
        ptr_len = int(max(0, min(num_k_exclude_rope, Lm)))
        ptr_layout_mode = str(getattr(self, "obj_ptr_layout_mode", "prefix")).lower()
        ptr_layout_guard = bool(getattr(self, "obj_ptr_layout_guard", False))
        ptr_layout_debug = bool(getattr(self, "obj_ptr_layout_debug", False))

        if ptr_len > 0 and ptr_layout_guard and ptr_layout_mode != "suffix":
            raise RuntimeError(
                "CFM requires obj_ptr suffix layout, but MemoryAttentionLayer "
                f"is configured with obj_ptr_layout_mode={ptr_layout_mode!r}."
            )
        if ptr_layout_mode not in ("prefix", "suffix"):
            raise RuntimeError(
                f"Unsupported obj_ptr_layout_mode={ptr_layout_mode!r}; expected 'prefix' or 'suffix'."
            )

        # Split pointer vs rest
        if ptr_len > 0:
            if ptr_layout_mode == "suffix":
                split_at = Lm - ptr_len
                mem_rest = memory[:, :split_at, :]
                mem_ptr = memory[:, split_at:, :]
                if pos is not None:
                    pos_rest = pos[:, :split_at, :]
                    pos_ptr = pos[:, split_at:, :]
                else:
                    pos_ptr, pos_rest = None, None
            else:
                mem_ptr = memory[:, :ptr_len, :]
                mem_rest = memory[:, ptr_len:, :]
                if pos is not None:
                    pos_ptr = pos[:, :ptr_len, :]
                    pos_rest = pos[:, ptr_len:, :]
                else:
                    pos_ptr, pos_rest = None, None
        else:
            mem_ptr, mem_rest = None, memory
            pos_ptr, pos_rest = None, pos

        if ptr_len > 0 and ptr_layout_debug and (not self._printed_obj_ptr_layout):
            print(
                f"[CFM][OBJ_PTR] layout={ptr_layout_mode} ptr_len={ptr_len} memory_len={Lm}"
            )
            self._printed_obj_ptr_layout = True

        # KV ToMA on mem_rest
        if self.toma_drop_ratio_ca_kv > 0.0 and mem_rest.shape[1] > 1:
            merge_kv, _ = build_toma_ops_batchfirst(
                mem_rest,
                drop_ratio=self.toma_drop_ratio_ca_kv,
                num_tiles=self.toma_num_tiles_ca_kv,
                dst_selection=self.toma_dst_selection_ca_kv,
            )
            mem_rest_m, _, _ = merge_kv(mem_rest)
            if self.pos_enc_at_cross_attn_keys and (pos_rest is not None) and (pos_rest.shape[1] == mem_rest.shape[1]):
                pos_rest_m, _, _ = merge_kv(pos_rest)
            else:
                pos_rest_m = None
        else:
            mem_rest_m = mem_rest
            pos_rest_m = pos_rest if (self.pos_enc_at_cross_attn_keys and pos_rest is not None) else None

        # Build K,V (pre-projection)
        k_rest = mem_rest_m + pos_rest_m if (self.pos_enc_at_cross_attn_keys and pos_rest_m is not None) else mem_rest_m
        v_rest = mem_rest_m

        if mem_ptr is not None:
            k_ptr = mem_ptr + pos_ptr if (self.pos_enc_at_cross_attn_keys and pos_ptr is not None) else mem_ptr
            v_ptr = mem_ptr
            if ptr_layout_mode == "suffix":
                k_in = torch.cat([k_rest, k_ptr], dim=1)
                v_in = torch.cat([v_rest, v_ptr], dim=1)
            else:
                k_in = torch.cat([k_ptr, k_rest], dim=1)
                v_in = torch.cat([v_ptr, v_rest], dim=1)
        else:
            k_in, v_in = k_rest, v_rest

        if use_cuda:
            self._sync_cuda_if_needed(tgt.device)
        t1 = time.time()
        ca_rope_enabled = self.rope_enabled
        if isinstance(self.cross_attn_image, RoPEAttention):
            ca_rope_enabled = ca_rope_enabled and bool(
                getattr(self.cross_attn_image, "rope_enabled", True)
            )

        # If not RoPEAttention or disabled, just call module
        if (not isinstance(self.cross_attn_image, RoPEAttention)) or (not self.toma_enable_ca_q_align):
            kwds = {"num_k_exclude_rope": ptr_len} if ptr_len > 0 else {}
            if isinstance(self.cross_attn_image, RoPEAttention):
                prev_rope_enabled = bool(getattr(self.cross_attn_image, "rope_enabled", True))
                self.cross_attn_image.rope_enabled = ca_rope_enabled
                try:
                    if return_attn_stat:
                        out_raw = self.cross_attn_image(
                            q=q_in,
                            k=k_in,
                            v=v_in,
                            return_attn_probs=True,
                            **kwds,
                        )
                    else:
                        out_raw = self.cross_attn_image(q=q_in, k=k_in, v=v_in, **kwds)
                finally:
                    self.cross_attn_image.rope_enabled = prev_rope_enabled
            else:
                out_raw = self.cross_attn_image(q=q_in, k=k_in, v=v_in, **kwds)
            out, attn_probs = self._split_attn_output(out_raw)
            if return_attn_stat:
                usage = _attn_usage_from_probs(attn_probs)
            if use_cuda:
                self._sync_cuda_if_needed(tgt.device)
            t2 = time.time()
            if not self._printed_ca:
                print(f"[CA] fallback(no two-end RoPE): kv_build {t1-t0:.6f}s, attn {t2-t1:.6f}s")
                self._printed_ca = True
            return tgt + self.dropout2(out), usage

        # -------- two-end-independent RoPE path --------
        attn = self.cross_attn_image

        # projections
        q = attn.q_proj(q_in)
        k = attn.k_proj(k_in)
        v_in = v_in.to(attn.v_proj.weight.dtype)
        v = attn.v_proj(v_in)

        # heads: (B,L,C) -> (B,H,L,Dh)
        q = attn._separate_heads(q, attn.num_heads)
        k = attn._separate_heads(k, attn.num_heads)
        v = attn._separate_heads(v, attn.num_heads)

        Lq = q.shape[-2]
        Lk_total = k.shape[-2]
        Lk_rope = max(0, Lk_total - ptr_len)

        if ca_rope_enabled:
            # choose L_base
            if self.ca_rope_base_len_override is not None:
                L_base = int(self.ca_rope_base_len_override)
            else:
                # your requirement: L_base = Lq * (1 - prune_ratio)
                L_base = int(round(Lq * (1.0 - float(self.toma_drop_ratio_ca_kv))))
            L_base = max(1, min(L_base, Lq))

            # enforce divisibility for repeat
            # (If it doesn't divide, fall back to largest square divisor that divides BOTH Lq and Lk_rope)
            if (Lq % L_base != 0) or (Lk_rope > 0 and (Lk_rope % L_base != 0)):
                g = math.gcd(Lq, Lk_rope) if Lk_rope > 0 else Lq
                # prefer square divisor <= L_base
                L_base = _largest_square_divisor_leq(g, L_base)

            q_repeat = Lq // L_base
            k_repeat = (Lk_rope // L_base) if Lk_rope > 0 else 0

            # build freqs_cis_base (prefer 2D if square)
            if _is_square(L_base):
                s = int(math.isqrt(L_base))
                freqs_cis_base = self._get_cis_2d_cached(attn, s, s, q.device, q.dtype)
            else:
                # 1D fallback (still repeat-capable)
                freqs_cis_base = self._get_cis_2d_cached(attn, L_base, 1, q.device, q.dtype)

            if use_cuda:
                self._sync_cuda_if_needed(tgt.device)
            t2 = time.time()

            # apply rotary:
            # - q uses repeat over L_base
            q = _apply_rotary_repeat_2d(q, freqs_cis_base, L_base)

            # - k: only first Lk_rope tokens do rotary; pointer tail stays unchanged
            if Lk_rope > 0:
                k_rope = k[:, :, :Lk_rope, :]
                k_tail = k[:, :, Lk_rope:, :] if ptr_len > 0 else None

                # For k, easiest is: build freqs for full rope length by repeating base, then standard multiply
                freqs_k = _repeat_freqs_for_k(freqs_cis_base, k_repeat)  # (Lk_rope, Dcomplex)
                # Now apply as "no-repeat" (freqs length == k_rope length)
                # Reuse the same trick but with repeat=1 by setting L_base=Lk_rope
                # (We can do a direct multiply without fancy reshape.)
                B0, H0, L0, Dh0 = k_rope.shape
                k_c = torch.view_as_complex(k_rope.float().reshape(B0, H0, L0, Dh0 // 2, 2))
                freqs_k = freqs_k.to(k_rope.device).view(1, 1, L0, Dh0 // 2)
                k_out = torch.view_as_real(k_c * freqs_k).reshape(B0, H0, L0, Dh0 // 2, 2).flatten(-2)
                k_rope = k_out.type_as(k_rope).to(k_rope.device)

                k = torch.cat([k_rope, k_tail], dim=2) if k_tail is not None else k_rope

            if use_cuda:
                self._sync_cuda_if_needed(tgt.device)
            t3 = time.time()
        else:
            if use_cuda:
                self._sync_cuda_if_needed(tgt.device)
            t2 = time.time()
            t3 = t2

        # attention
        dropout_p = attn.dropout_p if attn.training else 0.0
        if return_attn_stat:
            out, attn_probs = self._explicit_attention(q, k, v, dropout_p)
            usage = _attn_usage_from_probs(attn_probs)
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p
            )

        # back
        out = attn._recombine_heads(out)   # (B,Lq,C)
        out = attn.out_proj(out)

        if use_cuda:
            self._sync_cuda_if_needed(tgt.device)
        t4 = time.time()

        if not self._printed_ca:
            if ca_rope_enabled:
                print(
                    f"[CA two-end RoPE] Lq={Lq}, Lk_rope={Lk_rope}, ptr={ptr_len}, "
                    f"L_base={L_base} ({'2D' if _is_square(L_base) else '1D'}), "
                    f"q_repeat={q_repeat}, k_repeat={k_repeat}; "
                    f"kv_merge/build: {t1-t0:.6f}s, rope: {t3-t1:.6f}s, attn: {t4-t3:.6f}s"
                )
            else:
                print(
                    f"[CA two-end no-RoPE] Lq={Lq}, Lk_rope={Lk_rope}, ptr={ptr_len}; "
                    f"kv_merge/build: {t1-t0:.6f}s, rope: {t3-t1:.6f}s, attn: {t4-t3:.6f}s"
                )
            self._printed_ca = True

        return tgt + self.dropout2(out), usage

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        num_k_exclude_rope: int = 0,
        return_attn_stat: bool = False,
    ):
        tgt = self._forward_sa(tgt, query_pos)
        tgt, usage = self._forward_ca(
            tgt,
            memory,
            query_pos,
            pos,
            num_k_exclude_rope,
            return_attn_stat=return_attn_stat,
        )

        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        if return_attn_stat:
            return tgt, usage
        return tgt


class MemoryAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        pos_enc_at_input: bool,
        layer: nn.Module,
        num_layers: int,
        batch_first: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.layers = get_clones(layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.pos_enc_at_input = pos_enc_at_input
        self.batch_first = batch_first
        self.enable_timing_sync = False

    def forward(
        self,
        curr: Tensor,
        memory: Tensor,
        curr_pos: Optional[Tensor] = None,
        memory_pos: Optional[Tensor] = None,
        num_obj_ptr_tokens: int = 0,
        return_attn_stat: bool = False,
    ):
        if isinstance(curr, list):
            assert isinstance(curr_pos, list)
            assert len(curr) == len(curr_pos) == 1
            curr, curr_pos = curr[0], curr_pos[0]

        assert curr.shape[1] == memory.shape[1], "Batch size must be the same for curr and memory"

        output = curr
        if self.pos_enc_at_input and curr_pos is not None:
            output = output + 0.1 * curr_pos

        if self.batch_first:
            output = output.transpose(0, 1)
            if curr_pos is not None:
                curr_pos = curr_pos.transpose(0, 1)
            memory = memory.transpose(0, 1)
            if memory_pos is not None:
                memory_pos = memory_pos.transpose(0, 1)

        attn_stat = None
        timing_sync_enabled = bool(getattr(self, "enable_timing_sync", False))
        for layer in self.layers:
            if hasattr(layer, "enable_timing_sync"):
                layer.enable_timing_sync = timing_sync_enabled
            kwds = {}
            if isinstance(layer.cross_attn_image, RoPEAttention):
                kwds = {"num_k_exclude_rope": num_obj_ptr_tokens}
            layer_out = layer(
                tgt=output,
                memory=memory,
                pos=memory_pos,
                query_pos=curr_pos,
                return_attn_stat=return_attn_stat,
                **kwds,
            )
            if return_attn_stat:
                output, layer_usage = layer_out
                if layer_usage is not None:
                    attn_stat = layer_usage
            else:
                output = layer_out

        output = self.norm(output)

        if self.batch_first:
            output = output.transpose(0, 1)
            if curr_pos is not None:
                curr_pos = curr_pos.transpose(0, 1)

        if return_attn_stat:
            return output, attn_stat
        return output
