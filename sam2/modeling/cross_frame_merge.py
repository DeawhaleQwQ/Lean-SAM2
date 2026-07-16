from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from sam2.modeling.facility_location import batched_facility_location


@dataclass
class CFMRecentRef:
    t_pos: int
    t_diff: int
    frame_idx: int
    prev: Dict[str, Any]


@dataclass
class CFMRecentEntry:
    t_pos: int
    t_diff: int
    frame_idx: int
    prev: Dict[str, Any]
    feats_seq: torch.Tensor
    pos_seq: torch.Tensor
    desc: torch.Tensor
    desc_version: int
    repr_version: int


@dataclass
class CFMEmittedSegment:
    t_pos: int
    frame_idx: int
    prev_ref: Dict[str, Any]
    feats_seq: torch.Tensor
    pos_seq: torch.Tensor
    is_merged: bool
    source_frame_indices: Tuple[int, ...]


def cfm_ensure_output_dict_state(output_dict: Dict[str, Any]) -> Dict[str, Any]:
    state = output_dict.get("cfm_state", None)
    if state is None:
        state = {
            "bank_rev": 0,
            "last_reason": None,
            "last_plan_key": None,
            "last_plan_groups": None,
            "merged_cache": {},
            "debug_last": None,
        }
        output_dict["cfm_state"] = state
    else:
        state.setdefault("bank_rev", 0)
        state.setdefault("last_reason", None)
        state.setdefault("last_plan_key", None)
        state.setdefault("last_plan_groups", None)
        state.setdefault("merged_cache", {})
        state.setdefault("debug_last", None)
    return state


def cfm_invalidate_output_dict_state(
    output_dict: Dict[str, Any], reason: Optional[str] = None
) -> None:
    state = output_dict.get("cfm_state", None)
    if state is None:
        return
    state["bank_rev"] = int(state.get("bank_rev", 0)) + 1
    state["last_reason"] = reason
    state["last_plan_key"] = None
    state["last_plan_groups"] = None
    state["debug_last"] = None
    state.get("merged_cache", {}).clear()


def _entry_seq_for_cache(prev: Dict[str, Any]) -> Optional[torch.Tensor]:
    seq = prev.get("maskmem_features_seq", None)
    if torch.is_tensor(seq):
        return seq.detach()
    feats = prev.get("maskmem_features", None)
    if not torch.is_tensor(feats):
        return None
    return feats.flatten(2).permute(2, 0, 1).detach()


def _entry_desc_from_seq(seq: torch.Tensor) -> Optional[torch.Tensor]:
    if not torch.is_tensor(seq) or seq.numel() == 0:
        return None
    desc = seq.detach().float().mean(dim=(0, 1))
    if desc.numel() == 0:
        return None
    norm = desc.norm(p=2)
    if torch.isfinite(norm) and float(norm.item()) > 0.0:
        desc = desc / norm
    return desc


def _entry_area_ratio(prev: Dict[str, Any]) -> Optional[float]:
    pred_masks = prev.get("pred_masks", None)
    if not torch.is_tensor(pred_masks) or pred_masks.numel() == 0:
        return None
    mask = (pred_masks.detach().float() > 0).float()
    return float(mask.mean().item())


def _entry_token_count(prev: Dict[str, Any], seq: Optional[torch.Tensor]) -> int:
    if torch.is_tensor(seq):
        return int(seq.shape[0])
    feats = prev.get("maskmem_features", None)
    if torch.is_tensor(feats):
        return int(feats.shape[-2] * feats.shape[-1])
    return 0


def cfm_refresh_entry_cache(
    prev: Dict[str, Any],
    *,
    storage_device: Optional[torch.device] = None,
    bump_repr: bool = False,
    bump_desc: bool = True,
) -> None:
    if prev is None:
        return
    if bump_repr:
        prev["cfm_repr_version"] = int(prev.get("cfm_repr_version", 0)) + 1
    seq = _entry_seq_for_cache(prev)
    prev["cfm_token_count"] = _entry_token_count(prev, seq)
    prev["cfm_area_ratio"] = _entry_area_ratio(prev)
    if bump_desc:
        prev["cfm_desc_version"] = int(prev.get("cfm_desc_version", 0)) + 1
    desc = _entry_desc_from_seq(seq) if seq is not None else None
    if desc is not None and storage_device is not None:
        desc = desc.to(storage_device, non_blocking=True)
    prev["cfm_desc"] = desc
    prev["cfm_desc_source"] = "mean_vector_cache" if desc is not None else None


def cfm_on_frame_write(
    model: Any,
    output_dict: Dict[str, Any],
    prev: Dict[str, Any],
    *,
    frame_idx: Optional[int],
    is_cond: bool,
    storage_device: Optional[torch.device] = None,
) -> None:
    # EMA history bank is intentionally hooked into the same frame-write path as
    # CFM, but it is controlled by an independent model flag.  Keep this call
    # before the CFM early return so EMA experiments can run with
    # enable_cross_frame_merge=False.
    ema_hook = getattr(model, "ema_history_on_frame_write", None)
    if callable(ema_hook):
        ema_hook(
            output_dict,
            prev,
            frame_idx=frame_idx,
            is_cond=is_cond,
            storage_device=storage_device,
        )
    if not bool(getattr(model, "enable_cross_frame_merge", False)):
        return
    if frame_idx is not None:
        prev["frame_idx"] = int(frame_idx)
    cfm_ensure_output_dict_state(output_dict)
    cfm_invalidate_output_dict_state(output_dict, reason="frame_write")
    if not is_cond:
        cfm_refresh_entry_cache(
            prev,
            storage_device=storage_device,
            bump_repr=True,
            bump_desc=True,
        )


def cfm_on_frame_evict(
    model: Any,
    output_dict: Dict[str, Any],
    *,
    frame_idx: Optional[int] = None,
    reason: str = "frame_evict",
) -> None:
    if not bool(getattr(model, "enable_cross_frame_merge", False)):
        return
    cfm_ensure_output_dict_state(output_dict)
    cfm_invalidate_output_dict_state(output_dict, reason=reason)


def cfm_on_clear_non_cond(
    model: Any,
    output_dict: Dict[str, Any],
    *,
    frame_idx: Optional[int] = None,
    reason: str = "clear_non_cond",
) -> None:
    cfm_on_frame_evict(model, output_dict, frame_idx=frame_idx, reason=reason)


def cfm_on_reset_state(inference_state: Dict[str, Any]) -> None:
    for output_dict in inference_state.get("output_dict_per_obj", {}).values():
        output_dict.pop("cfm_state", None)
        output_dict.pop("ema_history_state", None)
    inference_state.pop("cfm_debug_stats", None)


def cfm_collect_contiguous_recent_non_cond(
    output_dict: Dict[str, Any],
    frame_idx: int,
    recent_prev_count: int,
    *,
    track_in_reverse: bool = False,
) -> List[CFMRecentRef]:
    if recent_prev_count <= 0:
        return []
    recent_refs: List[CFMRecentRef] = []
    non_cond_outputs = output_dict.get("non_cond_frame_outputs", {})
    for t_diff in range(1, recent_prev_count + 1):
        candidate_idx = frame_idx + t_diff if track_in_reverse else frame_idx - t_diff
        prev = non_cond_outputs.get(candidate_idx, None)
        if prev is None:
            break
        t_pos = recent_prev_count + 1 - t_diff
        recent_refs.append(
            CFMRecentRef(
                t_pos=int(t_pos),
                t_diff=int(t_diff),
                frame_idx=int(candidate_idx),
                prev=prev,
            )
        )
    recent_refs.reverse()
    return recent_refs


def cfm_make_recent_entry(
    ref: CFMRecentRef,
    feats_seq: torch.Tensor,
    pos_seq: torch.Tensor,
    *,
    storage_device: Optional[torch.device] = None,
) -> CFMRecentEntry:
    desc = ref.prev.get("cfm_desc", None)
    if not torch.is_tensor(desc):
        desc = _entry_desc_from_seq(feats_seq)
        if desc is not None and storage_device is not None:
            desc = desc.to(storage_device, non_blocking=True)
        ref.prev["cfm_desc"] = desc
        ref.prev["cfm_desc_source"] = "mean_vector_cache" if desc is not None else None
        ref.prev["cfm_desc_version"] = int(ref.prev.get("cfm_desc_version", 0)) + 1
    desc_version = int(ref.prev.get("cfm_desc_version", 0))
    repr_version = int(ref.prev.get("cfm_repr_version", 0))
    if not torch.is_tensor(desc):
        desc = feats_seq.new_zeros((feats_seq.shape[-1],), dtype=torch.float32)
    return CFMRecentEntry(
        t_pos=int(ref.t_pos),
        t_diff=int(ref.t_diff),
        frame_idx=int(ref.frame_idx),
        prev=ref.prev,
        feats_seq=feats_seq,
        pos_seq=pos_seq,
        desc=desc,
        desc_version=desc_version,
        repr_version=repr_version,
    )


def _pair_similarity(a: CFMRecentEntry, b: CFMRecentEntry) -> float:
    da = a.desc.detach().float()
    db = b.desc.detach().float()
    if da.device != db.device:
        db = db.to(da.device, non_blocking=True)
    return float((da * db).sum().item())


def _group_adjacent_similarities(entries: Sequence[CFMRecentEntry]) -> List[float]:
    if len(entries) < 2:
        return []
    device = entries[0].desc.device
    descs = torch.stack(
        [entry.desc.detach().float().to(device, non_blocking=True) for entry in entries],
        dim=0,
    )
    sims = (descs[:-1] * descs[1:]).sum(dim=-1)
    return [float(value) for value in sims.detach().cpu().tolist()]


def _pairwise_similarity_stats(
    entries: Sequence[CFMRecentEntry],
) -> Dict[str, Any]:
    if len(entries) < 2:
        return {
            "old_tail_pairwise_sims": [],
            "old_tail_pairwise_sim_count": 0,
            "old_tail_pairwise_sim_mean": None,
            "old_tail_pairwise_sim_min": None,
            "old_tail_pairwise_sim_max": None,
            "old_tail_pairwise_sim_std": None,
        }
    device = entries[0].desc.device
    descs = torch.stack(
        [entry.desc.detach().float().to(device, non_blocking=True) for entry in entries],
        dim=0,
    )
    descs = F.normalize(descs, p=2, dim=-1, eps=1e-6)
    sim_matrix = descs @ descs.transpose(0, 1)
    pair_i, pair_j = torch.triu_indices(
        sim_matrix.shape[0], sim_matrix.shape[1], offset=1, device=sim_matrix.device
    )
    sims_t = sim_matrix[pair_i, pair_j].detach().cpu()
    sims = [float(value) for value in sims_t.tolist()]
    return {
        "old_tail_pairwise_sims": sims,
        "old_tail_pairwise_sim_count": int(sims_t.numel()),
        "old_tail_pairwise_sim_mean": float(sims_t.mean().item()),
        "old_tail_pairwise_sim_min": float(sims_t.min().item()),
        "old_tail_pairwise_sim_max": float(sims_t.max().item()),
        "old_tail_pairwise_sim_std": float(sims_t.std(unbiased=False).item()),
    }


def _detect_groups_oldest_first(
    old_entries: Sequence[CFMRecentEntry],
    tau_frame: float,
    k_max: int,
    group_size_max: int,
) -> List[Tuple[int, ...]]:
    groups: List[Tuple[int, ...]] = []
    idx = 0
    n_entries = len(old_entries)
    max_group_size = max(2, int(group_size_max))
    adjacent_sims = _group_adjacent_similarities(old_entries)
    while idx < n_entries and len(groups) < max(0, k_max):
        group = [idx]
        next_idx = idx + 1
        while next_idx < n_entries and len(group) < max_group_size:
            score = adjacent_sims[next_idx - 1]
            if float(score) < float(tau_frame):
                break
            group.append(next_idx)
            next_idx += 1
        if len(group) >= 2:
            groups.append(tuple(group))
            idx = group[-1] + 1
        else:
            idx += 1
    return groups[: max(0, k_max)]


def _detect_groups_local_optimal(
    old_entries: Sequence[CFMRecentEntry],
    tau_frame: float,
    k_max: int,
    group_size_max: int,
) -> List[Tuple[int, ...]]:
    candidates: List[Tuple[int, float, int, Tuple[int, ...]]] = []
    max_group_size = max(2, int(group_size_max))
    adjacent_sims = _group_adjacent_similarities(old_entries)
    for start in range(max(0, len(old_entries) - 1)):
        group = [start]
        candidate_adjacent_sims: List[float] = []
        for end in range(start + 1, min(len(old_entries), start + max_group_size)):
            score = adjacent_sims[end - 1]
            if score < float(tau_frame):
                break
            group.append(end)
            candidate_adjacent_sims.append(float(score))
            candidates.append(
                (
                    len(group) - 1,
                    float(sum(candidate_adjacent_sims) / len(candidate_adjacent_sims)),
                    start,
                    tuple(group),
                )
            )
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    groups: List[Tuple[int, ...]] = []
    used = set()
    for _, _, _, group in candidates:
        if any(idx in used for idx in group):
            continue
        groups.append(tuple(group))
        used.update(group)
        if len(groups) >= max(0, k_max):
            break
    return groups


def _resolve_groups(
    state: Dict[str, Any],
    old_entries: Sequence[CFMRecentEntry],
    *,
    group_strategy: str,
    tau_frame: float,
    k_max: int,
    group_size_max: int,
    use_cache: bool,
    direct_merge_all_old_tail: bool,
) -> List[Tuple[int, ...]]:
    if len(old_entries) < 2 or int(group_size_max) < 2 or int(k_max) <= 0:
        return []
    if bool(direct_merge_all_old_tail):
        return [tuple(range(len(old_entries)))]
    plan_key = (
        str(group_strategy),
        round(float(tau_frame), 6),
        int(k_max),
        int(group_size_max),
        tuple(
            (
                int(entry.frame_idx),
                int(entry.repr_version),
                int(entry.desc_version),
            )
            for entry in old_entries
        ),
    )
    if use_cache and state.get("last_plan_key", None) == plan_key:
        groups = state.get("last_plan_groups", None)
        if groups is not None:
            return [tuple(group) for group in groups]
    strategy = str(group_strategy).strip().lower()
    if strategy == "local_optimal_nonoverlap":
        groups = _detect_groups_local_optimal(
            old_entries, tau_frame, k_max, group_size_max
        )
    else:
        groups = _detect_groups_oldest_first(
            old_entries, tau_frame, k_max, group_size_max
        )
    state["last_plan_key"] = plan_key
    state["last_plan_groups"] = [tuple(group) for group in groups]
    return groups


def _canonicalize_merge_reducer(merge_reducer: str) -> str:
    reducer = "attn" if merge_reducer is None else str(merge_reducer).strip().lower()
    if reducer not in {"attn", "average"}:
        raise ValueError(
            f"Unsupported cfm_merge_reducer={merge_reducer!r}; expected 'attn' or 'average'."
        )
    return reducer


def _select_dest_tokens(
    dest: CFMRecentEntry,
    *,
    use_facility_location: bool,
    dest_ratio: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dest_seq = dest.feats_seq
    dest_pos = dest.pos_seq
    if (not use_facility_location) or dest_seq.shape[0] <= 1:
        return dest_seq, dest_pos
    keep_k = int(round(float(dest_seq.shape[0]) * float(dest_ratio)))
    keep_k = max(1, min(keep_k, int(dest_seq.shape[0])))
    if keep_k >= int(dest_seq.shape[0]):
        return dest_seq, dest_pos
    dest_b = dest_seq.permute(1, 0, 2)
    rep_idx = batched_facility_location(dest_b.float(), keep_k)
    gather_idx = rep_idx.unsqueeze(-1).expand(-1, -1, dest_seq.shape[-1])
    dest_seq_b = torch.gather(dest_b, 1, gather_idx)
    dest_pos_b = torch.gather(dest_pos.permute(1, 0, 2), 1, gather_idx)
    return dest_seq_b.permute(1, 0, 2), dest_pos_b.permute(1, 0, 2)


def _build_merged_segment(
    state: Dict[str, Any],
    group_entries: Sequence[CFMRecentEntry],
    *,
    use_cache: bool,
    use_facility_location: bool,
    dest_ratio: float,
    tau_merge: float,
    rho_newest: float,
    merge_reducer: str,
    storage_device: Optional[torch.device],
    device: torch.device,
) -> CFMEmittedSegment:
    dest = group_entries[-1]
    merge_reducer = _canonicalize_merge_reducer(merge_reducer)
    merge_key = (
        tuple(
            (
                int(entry.frame_idx),
                int(entry.repr_version),
            )
            for entry in group_entries
        ),
        bool(use_facility_location),
        round(float(dest_ratio), 6),
        round(float(tau_merge), 6),
        round(float(rho_newest), 6),
        merge_reducer,
    )
    merged_cache = state.setdefault("merged_cache", {})
    cached = merged_cache.get(merge_key, None) if use_cache else None
    if cached is not None:
        feats_seq = cached["feats_seq"].to(device, non_blocking=True)
        pos_seq = cached["pos_seq"].to(device, non_blocking=True)
        return CFMEmittedSegment(
            t_pos=int(dest.t_pos),
            frame_idx=int(dest.frame_idx),
            prev_ref=dest.prev,
            feats_seq=feats_seq,
            pos_seq=pos_seq,
            is_merged=True,
            source_frame_indices=tuple(int(entry.frame_idx) for entry in group_entries),
        )

    dest_seq, dest_pos = _select_dest_tokens(
        dest,
        use_facility_location=use_facility_location,
        dest_ratio=dest_ratio,
    )
    src_entries = list(group_entries[:-1])
    if len(src_entries) == 0:
        merged_seq = dest_seq
    else:
        src_seq = torch.cat([entry.feats_seq for entry in src_entries], dim=0)
        v = src_seq.permute(1, 0, 2).float()
        if merge_reducer == "attn":
            q = F.normalize(dest_seq.permute(1, 0, 2).float(), p=2, dim=-1, eps=1e-6)
            k = F.normalize(src_seq.permute(1, 0, 2).float(), p=2, dim=-1, eps=1e-6)
            scale = max(float(tau_merge), 1e-6)
            attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / scale, dim=-1)
            ctx = torch.matmul(attn, v).permute(1, 0, 2)
        elif merge_reducer == "average":
            ctx_b = v.mean(dim=1, keepdim=True).expand(-1, dest_seq.shape[0], -1)
            ctx = ctx_b.permute(1, 0, 2)
        else:
            raise ValueError(f"Unsupported cfm_merge_reducer={merge_reducer!r}")
        merged_seq = (
            float(rho_newest) * dest_seq.float()
            + (1.0 - float(rho_newest)) * ctx.float()
        ).to(dest_seq.dtype)

    if storage_device is not None and use_cache:
        if len(merged_cache) >= 32:
            merged_cache.clear()
        merged_cache[merge_key] = {
            "feats_seq": merged_seq.detach().to(storage_device, non_blocking=True),
            "pos_seq": dest_pos.detach().to(storage_device, non_blocking=True),
        }

    return CFMEmittedSegment(
        t_pos=int(dest.t_pos),
        frame_idx=int(dest.frame_idx),
        prev_ref=dest.prev,
        feats_seq=merged_seq,
        pos_seq=dest_pos,
        is_merged=True,
        source_frame_indices=tuple(int(entry.frame_idx) for entry in group_entries),
    )


def cfm_build_emitted_segments(
    output_dict: Dict[str, Any],
    recent_entries: Sequence[CFMRecentEntry],
    *,
    blocked_frame_ids: Optional[Sequence[int]] = None,
    group_strategy: str,
    tau_frame: float,
    k_max: int,
    group_size_max: int,
    use_cache: bool,
    direct_merge_all_old_tail: bool,
    use_facility_location: bool,
    dest_ratio: float,
    tau_merge: float,
    rho_newest: float,
    storage_device: Optional[torch.device],
    device: torch.device,
    merge_reducer: str = "attn",
) -> Tuple[List[CFMEmittedSegment], Dict[str, Any]]:
    merge_reducer = _canonicalize_merge_reducer(merge_reducer)
    if len(recent_entries) == 0:
        return [], {
            "recent_frame_ids": [],
            "candidate_frame_ids": [],
            "blocked_frame_ids": [],
            "latest_frame_id": None,
            "groups": [],
            "emitted_segments": [],
            "k_final": 0,
            "merge_reducer": merge_reducer,
        }

    state = cfm_ensure_output_dict_state(output_dict)
    blocked_frame_ids_set = {int(frame_id) for frame_id in (blocked_frame_ids or [])}
    old_entries = [
        entry
        for entry in recent_entries[:-1]
        if int(entry.frame_idx) not in blocked_frame_ids_set
    ]
    latest_entry = recent_entries[-1]
    groups = _resolve_groups(
        state,
        old_entries,
        group_strategy=group_strategy,
        tau_frame=tau_frame,
        k_max=k_max,
        group_size_max=group_size_max,
        use_cache=use_cache,
        direct_merge_all_old_tail=direct_merge_all_old_tail,
    )

    group_by_member: Dict[int, Tuple[int, ...]] = {}
    for group in groups:
        for idx in group:
            group_by_member[int(idx)] = tuple(group)

    emitted_old: List[Tuple[int, CFMEmittedSegment]] = []
    handled = set()
    for idx, entry in enumerate(old_entries):
        if idx in handled:
            continue
        group = group_by_member.get(idx, None)
        if group is None:
            emitted_old.append(
                (
                    idx,
                    CFMEmittedSegment(
                        t_pos=int(entry.t_pos),
                        frame_idx=int(entry.frame_idx),
                        prev_ref=entry.prev,
                        feats_seq=entry.feats_seq,
                        pos_seq=entry.pos_seq,
                        is_merged=False,
                        source_frame_indices=(int(entry.frame_idx),),
                    ),
                )
            )
            handled.add(idx)
            continue
        if idx != min(group):
            continue
        handled.update(group)
        group_entries = [old_entries[group_idx] for group_idx in sorted(group)]
        merged_segment = _build_merged_segment(
            state,
            group_entries,
            use_cache=use_cache,
            use_facility_location=use_facility_location,
            dest_ratio=dest_ratio,
            tau_merge=tau_merge,
            rho_newest=rho_newest,
            merge_reducer=merge_reducer,
            storage_device=storage_device,
            device=device,
        )
        emitted_old.append((max(group), merged_segment))

    emitted_old.sort(key=lambda item: item[0])
    emitted_segments = [segment for _, segment in emitted_old]
    emitted_segments.append(
        CFMEmittedSegment(
            t_pos=int(latest_entry.t_pos),
            frame_idx=int(latest_entry.frame_idx),
            prev_ref=latest_entry.prev,
            feats_seq=latest_entry.feats_seq,
            pos_seq=latest_entry.pos_seq,
            is_merged=False,
            source_frame_indices=(int(latest_entry.frame_idx),),
        )
    )

    emitted_segment_debug = [
        {
            "frame_idx": int(segment.frame_idx),
            "t_pos": int(segment.t_pos),
            "is_merged": bool(segment.is_merged),
            "group_size": int(len(segment.source_frame_indices)),
            "group_source_frame_indices": [
                int(frame_id) for frame_id in segment.source_frame_indices
            ],
            "merge_reducer": merge_reducer if bool(segment.is_merged) else None,
        }
        for segment in emitted_segments
    ]
    old_tail_sim_stats = _pairwise_similarity_stats(old_entries)
    debug_info = {
        "recent_frame_ids": [int(entry.frame_idx) for entry in recent_entries],
        "candidate_frame_ids": [int(entry.frame_idx) for entry in old_entries],
        "old_tail_frame_ids": [int(entry.frame_idx) for entry in old_entries],
        "old_tail_count": int(len(old_entries)),
        "blocked_frame_ids": sorted(blocked_frame_ids_set),
        "latest_frame_id": int(latest_entry.frame_idx),
        "scan_skipped": bool(direct_merge_all_old_tail),
        "plan_mode": (
            "direct_all_old_tail"
            if bool(direct_merge_all_old_tail)
            else str(group_strategy)
        ),
        "groups": [
            [int(old_entries[idx].frame_idx) for idx in group] for group in groups
        ],
        "emitted_segments": emitted_segment_debug,
        "k_final": int(len(groups)),
        "merge_reducer": merge_reducer,
    }
    debug_info.update(old_tail_sim_stats)
    state["debug_last"] = debug_info
    return emitted_segments, debug_info
