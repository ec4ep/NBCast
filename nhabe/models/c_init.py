"""Start direction C from the trained main model (M4-02, D-39 / SPEC §7.6 option b, Handoff decision 26/10).

C adds 13 CD2 velocity channels (nhabe.data.velocity) in two places:
- SimVP of B reads them as 13 more one-channel input frames. With the projection of SimVP change 5 (`t_mid`, used by
  ModelB) only `proj` (t_in·hid_s -> t_mid·hid_s, 1×1) changes size: the source's projection gets zero columns for
  the velocity channels, and a source without projection (t_in = t_mid) gets an identity projection with zero
  velocity columns. Without `t_mid`, the first translator block (MidMetaNet.enc[0], a gSTA MetaBlock on t_in·hid_s
  channels) and its 1×1 reduction change size instead;
- the FlowHead of A reads them as 13 more conditioning channels, appended after the 49 of A.
`expand_state` copies every trained weight to its place and gives the new channels zero weights wherever they
could reach an old channel (1×1 mixing convolutions, the attention's f/g split, the MLP, the reduction), so C
starts as exactly the model it was initialised from; the zeros still receive gradients, so C learns to use the
velocity. Per-channel BatchNorm and depthwise convolutions keep the new channels independent.

Velocity frames must come FIRST in SimVP's input: SimVP's decoder skip is the encoding of the last input frame,
which has to stay the same frame as in the base model (position="prepend").
"""

from __future__ import annotations

import torch
from torch import nn

N_VEL = 13
FIRST = "hid.enc.0."  # MidMetaNet's first MetaBlock inside a SimVP


def _old_index(n_old: int, n_new: int, offset: int, device=None) -> torch.Tensor:
    if n_old + offset > n_new:
        raise ValueError(f"cannot place {n_old} old channels at offset {offset} in {n_new}")
    return torch.arange(n_old, device=device) + offset


def _expand(name: str, old: torch.Tensor, new: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Place `old` (the base model's tensor) inside `new` (C's freshly initialised tensor) for one parameter of the
    first gSTA block; every other entry that mixes into old channels is zero."""
    out = torch.zeros_like(new)
    dim_new, dim_old = new.shape[0], old.shape[0]
    hid_old = slice(0, old.shape[0])
    if name.endswith(("norm1.weight", "norm2.weight", "norm1.running_var", "norm2.running_var")):
        out = torch.ones_like(new)
        out[idx] = old
    elif name.endswith(("norm1.bias", "norm2.bias", "norm1.running_mean", "norm2.running_mean",
                        "layer_scale_1", "layer_scale_2")):
        out[idx] = old
    elif name.endswith("num_batches_tracked"):
        out = old.clone()
    elif name.endswith(("attn.proj_1.weight", "attn.proj_2.weight")):
        out[idx[:, None], idx[None, :]] = old
    elif name.endswith(("conv0.weight", "conv_spatial.weight", "attn.proj_1.bias", "attn.proj_2.bias",
                        "conv0.bias", "conv_spatial.bias")):
        out[idx] = old  # depthwise, or a bias of a dim -> dim conv
    elif name.endswith("conv1.weight"):  # dim -> 2·dim, split into f (first dim) and g (second dim)
        half_old, half_new = dim_old // 2, dim_new // 2
        rows = torch.cat((idx, idx + half_new))
        out[rows[:, None], idx[None, :]] = torch.cat((old[:half_old], old[half_old:]))
    elif name.endswith("conv1.bias"):
        half_old, half_new = dim_old // 2, dim_new // 2
        out[torch.cat((idx, idx + half_new))] = old
    elif name.endswith("mlp.fc1.weight"):  # dim -> hidden; old hidden units keep the first indices
        out[:old.shape[0], idx] = old
    elif name.endswith(("mlp.fc1.bias", "mlp.dwconv.dwconv.weight", "mlp.dwconv.dwconv.bias")):
        out[hid_old] = old
    elif name.endswith("mlp.fc2.weight"):  # hidden -> dim
        out[idx[:, None], torch.arange(old.shape[1], device=new.device)[None, :]] = old
    elif name.endswith("mlp.fc2.bias"):
        out[idx] = old
    elif name.endswith("reduction.weight"):  # dim -> hid_t
        out[:, idx] = old
    elif name.endswith("reduction.bias"):
        out = old.clone()
    else:
        raise KeyError(f"no expansion rule for {name} {tuple(old.shape)} -> {tuple(new.shape)}")
    return out


def expand_simvp(old: dict, new: dict, prefix: str, hid_s: int, n_extra: int = N_VEL,
                 position: str = "prepend") -> dict:
    """SimVP state (keys under `prefix`) with `n_extra` more input frames; `new` is C's own state (fresh init)."""
    if position not in ("prepend", "append"):
        raise ValueError("position must be 'prepend' or 'append'")
    out = {}
    offset = n_extra * hid_s if position == "prepend" else 0
    if prefix + "proj.weight" in new:
        out |= _expand_proj(old, new, prefix, n_extra * hid_s, offset)
    for k, v_new in new.items():
        if not k.startswith(prefix) or k in out:
            continue
        v_old = old[k]
        if v_old.shape == v_new.shape:
            out[k] = v_old.clone()
            continue
        if not k.startswith(prefix + FIRST):
            raise KeyError(f"unexpected size change outside the first translator block: {k}")
        dim_new = new[prefix + FIRST + "block.norm1.weight"].shape[0]
        dim_old = old[prefix + FIRST + "block.norm1.weight"].shape[0]
        if dim_new - dim_old != n_extra * hid_s:
            raise ValueError(f"expected {n_extra} x {hid_s} new channels, got {dim_new - dim_old}")
        idx = _old_index(dim_old, dim_new, offset, v_new.device)
        out[k] = _expand(k, v_old, v_new, idx)
    return out


def _expand_proj(old: dict, new: dict, prefix: str, n_new: int, offset: int) -> dict:
    """`proj` of C: the source's projection (or the identity when the source had none) on the old channels, zero
    columns for the velocity channels."""
    w_new = new[prefix + "proj.weight"]
    w = torch.zeros_like(w_new)
    if prefix + "proj.weight" in old:
        w_old = old[prefix + "proj.weight"]
        if w_old.shape[1] + n_new != w_new.shape[1] or w_old.shape[0] != w_new.shape[0]:
            raise ValueError(f"projection {tuple(w_old.shape)} cannot grow to {tuple(w_new.shape)} by {n_new} inputs")
        w[:, offset:offset + w_old.shape[1]] = w_old
        bias = old[prefix + "proj.bias"].clone()
    else:  # the source fed its t_in = t_mid frames straight to the translator
        n_out, n_in = w_new.shape[:2]
        if n_in - n_new != n_out:
            raise ValueError(f"a source without projection needs t_in·hid_s = {n_out}, got {n_in - n_new}")
        j = torch.arange(n_out, device=w_new.device)
        w[j, j + offset, 0, 0] = 1.0
        bias = torch.zeros_like(new[prefix + "proj.bias"])
    return {prefix + "proj.weight": w, prefix + "proj.bias": bias}


def expand_conv_in(old_w: torch.Tensor, new_w: torch.Tensor) -> torch.Tensor:
    """First conv of a network whose input gained channels at the END (FlowHead cond): new columns are zero."""
    out = torch.zeros_like(new_w)
    out[:, :old_w.shape[1]] = old_w
    return out


def load_velocity_init(model: nn.Module, old: dict, *, simvp_prefixes: tuple[str, ...], hid_s: int,
                       head_in: str | None = None, position: str = "prepend") -> None:
    """Load the base model's state `old` into the velocity model `model` (strict on everything else)."""
    new = model.state_dict()
    state = {k: v for k, v in old.items() if k in new and v.shape == new[k].shape}
    for p in simvp_prefixes:
        state |= expand_simvp(old, new, p, hid_s, position=position)
    if head_in:
        state[head_in] = expand_conv_in(old[head_in], new[head_in])
    missing = [k for k in new if k not in state]
    if missing:
        raise KeyError(f"no value for {missing[:5]}")
    model.load_state_dict(state, strict=True)
