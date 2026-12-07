"""Batched time-varying renderer: same maths as ctract's Renderer, one pass.

``Renderer.forward`` loops over ``batch * blocks`` in Python and builds every
block's response separately. For a whole utterance (200+ blocks) that is the
bottleneck: 0.22 s of forward+backward per 16 ms block. Every block's response
is independent, so they can be evaluated as one batch instead -- the network is
solved for all blocks at once, the IRs are one tensor, and the excitation is
convolved block-by-block in a single matmul-shaped FFT.

Verified against ``Renderer.forward`` on a stationary and on a moving geometry
(relative difference < 1e-12 in float64).

Two optional rendering modes fix the artefacts of the original frozen-block
approximation (``render_blocks(..., substeps=1, smooth=False)`` is unchanged):

* ``substeps > 1`` -- instead of reading the geometry at a single instant per
  block, average it over several instants spanning the whole block.  The
  original sampler only touches the two control frames bracketing one
  midpoint, so an inverse fit with free per-frame areas sees just ~2 of every
  ~18 frames and piles its corrections onto those frames.  That produces a
  comb of bright vertical stripes in A(x,t) at exactly the block period.
  ``substeps=0`` chooses just enough instants (``block_size / frame_size``) to
  give EVERY control frame a gradient.

* ``smooth=True`` -- split the excitation into 50%-overlapping segments with a
  periodic Hann window (constant-overlap-add: w[n] + w[n+bs/2] == 1) and
  convolve each with its own IR.  Adjacent geometries now cross-fade instead
  of switching abruptly at a block boundary.  For a stationary geometry this
  is algebraically identical to the frozen renderer; for a moving one it
  removes the ~31 Hz (16 kHz / 512) click/buzz caused by mismatched IR tails.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from ctract_chimera.renderer import Renderer, sample_frames

_KEYS = ("ph", "orl", "ph_len", "or_len", "velum")


def _responses(renderer: Renderer, values: list[Tensor],
               temperature: float | Tensor | None) -> Tensor:
    """(K, F) node responses -> (K, ir_length) band-limited impulse responses."""
    el = renderer.acoustics.elements(*values, temperature=temperature)
    nodes, _ = renderer.acoustics.discrete_responses(el, renderer.freqs, temperature)
    fraction = renderer.freqs / renderer.sample_rate
    correction = torch.exp(1j * torch.pi * fraction * (1 - renderer.sample_rate / renderer.acoustics.fs))
    correction = correction * torch.sinc(renderer.freqs / renderer.acoustics.fs) / torch.sinc(fraction)
    nodes = nodes * correction[None, :, None]
    response = nodes[..., renderer.acoustics.inject]
    full_ir = torch.fft.irfft(response, n=renderer.response_fft)
    return torch.roll(full_ir, renderer.pre_response, -1)[..., : renderer.ir_length]


def _ola(convolved: Tensor, hop: int, sample_rate: float) -> Tensor:
    """Overlap-add, radiate (dU/dt), and remove the fixed IR centring offset."""
    L = convolved.shape[-1]
    out = torch.zeros(convolved.shape[0] * hop + L, dtype=convolved.dtype)
    for i in range(convolved.shape[0]):
        out[i * hop: i * hop + L] += convolved[i]
    return (out - F.pad(out[:-1], (1, 0))) * sample_rate


def _render_frozen(renderer: Renderer, geometry: dict[str, Tensor], flow: Tensor,
                   frame_size: float, temperature: float | Tensor | None) -> Tensor:
    """Original, byte-for-byte behaviour: one midpoint sample per 512-sample block."""
    bs = renderer.block_size
    length = flow.shape[-1]
    blocks = (length + bs - 1) // bs
    positions = (torch.arange(blocks, dtype=flow.dtype) * bs + (bs - 1) / 2) / frame_size
    values = [sample_frames(geometry[k], positions).flatten(0, 1) for k in _KEYS]
    ir = _responses(renderer, values, temperature)

    fft_size = 1 << (bs + renderer.ir_length - 2).bit_length()
    src = F.pad(flow, (0, blocks * bs - length)).reshape(blocks, bs)
    convolved = torch.fft.irfft(torch.fft.rfft(src, n=fft_size) * torch.fft.rfft(ir, n=fft_size),
                                n=fft_size)[..., : bs + renderer.ir_length - 1]
    out = _ola(convolved, bs, renderer.sample_rate)
    return out[renderer.pre_response: renderer.pre_response + length]


def _render_segments(renderer: Renderer, geometry: dict[str, Tensor], flow: Tensor,
                     frame_size: float, temperature: float | Tensor | None,
                     substeps: int, smooth: bool) -> Tensor:
    """Full-frame geometry sampling and/or COLA cross-faded time-varying IRs."""
    bs = renderer.block_size
    length = flow.shape[-1]
    hop = bs // 2 if smooth else bs
    if hop < 1:
        raise ValueError("block_size must be >= 2 for smooth rendering")
    if substeps <= 0:                       # auto: touch every control frame
        substeps = max(2, math.ceil(bs / max(float(frame_size), 1e-6)) + 1)
    substeps = max(1, int(substeps))

    # One leading segment (all zeros in the excitation) makes the COLA window
    # sum to one at t=0 as well; one trailing segment covers the final IR tail.
    n_seg = (length + hop - 1) // hop + 2
    pad_left = hop
    pad_right = n_seg * hop + bs - length - pad_left
    src = F.pad(flow, (pad_left, pad_right))[0]
    if smooth:
        win = 0.5 - 0.5 * torch.cos(2 * torch.pi * torch.arange(bs, dtype=flow.dtype) / bs)
    else:
        win = torch.ones(bs, dtype=flow.dtype)
    segments = torch.stack([win * src[k * hop: k * hop + bs] for k in range(n_seg)])
    starts = torch.arange(n_seg, dtype=flow.dtype) * hop - pad_left

    if substeps > 1:
        offs = torch.linspace(0, bs - 1, substeps, dtype=flow.dtype)
        positions = (starts[:, None] + offs[None, :]) / frame_size
        values = []
        for key in _KEYS:
            v = sample_frames(geometry[key], positions.reshape(-1))
            values.append(v.reshape(n_seg, substeps, *v.shape[2:]).mean(1))
    else:
        positions = (starts + (bs - 1) / 2) / frame_size
        values = [sample_frames(geometry[key], positions).flatten(0, 1) for key in _KEYS]
    ir = _responses(renderer, values, temperature)

    fft_size = 1 << (bs + renderer.ir_length - 2).bit_length()
    convolved = torch.fft.irfft(
        torch.fft.rfft(segments, n=fft_size) * torch.fft.rfft(ir, n=fft_size),
        n=fft_size)[..., : bs + renderer.ir_length - 1]
    out = _ola(convolved, hop, renderer.sample_rate)
    lo = pad_left + renderer.pre_response
    return out[lo: lo + length]


def render_blocks(renderer: Renderer, geometry: dict[str, Tensor], flow: Tensor,
                  frame_size: float, temperature: float | Tensor | None = 1e-5,
                  *, substeps: int = 1, smooth: bool = False) -> Tensor:
    """(1,L) flow, geometry (1,T,sections) -> (L,) audio, all blocks batched.

    ``substeps=1, smooth=False`` is the original frozen-block renderer.
    ``substeps=0`` selects full-frame geometry coverage automatically;
    ``smooth=True`` enables COLA-cross-faded time-varying impulse responses.
    """
    if flow.ndim != 2 or flow.shape[0] != 1:
        raise ValueError("flow must be (1,L)")
    if substeps == 1 and not smooth:
        return _render_frozen(renderer, geometry, flow, frame_size, temperature)
    return _render_segments(renderer, geometry, flow, frame_size, temperature,
                            substeps, smooth)
