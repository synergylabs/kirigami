"""State-isolated Silero voice screening for scene audio.

Voice probabilities are conservative veto cues, not a privacy certificate.
"""
import io
import threading

import numpy as np
from scipy import ndimage

_FRAME = 512
_RATE = 16000
_LOCK = threading.RLock()
_MODEL = None


def ensure_model():
    """Load only the hash-verified local JIT asset; never download at runtime."""
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            import torch
            from kirigami_filters import scene_setup
            # Read bytes once, verify exactly what is loaded, avoiding a path race.
            import hashlib
            payload = scene_setup.VAD.read_bytes()
            if hashlib.sha256(payload).hexdigest() != scene_setup.VAD_SHA:
                raise ValueError('Voice detector asset hash mismatch')
            model = torch.jit.load(io.BytesIO(payload), map_location='cpu').eval()
            if not hasattr(model, 'reset_states'):
                raise ValueError('Invalid voice detector')
            _MODEL = model
        return _MODEL


def probabilities(samples):
    """Return forward/reverse probabilities in aligned 32 ms frames."""
    import torch
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Invalid detector audio')
    nframes = (len(x) + _FRAME - 1)//_FRAME
    if not nframes:
        return np.zeros(0), np.zeros(0)
    peak = float(np.max(np.abs(x)))
    if peak == 0:
        return np.zeros(nframes), np.zeros(nframes)
    # Normalize for detection only, in float64 to handle subnormal signals.
    padded = np.pad((x.astype(np.float64) / peak * (10**(-3/20))).astype(np.float32),
                    (0, nframes*_FRAME-len(x)))
    with _LOCK, torch.inference_mode():
        model = ensure_model()
        outputs = []
        for reverse in (False, True):
            model.reset_states()
            view = padded[::-1].copy() if reverse else padded
            values = np.empty(nframes, np.float64)
            for k in range(nframes):
                result = model(torch.from_numpy(view[k*_FRAME:(k+1)*_FRAME])[None], _RATE)
                if not isinstance(result, torch.Tensor) or result.numel() != 1:
                    raise ValueError('Invalid detector result')
                values[k] = float(result.item())
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError('Invalid detector probability')
            outputs.append(values[::-1].copy() if reverse else values)
        model.reset_states()
    return tuple(outputs)


def _runs_at_least(mask, length):
    starts = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)) == -1)
    out = np.zeros(len(mask), bool)
    for start, end in zip(starts, ends):
        if end - start >= length:
            out[start:end] = True
    return out


def risk_frames(forward, reverse):
    """Return core risk frames from joint or sustained strong detection."""
    f, r = np.asarray(forward, dtype=np.float64), np.asarray(reverse, dtype=np.float64)
    if (f.ndim != 1 or r.shape != f.shape or not np.isfinite(f).all() or
            not np.isfinite(r).all() or np.any((f < 0) | (f > 1)) or
            np.any((r < 0) | (r > 1))):
        raise ValueError('Invalid detector probabilities')
    # Bridge at most two frames inside a sentence before checking duration.
    joint = (f >= 0.5) & (r >= 0.5)
    padded = np.pad(joint, (2, 2))
    joint = ndimage.binary_closing(padded, structure=np.ones(3, bool))[2:-2]
    core = _runs_at_least(joint, 4)
    core |= _runs_at_least(f >= 0.9, 8)
    core |= _runs_at_least(r >= 0.9, 8)
    return core


def risk_mask(samples):
    f, r = probabilities(samples)
    core = risk_frames(f, r)
    # 128 ms lead / 160 ms tail, including phrase boundaries.
    expanded = np.zeros(len(core), bool)
    for i in np.flatnonzero(core):
        expanded[max(0, i-4):min(len(core), i+6)] = True
    return np.repeat(expanded, _FRAME)[:len(samples)]


def gate(samples, risk):
    """Mute risk regions and fade just outside them; never synthesize audio."""
    x, risk = np.asarray(samples, dtype=np.float32), np.asarray(risk, dtype=bool)
    if x.ndim != 1 or risk.shape != x.shape:
        raise ValueError('Invalid voice risk mask')
    if not risk.any():
        return x.copy()
    pass_samples = ~risk
    gain = np.minimum(ndimage.distance_transform_edt(pass_samples)/160, 1)
    return (x*gain).astype(np.float32)
