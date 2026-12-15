"""Event-first privacy guard over mono SFX and speech estimates.

The speech estimate is used only for rejection; output comes from the SFX
estimate and, if supplied, independently supported regions of the music
estimate. This heuristic cannot guarantee privacy if speech is missed.
"""
import numpy as np
from scipy import ndimage, signal

_RATE = 16000
_HOP = 160
_WIN = 320


def _copy_coherence(a, b, frame_index, window=800):
    # Sliding broadband normalized correlation at short positive/negative lags.
    # Downsample for bounded work; smooth over 200 ms, not individual syllables.
    x = a[::2].astype(np.float64)
    y = b[::2].astype(np.float64)
    px = ndimage.uniform_filter1d(x*x, size=window*2, mode='constant')
    best = np.zeros(len(x), dtype=np.float64)
    for lag in range(-160, 161, 2):
        shifted = np.zeros_like(y)
        if lag < 0:
            shifted[:lag] = y[-lag:]
        elif lag > 0:
            shifted[lag:] = y[:-lag]
        else:
            shifted[:] = y
        py = ndimage.uniform_filter1d(shifted*shifted, size=window*2, mode='constant')
        cross = ndimage.uniform_filter1d(x*shifted, size=window*2, mode='constant')
        corr = np.abs(cross) / np.sqrt(np.maximum(px*py, 1e-30))
        np.maximum(best, corr, out=best)
    return best[np.minimum(frame_index // 2, len(best)-1)]


def _frames(x, indices):
    power = ndimage.uniform_filter1d(x.astype(np.float64)**2, size=_WIN,
                                     mode='constant')
    return np.sqrt(np.maximum(power[indices], 0))


def _regions(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def _gate(mask, length):
    # Connect nearby detections and include original attack and decay. Linear
    # fades are outside detected spans, so transient timbre stays untouched.
    mask = ndimage.binary_closing(mask, structure=np.ones(9, bool), border_value=0)
    env = np.zeros(length, dtype=np.float32)
    for first, last in _regions(mask):
        start = max(0, first*_HOP - 240)
        end = min(length, (last-1)*_HOP + 1600)
        env[start:end] = 1
    fade = 160
    for start, end in list(_regions(env > 0)):
        count = min(fade, end-start)
        env[start:start+count] = np.minimum(env[start:start+count], np.linspace(0, 1, count))
        env[end-count:end] = np.minimum(env[end-count:end], np.linspace(1, 0, count))
    return env


def _render_events(a, b, env):
    # A single SFX/speech coherence mask per event (with context), rather than
    # an inverse mask following speech syllables. The speech stem is never mixed.
    out = np.zeros(len(a), np.float32)
    for start, end in _regions(env > 0):
        left, right = max(0, start-4000), min(len(a), end+4000)
        x, y = a[left:right], b[left:right]
        pad = max(0, 512-len(x))
        _, _, xa = signal.stft(np.pad(x, (0, pad)), fs=_RATE, nperseg=512,
                               noverlap=384, boundary='zeros', padded=True)
        _, _, xb = signal.stft(np.pad(y, (0, pad)), fs=_RATE, nperseg=512,
                               noverlap=384, boundary='zeros', padded=True)
        pa = np.mean(np.abs(xa)**2, axis=1)
        pb = np.mean(np.abs(xb)**2, axis=1)
        cross = np.mean(xa * np.conj(xb), axis=1)
        # Average neighboring bins for stable estimates on weak spectral tails.
        pa = ndimage.uniform_filter1d(pa, size=3)
        pb = ndimage.uniform_filter1d(pb, size=3)
        cr = ndimage.uniform_filter1d(cross.real, size=3)
        ci = ndimage.uniform_filter1d(cross.imag, size=3)
        coh = (cr*cr + ci*ci) / np.maximum(pa*pb, 1e-30)
        veto = (coh > 0.40) & (pb > 0.01*pa)
        veto = ndimage.binary_dilation(veto, structure=np.ones(5, bool))
        xa[veto, :] = 0
        _, rendered = signal.istft(xa, fs=_RATE, nperseg=512, noverlap=384,
                                    input_onesided=True, boundary=True)
        out[start:end] = rendered[start-left:end-left] * env[start:end]
    return out


def _protect_block(sfx, speech, sample_rate):
    """Return finite float32 SFX with uncertain time regions muted.

    Invalid input fails closed to a zero array with the SFX first dimension.
    """
    try:
        a = np.asarray(sfx, dtype=np.float32)
        b = np.asarray(speech, dtype=np.float32)
        n = len(a) if a.ndim else 0
        if (sample_rate != _RATE or a.ndim != 1 or b.ndim != 1 or
                a.shape != b.shape or not np.isfinite(a).all() or
                not np.isfinite(b).all()):
            return np.zeros(n, np.float32)
        if not n:
            return np.zeros(0, np.float32)
        idx = np.arange(0, n, _HOP)
        rms = _frames(a, idx)
        srms = _frames(b, idx)
        speech_peak = ndimage.maximum_filter1d(srms, size=201, mode='nearest')
        speech_level = ndimage.uniform_filter1d(srms, size=25, mode='nearest')
        floor = ndimage.percentile_filter(rms, 20, size=201, mode='nearest')
        coherence = _copy_coherence(a, b, idx)
        # Require positive SFX energy above its own slow floor and sufficient
        # level against speech; reject coherent copies in the whole region.
        events = ((rms > np.maximum(floor * 4.0, 1e-8)) &
                  (rms > 0.35*speech_level) & (rms > 0.032*speech_peak))
        local_coherence = _copy_coherence(a, b, idx, window=120)
        # A decisive independent attack can rise above a longer copy region.
        # Short correlation still rejects scaled copies, including delays.
        events &= ((coherence < 0.60) |
                   ((local_coherence < 0.55) & (rms > 0.4*speech_level) &
                    (srms > 0.032*speech_peak)))
        # Require a minimum of two adjacent 10 ms frames.
        events = ndimage.binary_opening(events, structure=np.ones(2, bool))
        # A tonal sustained source can be activity even without onset contrast.
        # Require it to be much stronger than nearby estimated speech.
        spectral_window = 1024
        padded = max(0, spectral_window - n)
        _, _, spectrum = signal.stft(np.pad(a, (0, padded)), fs=_RATE,
                                     nperseg=spectral_window,
                                     noverlap=spectral_window-_HOP,
                                     boundary='zeros', padded=True)
        spectral_power = np.abs(spectrum[:, :len(idx)])**2
        # Stable peaks above their local SFX-only spectral background supply
        # evidence for a sustained mechanical tone without speech-shaped cuts.
        smooth = ndimage.uniform_filter1d(spectral_power, size=51, axis=1)
        baseline = ndimage.median_filter(smooth, size=(31, 1))
        significant = smooth > np.max(smooth, axis=0, keepdims=True)*0.001
        contrast = np.where(significant, smooth / np.maximum(baseline, 1e-25), 0)
        tonal = np.max(contrast[10:450], axis=0) > 8
        tonal &= (rms > 1e-6) & (speech_peak < 0.05*rms)
        tonal = ndimage.minimum_filter1d(tonal.astype(np.uint8), size=31,
                                         mode='constant') > 0
        # A stable tone must be connected to an actual SFX onset, otherwise
        # stationary tonal background can open indefinitely during speech gaps.
        onset_near = ndimage.maximum_filter1d(events.astype(np.uint8), size=121) > 0
        tonal_regions, count = ndimage.label(tonal)
        for label in range(1, count + 1):
            region = tonal_regions == label
            if np.any(onset_near & region) or np.all(speech_peak[region] == 0):
                events |= region
        env = _gate(events, n)
        out = _render_events(a, b, env)
        if not np.isfinite(out).all():
            return np.zeros(n, np.float32)
        return out.astype(np.float32)
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        try:
            return np.zeros(len(sfx), np.float32)
        except (TypeError, ValueError):
            return np.zeros(0, np.float32)


def protect(sfx, speech, sample_rate, *, music=None):
    """Guard any-length 16 kHz mono estimates; invalid input returns silence."""
    try:
        a = np.asarray(sfx, dtype=np.float32)
        b = np.asarray(speech, dtype=np.float32)
        n = len(a) if a.ndim else 0
        if (sample_rate != _RATE or a.ndim != 1 or b.ndim != 1 or
                a.shape != b.shape or not np.isfinite(a).all() or
                not np.isfinite(b).all()):
            return np.zeros(n, np.float32)
        if music is not None:
            music = np.asarray(music, dtype=np.float32)
            if (music.ndim != 1 or music.shape != a.shape or
                    not np.isfinite(music).all()):
                return np.zeros(n, np.float32)
        out = np.zeros(n, np.float32)
        block, context = 480000, 32000  # multiples of the analysis hop
        for start in range(0, n, block):
            end = min(start + block, n)
            left, right = max(0, start-context), min(n, end+context)
            part = _protect_block(a[left:right], b[left:right], sample_rate)
            if music is not None:
                part += _music_block(music[left:right], a[left:right], b[left:right])
            out[start:end] = part[start-left:end-left]
        return out if np.isfinite(out).all() else np.zeros(n, np.float32)
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        try:
            return np.zeros(len(sfx), np.float32)
        except (TypeError, ValueError):
            return np.zeros(0, np.float32)


def _music_block(music, sfx, speech):
    """Admit only long, rising foreground evidence in the untrusted estimate."""
    n = len(music)
    if not n:
        return np.zeros(0, np.float32)
    idx = np.arange(0, n, _HOP)
    mr = _frames(music, idx)
    ar = _frames(sfx, idx)
    br = _frames(speech, idx)
    slow = ndimage.uniform_filter1d(mr, size=20, mode='nearest')
    floor = ndimage.percentile_filter(slow, 20, size=401, mode='nearest')
    sfx_level = ndimage.uniform_filter1d(ar, size=20, mode='nearest')
    speech_peak = ndimage.maximum_filter1d(br, size=201, mode='nearest')
    speech_level = ndimage.uniform_filter1d(br, size=25, mode='nearest')
    candidate = ((slow > np.maximum(3*floor, 1e-6)) &
                 (slow > 1.2*sfx_level) &
                 (slow > 0.75*speech_level) & (slow > 0.032*speech_peak))
    candidate &= _copy_coherence(music, speech, idx) < 0.45
    candidate = ndimage.binary_opening(candidate, structure=np.ones(20, bool))
    return _render_events(music, speech, _gate(candidate, n))




def protect_scene(sfx, speech, sample_rate, *, music=None):
    """Apply V6 event selection and independent voice vetoes, failing closed.

    Voice screening is heuristic and does not certify privacy. Missing or
    invalid detector assets, probabilities, or input raise an exception.
    """
    from kirigami_filters import voice_guard

    a = np.asarray(sfx, dtype=np.float32)
    b = np.asarray(speech, dtype=np.float32)
    m = np.zeros_like(a) if music is None else np.asarray(music, dtype=np.float32)
    if (sample_rate != _RATE or a.ndim != 1 or b.shape != a.shape or
            m.shape != a.shape or not np.isfinite(a).all() or
            not np.isfinite(b).all() or not np.isfinite(m).all()):
        raise ValueError('Invalid scene estimates')
    voice_guard.ensure_model()
    if not len(a):
        return np.zeros(0, np.float32)

    sfx_risk = voice_guard.risk_mask(a)
    music_risk = voice_guard.risk_mask(m)
    # Compute support on original estimates, so gating cannot open new events.
    sfx_selected = protect(a, b, sample_rate)
    music_selected = np.zeros_like(a)
    if not np.any(music_risk):
        for start in range(0, len(a), 480000):
            end = min(start + 480000, len(a))
            left, right = max(0, start-32000), min(len(a), end+32000)
            part = _music_block(m[left:right], a[left:right], b[left:right])
            music_selected[start:end] = part[start-left:end-left]
    combined = voice_guard.gate(sfx_selected, sfx_risk) + music_selected
    # An independent second pass catches material not flagged in full stems.
    final_risk = voice_guard.risk_mask(combined)
    result = voice_guard.gate(combined, final_risk)
    if result.shape != a.shape or not np.isfinite(result).all():
        raise ValueError('Invalid screened scene output')
    return result
