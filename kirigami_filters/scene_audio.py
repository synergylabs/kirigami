"""Offline DBS-TIGER scene audio filtering. Only guarded SFX is written."""
import argparse
import importlib
import importlib.machinery
import importlib.util
from math import gcd
import os
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch

from kirigami_filters import scene_setup

MODEL_RATE = 44100
RATE = 16000
ARCHIVE_ROOT = 'Dynamic-Band-Splitting-ff526463a58ee0278e7bd05c4b8bce112b743e34'


def load_model():
    """Load and validate the pinned model, using authenticated code from the ZIP."""
    scene_setup.verify(scene_setup.SOURCE, scene_setup.SOURCE_SHA)
    scene_setup.verify(scene_setup.WEIGHTS, scene_setup.WEIGHTS_SHA)
    threads = int(os.environ.get('KIRIGAMI_SCENE_THREADS', '6'))
    if not 1 <= threads <= 64:
        raise ValueError('KIRIGAMI_SCENE_THREADS must be between 1 and 64')
    torch.set_num_threads(threads)
    # Install only the authenticated package using its ZIP-backed package path.
    # Do not put the archive or extracted repository on global sys.path.
    archive_path = str(scene_setup.SOURCE) + '/' + ARCHIVE_ROOT
    expected = archive_path.replace('\\', '/')
    for name, loaded in list(sys.modules.items()):
        if name.startswith('dbs.'):
            origin = str(getattr(loaded, '__file__', '')).replace('\\', '/')
            if not origin.startswith(expected + '/dbs/'):
                raise RuntimeError('An unrelated dbs module is already loaded')
    existing = sys.modules.get('dbs')
    if existing is not None:
        origin = str(getattr(existing, '__file__', '')).replace('\\', '/')
        if not origin.startswith(expected + '/dbs/'):
            raise RuntimeError('An unrelated dbs package is already loaded')
    else:
        spec = importlib.machinery.PathFinder.find_spec('dbs', [archive_path])
        if spec is None or spec.loader is None:
            raise RuntimeError('Pinned archive does not contain dbs')
        module = importlib.util.module_from_spec(spec)
        sys.modules['dbs'] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop('dbs', None)
            raise
    from safetensors.torch import load_file
    DBSTIGER = importlib.import_module('dbs.models.tiger').DBSTIGER
    model = DBSTIGER().cpu().eval()
    model.load_state_dict(load_file(str(scene_setup.WEIGHTS), device='cpu'), strict=True)
    if model.sample_rate != MODEL_RATE or any(not torch.isfinite(p).all() for p in model.state_dict().values()):
        raise ValueError('Invalid model parameters or sample rate')
    return model


def resample(x, src, dst, length=None):
    if src <= 0 or dst <= 0:
        raise ValueError('Invalid sample rate')
    factor = gcd(src, dst)
    out = signal.resample_poly(x, dst // factor, src // factor).astype(np.float32) if src != dst else np.asarray(x, dtype=np.float32).copy()
    if length is not None:
        out = out[:length]
        if len(out) < length:
            out = np.pad(out, (0, length - len(out)))
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite audio after resampling')
    return out


def separate_scene(model, mono16, *, include_music=False):
    """Return SFX and speech estimates, and optionally music, as mono float32 at 16 kHz."""
    x = np.asarray(mono16, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty mono audio')
    converted = resample(x, RATE, MODEL_RATE)
    length = len(converted)
    chunk, hop = 6 * MODEL_RATE, 3 * MODEL_RATE
    indices = [1, 2, 0] if include_music else [1, 2]
    accum = np.zeros((len(indices), length), dtype=np.float64)
    weights = np.zeros(length, dtype=np.float64)
    starts = list(range(0, max(1, length - chunk + 1), hop))
    if starts[-1] + chunk < length:
        starts.append(starts[-1] + hop)
    for start in starts:
        valid = min(chunk, length - start)
        # Official evaluation leaves clips above 3 seconds unpadded.
        size = valid if length <= chunk and valid > hop else chunk
        piece = np.zeros(size, dtype=np.float32)
        piece[:valid] = converted[start:start + valid]
        with torch.inference_mode():
            estimate = model(torch.from_numpy(piece)[None, :])
        if isinstance(estimate, (tuple, list)):
            estimate = estimate[0]
        if not isinstance(estimate, torch.Tensor):
            raise ValueError('Invalid model output')
        estimate = estimate.detach().cpu().numpy()
        if estimate.ndim == 4 and estimate.shape[2] == 1:
            estimate = estimate[:, :, 0, :]
        if estimate.shape != (1, 3, size) or not np.isfinite(estimate).all():
            raise ValueError('Invalid or nonfinite model output')
        window = np.ones(valid, dtype=np.float64)
        fade = min(hop, valid)
        if start > 0:
            window[:fade] = np.linspace(0, 1, fade, endpoint=False)
        if start + valid < length:
            window[-fade:] = np.minimum(window[-fade:], np.linspace(1, 0, fade, endpoint=False))
        accum[:, start:start + valid] += estimate[0, indices, :valid] * window
        weights[start:start + valid] += window
    if np.any(weights <= 0):
        raise ValueError('Uncovered audio samples')
    accum /= weights
    return tuple(resample(y.astype(np.float32), MODEL_RATE, RATE, len(x)) for y in accum)


def read_audio(path):
    rate, raw = wavfile.read(path)
    if not 8000 <= rate <= 192000 or raw.ndim not in (1, 2) or not len(raw) or (raw.ndim == 2 and raw.shape[1] not in (1, 2)):
        raise ValueError(f'Unsupported WAV format: {path}')
    if raw.dtype.kind == 'u':
        info = np.iinfo(raw.dtype); x = (raw.astype(np.float64) - (info.max + 1) / 2) / ((info.max + 1) / 2)
    elif raw.dtype.kind == 'i':
        info = np.iinfo(raw.dtype); x = raw.astype(np.float64) / (1 << (info.bits - 1))
    elif raw.dtype.kind == 'f':
        x = raw.astype(np.float64)
    else:
        raise ValueError('Unsupported WAV sample type')
    if not np.isfinite(x).all() or np.any(np.abs(x) > 1):
        raise ValueError('Input contains nonfinite or out-of-range samples')
    if x.ndim == 2:
        x = x.mean(axis=1)
    target = round(len(x) * RATE / rate)
    if target < 1:
        raise ValueError('Input is too short')
    return resample(x, rate, RATE, target)


def protected_pcm(sfx, speech, music):
    """Apply the guard to estimates and produce attenuated-only mono PCM16."""
    from kirigami_filters.scene_guard import protect_scene
    values = [np.asarray(x, dtype=np.float32) for x in (sfx, speech, music)]
    if any(x.ndim != 1 or not len(x) or x.shape != values[0].shape or not np.isfinite(x).all() for x in values):
        raise ValueError('Invalid model estimates')
    protected = np.asarray(protect_scene(values[0], values[1], RATE, music=values[2]), dtype=np.float32)
    if protected.shape != values[0].shape or not np.isfinite(protected).all():
        raise ValueError('Invalid guard output')
    peak = float(np.max(np.abs(protected)))
    if peak > 1:
        protected = protected / peak
    return np.rint(np.clip(protected, -1, 1 - 1/32768) * 32768).astype('<i2')


def run(input_path, output_path):
    source, dest = Path(input_path), Path(output_path)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == '.wav')
        if not files or (dest.exists() and not dest.is_dir()):
            raise ValueError('Input directory must contain WAV files and output must be a directory')
        targets = [dest / f.name for f in files]
    elif source.is_file() and source.suffix.lower() == '.wav':
        files, targets = [source], [dest]
        if dest.suffix.lower() != '.wav':
            raise ValueError('Single-file output must be a WAV path')
    else:
        raise ValueError('Input must be a WAV or a directory of WAV files')
    source_paths = {p.resolve() for p in files}
    if len({p.resolve() for p in targets}) != len(targets) or any(p.exists() or p.resolve() in source_paths for p in targets):
        raise ValueError('Output already exists or overlaps input')
    # Validate every input before expensive inference or any output creation.
    inputs = [read_audio(p) for p in files]
    model = load_model()
    outputs = []
    for x in inputs:
        sfx, speech, music = separate_scene(model, x, include_music=True)
        outputs.append(protected_pcm(sfx, speech, music))
    written = []
    try:
        for target, samples in zip(targets, outputs):
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                written.append(target)
                wavfile.write(f, RATE, samples)
    except Exception:
        for target in written:
            target.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('output')
    args = parser.parse_args()
    try:
        run(args.input, args.output)
    except Exception as exc:
        print(f'Scene filtering failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
