"""Verify, or explicitly download, the pinned offline scene model assets.

Run `python -m kirigami_filters.scene_setup --download` once to fetch missing
assets. Inference itself never downloads. Dependency installation is separate.
"""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent / '.tools' / 'auditory-v3'
SOURCE = ROOT / 'dbs' / 'source.zip'
WEIGHTS = ROOT / 'tiger' / 'model.safetensors'
VAD = ROOT / 'voice' / 'silero_vad.jit'
SOURCE_SHA = 'd5c94d606dfcd1aec0de0b79f10d6d35705fcef78e60476cc25e8c9577e49f0b'
WEIGHTS_SHA = '3d8205743f2a6f5a6704f5d4104d7cf5bf7bf02dab2fd728da31f4c69225cadb'
VAD_SHA = '07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a'
ASSETS = (
    (SOURCE, SOURCE_SHA, 'https://codeload.github.com/JusperLee/Dynamic-Band-Splitting/zip/ff526463a58ee0278e7bd05c4b8bce112b743e34'),
    (WEIGHTS, WEIGHTS_SHA, 'https://huggingface.co/JusperLee/DBS-TIGER-DnR/resolve/22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b/model.safetensors'),
    (VAD, VAD_SHA, 'https://raw.githubusercontent.com/snakers4/silero-vad/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad.jit'),
)


def verify(path, expected):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f'Asset hash mismatch: {path}')


def setup(download=False):
    for path, expected, url in ASSETS:
        if path.exists():
            verify(path, expected)
            continue
        if not download:
            raise FileNotFoundError(f'Missing {path}. Run scene_setup --download to fetch pinned assets.')
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.scene-', delete=False) as f:
            tmp = Path(f.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open('wb') as dst:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)
            verify(tmp, expected)
            # Never replace an existing asset.
            with path.open('xb') as dst, tmp.open('rb') as src:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)
        finally:
            tmp.unlink(missing_ok=True)
    print('Pinned scene assets verified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    setup(args.download)


if __name__ == '__main__':
    main()
