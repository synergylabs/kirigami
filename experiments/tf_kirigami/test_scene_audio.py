import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
import torch

from kirigami_filters import scene_audio as scene

ROOT = Path('.tools/auditory-v3/runner')
ROOT.mkdir(parents=True, exist_ok=True)


class FakeModel:
    def __init__(self, bad=False): self.bad = bad
    def __call__(self, x):
        if self.bad: return torch.full((1, 3, x.shape[-1]), float('nan'))
        return torch.stack((x * .75, x * .5, x * .25), dim=1)


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_boundaries_and_nonfinite(self):
        for n in (1, 15999, 48000, 96000, 96001, 144001, 200000):
            x = np.full(n, .1, dtype=np.float32)
            sfx, speech, music = scene.separate_scene(FakeModel(), x, include_music=True)
            pair = scene.separate_scene(FakeModel(), x)
            np.testing.assert_array_equal(pair[0], sfx)
            np.testing.assert_array_equal(pair[1], speech)
            np.testing.assert_allclose(music, sfx * 1.5, atol=1e-6)
            self.assertEqual(sfx.shape, x.shape); self.assertEqual(speech.shape, x.shape)
            self.assertEqual(sfx.dtype, np.float32)
            np.testing.assert_allclose(speech, sfx / 2, atol=1e-6)
            expected = scene.resample(scene.resample(x, 16000, 44100) * .5, 44100, 16000, n)
            np.testing.assert_allclose(sfx, expected, atol=1e-6)
            self.assertTrue(np.isfinite(sfx).all())
        with self.assertRaises(ValueError): scene.separate_scene(FakeModel(True), np.ones(100, np.float32))
        with self.assertRaises(ValueError): scene.separate_scene(FakeModel(), np.array([np.nan]))

    def test_guard_receives_music_and_pcm_conversion(self):
        guard = types.ModuleType('kirigami_filters.scene_guard')
        captured = []
        def protect(sfx, speech, rate, *, music):
            captured.append((sfx.copy(), speech.copy(), rate, music.copy()))
            return music
        guard.protect_scene = protect
        sfx = np.array([0.1, -0.1], np.float32)
        speech = np.zeros(2, np.float32)
        music = np.array([0.25, -0.5], np.float32)
        with patch.dict(sys.modules, {'kirigami_filters.scene_guard': guard}):
            result = scene.protected_pcm(sfx, speech, music)
            np.testing.assert_array_equal(result, [8192, -16384])
            np.testing.assert_array_equal(captured[0][3], music)
            self.assertEqual(captured[0][2], 16000)
            with self.assertRaises(ValueError): scene.protected_pcm(sfx, speech, [float('nan'), 0])

    def test_sample_rates_and_length(self):
        for rate in (8000, 16000, 44100, 48000):
            samples = np.full((rate + 37, 2), 100, np.int16)
            path = self.root / (str(rate) + '.wav')
            wavfile.write(path, rate, samples)
            out = scene.read_audio(path)
            self.assertEqual(len(out), round(len(samples) * 16000 / rate))
            self.assertTrue(np.isfinite(out).all())

    def test_integer_pcm_is_resampled_from_float64(self):
        from scipy.signal import resample_poly
        samples = np.array([32767, -32768, 131, -777, 9876] * 100, dtype=np.int16)
        path = self.root / 'resample.wav'
        wavfile.write(path, 48000, samples)
        actual = scene.read_audio(path)
        expected = resample_poly(samples.astype(np.float64) / 32768, 1, 3).astype(np.float32)
        expected = expected[:round(len(samples) / 3)]
        np.testing.assert_array_equal(actual, expected)

    def test_output_failure_and_no_boost(self):
        source, dest = self.root / 'a.wav', self.root / 'out.wav'
        wavfile.write(source, 16000, np.full(1600, 1000, np.int16))
        guard = types.ModuleType('kirigami_filters.scene_guard')
        guard.protect_scene = lambda sfx, speech, sample_rate, *, music: sfx
        with patch.dict(sys.modules, {'kirigami_filters.scene_guard': guard}), patch.object(scene, 'load_model', return_value=FakeModel()):
            scene.run(source, dest)
            rate, y = wavfile.read(dest)
            self.assertEqual(rate, 16000); self.assertEqual(y.dtype, np.int16)
            self.assertLessEqual(np.max(np.abs(y)), 1000)
            with self.assertRaises(ValueError): scene.run(source, dest)
            with self.assertRaises(ValueError): scene.run(source, source)
            dest.unlink()
            guard.protect_scene = lambda *args, **kwargs: np.array([np.nan])
            with self.assertRaises(ValueError): scene.run(source, dest)
            self.assertFalse(dest.exists())

    def test_detector_failure_writes_nothing(self):
        source, dest = self.root / 'source.wav', self.root / 'out.wav'
        wavfile.write(source, 16000, np.zeros(200, np.int16))
        guard = types.ModuleType('kirigami_filters.scene_guard')
        def unavailable(*args, **kwargs):
            raise RuntimeError('detector unavailable')
        guard.protect_scene = unavailable
        with patch.dict(sys.modules, {'kirigami_filters.scene_guard': guard}), patch.object(scene, 'load_model', return_value=FakeModel()):
            with self.assertRaises(RuntimeError): scene.run(source, dest)
        self.assertFalse(dest.exists())

    def test_model_failure_writes_nothing(self):
        source, dest = self.root / 'source.wav', self.root / 'out.wav'
        wavfile.write(source, 16000, np.zeros(200, np.int16))
        guard = types.ModuleType('kirigami_filters.scene_guard'); guard.protect_scene = lambda *x, **kwargs: x[0]
        with patch.dict(sys.modules, {'kirigami_filters.scene_guard': guard}), patch.object(scene, 'load_model', side_effect=ValueError('bad model')):
            with self.assertRaises(ValueError): scene.run(source, dest)
        self.assertFalse(dest.exists())

    def test_directory_validation_no_partial_output(self):
        source, dest = self.root / 'in', self.root / 'out'
        source.mkdir()
        wavfile.write(source / 'a.wav', 16000, np.zeros(200, dtype=np.int16))
        (source / 'b.wav').write_bytes(b'not a wave')
        guard = types.ModuleType('kirigami_filters.scene_guard'); guard.protect_scene = lambda *x, **kwargs: x[0]
        with patch.dict(sys.modules, {'kirigami_filters.scene_guard': guard}), patch.object(scene, 'load_model', return_value=FakeModel()):
            with self.assertRaises(Exception): scene.run(source, dest)
        self.assertFalse(dest.exists())


if __name__ == '__main__': unittest.main()
