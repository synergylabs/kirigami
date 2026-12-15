import unittest
from unittest import mock
import numpy as np
from scipy import signal
from kirigami_filters.scene_guard import protect


class SceneGuardTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(582)
        self.rng = rng
        self.n = 48000
        self.t = np.arange(self.n) / 16000
        self.speech = signal.sosfilt(signal.butter(3, [150, 3200], fs=16000,
            btype='bandpass', output='sos'), rng.standard_normal(self.n)).astype(np.float32)
        self.speech *= (np.sin(2*np.pi*2*self.t) > 0).astype(np.float32)

    def test_speech_copies_are_exact_silence(self):
        for lag in (0, 80, 160, 320):
            shifted = np.pad(self.speech, (lag, 0))[:self.n]
            for gain in (0.0001, 0.25, 1.0):
                with self.subTest(lag=lag, gain=gain):
                    np.testing.assert_array_equal(protect(gain*shifted, self.speech, 16000),
                                                  np.zeros(self.n, np.float32))

    def test_stationary_noise_with_speech_does_not_make_voice_shaped_holes(self):
        rain = 0.03*self.rng.standard_normal(self.n).astype(np.float32)
        out = protect(rain + 0.2*self.speech, self.speech, 16000)
        np.testing.assert_array_equal(out, np.zeros(self.n, np.float32))

    def test_decisive_independent_transient_in_overlap(self):
        event = np.zeros(self.n, np.float32)
        event[18000:18640] = (0.8*np.sin(2*np.pi*6000*self.t[:640]) *
                              signal.windows.hann(640)).astype(np.float32)
        mixture = event + 0.25*self.speech
        out = protect(mixture, self.speech, 16000)
        self.assertGreater(np.linalg.norm(out), 0.85*np.linalg.norm(event))
        self.assertLess(np.linalg.norm(out-event), 0.25*np.linalg.norm(event))
        self.assertEqual(np.argmax(abs(out)), np.argmax(abs(event)))

    def test_tonal_sustained_when_speech_estimate_silent(self):
        tone = (0.2*np.sin(2*np.pi*750*self.t)).astype(np.float32)
        out = protect(tone, np.zeros(self.n), 16000)
        self.assertGreater(np.linalg.norm(out), 0.8*np.linalg.norm(tone))

    def test_identical_input_and_boundaries(self):
        np.testing.assert_array_equal(protect(self.speech, self.speech, 16000), np.zeros(self.n))
        for n in (0, 1, 40, 319, 320, 321):
            x = self.rng.standard_normal(n).astype(np.float32)
            out = protect(x, np.zeros(n), 16000)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_array_equal(out, protect(x, np.zeros(n), 16000))
        for x, y, rate in (([1, np.nan], [1, 1], 16000), ([1, 2], [1], 16000),
                           ([1, 2], [1, 2], 44100), ([[1], [2]], [1, 2], 16000)):
            np.testing.assert_array_equal(protect(x, y, rate), np.zeros(2))


    def test_optional_music_is_gated_and_untrusted(self):
        n = 64000
        t = np.arange(n)/16000
        silence = np.zeros(n, np.float32)
        motor = silence.copy()
        motor[16000:32000] = (0.3*np.sin(2*np.pi*300*t[:16000])).astype(np.float32)
        out = protect(silence, silence, 16000, music=motor)
        self.assertGreater(np.linalg.norm(out), 0.8*np.linalg.norm(motor))
        independent = self.rng.standard_normal(n).astype(np.float32)*0.08
        overlapping = protect(silence, independent, 16000, music=motor)
        self.assertGreater(np.linalg.norm(overlapping), 0.7*np.linalg.norm(motor))
        stable = (0.3*np.sin(2*np.pi*300*t)).astype(np.float32)
        np.testing.assert_array_equal(protect(silence, silence, 16000, music=stable), silence)
        np.testing.assert_array_equal(protect(silence, motor, 16000, music=motor), silence)
        np.testing.assert_array_equal(protect(silence, silence, 16000, music=[np.nan]), silence)

    def test_chunk_boundary_does_not_cut_event(self):
        n = 490000
        x = np.zeros(n, np.float32)
        t = np.arange(12000)/16000
        x[474000:486000] = 0.2*np.sin(2*np.pi*750*t)
        out = protect(x, np.zeros(n, np.float32), 16000)
        np.testing.assert_allclose(out[476000:484000], x[476000:484000], atol=1e-5)

    def test_music_click_sequence(self):
        n = 64000
        x = np.zeros(n, np.float32)
        for start in range(16000, 32000, 1600):
            x[start:start+80] = signal.windows.hann(80)*0.5
        out = protect(np.zeros(n), np.zeros(n), 16000, music=x)
        self.assertGreater(np.linalg.norm(out), 0.5*np.linalg.norm(x))

    def test_long_silent_input(self):
        n = 500000
        x = np.zeros(n, np.float32)
        np.testing.assert_array_equal(protect(x, x, 16000), x)


class VoiceGuardTests(unittest.TestCase):
    def test_joint_sustained_and_bridging(self):
        from kirigami_filters.voice_guard import risk_frames
        f = np.zeros(30); r = np.zeros(30)
        f[3:5] = r[3:5] = 0.99
        self.assertFalse(risk_frames(f, r).any())
        f[10:12] = r[10:12] = 0.7
        f[13:15] = r[13:15] = 0.7
        result = risk_frames(f, r)
        self.assertTrue(result[10:15].all())
        self.assertFalse(result[3:5].any())
        f[:] = 0; r[:] = 0; f[8:16] = 0.95
        self.assertTrue(risk_frames(f, r)[8:16].all())
        f[15] = 0
        self.assertFalse(risk_frames(f, r).any())
        f[0] = np.nan
        with self.assertRaises(ValueError):
            risk_frames(f, r)

    def test_post_mix_backstop_and_full_clip_veto(self):
        from kirigami_filters import scene_guard, voice_guard
        n = 8192
        a = np.ones(n, np.float32)
        z = np.zeros(n, np.float32)
        no = np.zeros(n, bool)
        all_risk = np.ones(n, bool)
        with mock.patch.object(voice_guard, 'ensure_model'), \
             mock.patch.object(voice_guard, 'risk_mask', side_effect=[no, no, all_risk]), \
             mock.patch.object(scene_guard, 'protect', return_value=a), \
             mock.patch.object(scene_guard, '_music_block', return_value=z):
            out = scene_guard.protect_scene(a, z, 16000, music=z)
            np.testing.assert_array_equal(out, z)
        with mock.patch.object(voice_guard, 'ensure_model'), \
             mock.patch.object(voice_guard, 'risk_mask', side_effect=[all_risk, no, no]), \
             mock.patch.object(scene_guard, 'protect', return_value=a), \
             mock.patch.object(scene_guard, '_music_block', return_value=z):
            out = scene_guard.protect_scene(a, z, 16000, music=z)
            np.testing.assert_array_equal(out, z)

    def test_detector_failure_is_not_a_certificate(self):
        from kirigami_filters import scene_guard, voice_guard
        x = np.ones(1024, np.float32)
        with mock.patch.object(voice_guard, 'ensure_model', side_effect=OSError('missing')):
            with self.assertRaises(OSError):
                scene_guard.protect_scene(x, x, 16000)
        with mock.patch.object(voice_guard, 'ensure_model'), \
             mock.patch.object(voice_guard, 'risk_mask', side_effect=ValueError('bad probability')):
            with self.assertRaises(ValueError):
                scene_guard.protect_scene(x, x, 16000)


if __name__ == '__main__':
    unittest.main()
