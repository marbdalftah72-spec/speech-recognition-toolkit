import math, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speech_toolkit.audio import (AudioBuffer, write_wav_bytes, read_wav_bytes, frame_signal,
    resample_linear, normalize_peak, synthesize_tone, synthesize_speech_like, concatenate, silence)
from speech_toolkit.features import (hamming_window, dft_magnitudes, hz_to_mel, mel_to_hz,
    mel_filterbank, mfcc_frame, zero_crossing_rate, extract_features, delta_features, cmvn, mean_vector)
from speech_toolkit.preprocess import (remove_dc, pre_emphasis, de_emphasis, automatic_gain_control,
    spectral_gate, trim_silence, signal_to_noise_ratio_db, estimate_noise_floor)
from speech_toolkit.vad import detect_speech_segments, speech_ratio, endpoint, smooth_decisions

class TestAudio(unittest.TestCase):
    def test_wav_roundtrip(self):
        buf = synthesize_tone(220, 0.5)
        back = read_wav_bytes(write_wav_bytes(buf))
        self.assertEqual(back.sample_rate, 16000)
        self.assertAlmostEqual(back.duration_s, 0.5, places=2)
        self.assertAlmostEqual(back.peak(), buf.peak(), delta=0.01)
    def test_duration_and_rms(self):
        buf = AudioBuffer([0.5]*16000, 16000)
        self.assertEqual(buf.duration_s, 1.0); self.assertAlmostEqual(buf.rms(), 0.5)
    def test_framing(self):
        frames = frame_signal([0.0]*1000, 256, 128)
        self.assertTrue(all(len(f) == 256 for f in frames)); self.assertGreater(len(frames), 5)
    def test_framing_invalid(self):
        with self.assertRaises(ValueError): frame_signal([1], 0, 1)
    def test_resample_down(self):
        buf = synthesize_tone(220, 1.0, 16000)
        down = resample_linear(buf, 8000)
        self.assertEqual(down.sample_rate, 8000); self.assertAlmostEqual(down.duration_s, 1.0, places=2)
    def test_normalize_peak(self):
        buf = normalize_peak(AudioBuffer([0.1, -0.2], 16000), 0.9)
        self.assertAlmostEqual(buf.peak(), 0.9, places=6)
    def test_silence_and_concat(self):
        buf = concatenate([silence(0.5), synthesize_tone(220, 0.5)])
        self.assertAlmostEqual(buf.duration_s, 1.0, places=3)
    def test_concat_rate_mismatch(self):
        with self.assertRaises(ValueError):
            concatenate([AudioBuffer([0], 8000), AudioBuffer([0], 16000)])
    def test_slice(self):
        buf = synthesize_tone(220, 2.0)
        self.assertAlmostEqual(buf.slice_seconds(0.5, 1.0).duration_s, 0.5, places=3)
    def test_speech_like_nonempty(self):
        buf = synthesize_speech_like(0.5); self.assertGreater(buf.peak(), 0.05)

class TestFeatures(unittest.TestCase):
    def test_hamming(self):
        w = hamming_window(10); self.assertEqual(len(w), 10); self.assertLess(w[0], w[5])
    def test_dft_peak_at_tone(self):
        frame = [math.sin(2*math.pi*4*i/64) for i in range(64)]
        mags = dft_magnitudes(frame)
        self.assertEqual(max(range(len(mags)), key=lambda i: mags[i]), 4)
    def test_mel_roundtrip(self):
        self.assertAlmostEqual(mel_to_hz(hz_to_mel(1000)), 1000, delta=1.0)
    def test_filterbank_shape(self):
        fb = mel_filterbank(26, 512, 16000)
        self.assertEqual(len(fb), 26); self.assertTrue(all(len(f) == 257 for f in fb))
    def test_mfcc_dim(self):
        self.assertEqual(len(mfcc_frame([0.1]*400, 16000)), 13)
    def test_zcr(self):
        self.assertGreater(zero_crossing_rate([1,-1,1,-1]), 0.9)
        self.assertEqual(zero_crossing_rate([1,1,1]), 0.0)
    def test_extract_features(self):
        rows = extract_features(synthesize_tone(220, 0.5))
        self.assertGreater(len(rows), 40)
        self.assertEqual(len(rows[0]["mfcc"]), 13)
        self.assertIn("centroid_hz", rows[0])
    def test_delta_and_cmvn(self):
        matrix = [[float(i), float(i*2)] for i in range(10)]
        self.assertEqual(len(delta_features(matrix)), 10)
        normed = cmvn(matrix)
        self.assertAlmostEqual(mean_vector(normed)[0], 0.0, places=6)

class TestPreprocessVad(unittest.TestCase):
    def test_remove_dc(self):
        buf = remove_dc(AudioBuffer([0.5]*100, 16000))
        self.assertAlmostEqual(sum(buf.samples), 0.0, places=6)
    def test_pre_de_emphasis_roundtrip(self):
        buf = synthesize_tone(220, 0.2)
        back = de_emphasis(pre_emphasis(buf))
        self.assertAlmostEqual(back.samples[100], buf.samples[100], delta=0.01)
    def test_agc(self):
        buf = automatic_gain_control(AudioBuffer([0.01]*1000, 16000), target_rms=0.1)
        self.assertAlmostEqual(buf.rms(), 0.1, delta=0.01)
    def test_trim_silence(self):
        buf = concatenate([silence(0.5), synthesize_tone(220, 0.5), silence(0.5)])
        self.assertLess(trim_silence(buf).duration_s, 0.8)
    def test_snr(self):
        sig = AudioBuffer([1.0]*100, 16000); noise = AudioBuffer([0.1]*100, 16000)
        self.assertAlmostEqual(signal_to_noise_ratio_db(sig, noise), 20.0, places=4)
    def test_spectral_gate_keeps_length(self):
        buf = synthesize_speech_like(0.5)
        self.assertEqual(len(spectral_gate(buf).samples), len(buf.samples))
    def test_noise_floor(self):
        self.assertGreaterEqual(estimate_noise_floor(synthesize_tone(220, 0.5)), 0.0)
    def test_vad_finds_speech(self):
        buf = concatenate([silence(0.5), synthesize_tone(220, 1.0), silence(0.5)])
        segs = detect_speech_segments(buf)
        self.assertTrue(segs); self.assertLess(segs[0].start_s, 0.8)
    def test_vad_silence_none(self):
        self.assertEqual(detect_speech_segments(silence(1.0)), [])
    def test_speech_ratio_and_endpoint(self):
        buf = concatenate([silence(0.5), synthesize_tone(220, 1.0)])
        self.assertGreater(speech_ratio(buf), 0.3)
        ep = endpoint(buf); self.assertIsNotNone(ep); self.assertGreater(ep[1], ep[0])
    def test_smooth_hangover(self):
        out = smooth_decisions([True, True, False, False, False, False], hangover=2)
        self.assertTrue(out[2]); self.assertFalse(out[5])

if __name__ == "__main__":
    unittest.main()
