"""Pruebas reales con FFmpeg: normalización lineal, pausas, unión y exportación WAV/MP3."""

from __future__ import annotations

import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vozora_studio.audio_pipeline import (
    AudioPipeline,
    NormalizationConfig,
    generate_silence_wav,
    get_wav_info,
    write_pcm16_wav,
)


def _make_harmonic_signal(
    duration_s: float,
    sample_rate: int = 24000,
    amplitude: float = 0.2,
    base_hz: float = 220.0,
) -> list[float]:
    n = int(round(duration_s * sample_rate))
    samples: list[float] = []
    for i in range(n):
        t = i / float(sample_rate)
        # Señal multiarmónica parecida a una vocal sostenida para medir sonoridad/linealidad.
        val = (
            0.65 * math.sin(2.0 * math.pi * base_hz * t)
            + 0.25 * math.sin(2.0 * math.pi * (base_hz * 2.0) * t)
            + 0.10 * math.sin(2.0 * math.pi * (base_hz * 3.0) * t)
        )
        samples.append(amplitude * val)
    return samples


def _read_pcm16_samples(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    count = len(frames) // 2
    ints = struct.unpack(f"<{count}h", frames)
    return [v / 32767.0 for v in ints]


def _pearson_correlation(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    a_s, b_s = a[:n], b[:n]
    ma = sum(a_s) / n
    mb = sum(b_s) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a_s, b_s))
    da = math.sqrt(sum((x - ma) ** 2 for x in a_s))
    db = math.sqrt(sum((y - mb) ** 2 for y in b_s))
    return num / (da * db) if (da > 0 and db > 0) else 0.0


class TestAudioPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = AudioPipeline(mp3_bitrate="192k")

    def test_linear_normalization_adjusts_level_and_preserves_waveform_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            quiet_wav = root / "quiet.wav"
            norm_wav = root / "norm.wav"
            samples = _make_harmonic_signal(duration_s=1.2, sample_rate=24000, amplitude=0.04)
            write_pcm16_wav(quiet_wav, samples, 24000)

            cfg = NormalizationConfig(
                enabled=True,
                target_lufs=-16.0,
                true_peak_db=-1.5,
                max_gain_db=12.0,
                edge_fade_ms=5.0,
            )
            measurement = self.pipeline.normalize_wav_linear(quiet_wav, norm_wav, cfg)
            self.assertGreater(measurement.applied_gain_db, 4.0)
            self.assertLessEqual(measurement.applied_gain_db, 12.0)

            raw_in = _read_pcm16_samples(quiet_wav)
            raw_out = _read_pcm16_samples(norm_wav)

            # Verificar linealidad en la región central (sin los 5 ms de micro-fade de borde):
            # una ganancia puramente lineal conserva correlación > 0.9999 (sin alterar timbre).
            margin = 500
            corr = _pearson_correlation(raw_in[margin:-margin], raw_out[margin:-margin])
            self.assertGreater(corr, 0.9995)

            # Sin clipping (respeto de techo de pico).
            peak_out = max(abs(x) for x in raw_out)
            self.assertLessEqual(peak_out, 0.90)

    def test_stitch_segments_and_export_wav_mp3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg0 = root / "seg0.wav"
            seg1 = root / "seg1.wav"
            seg2 = root / "seg2.wav"

            write_pcm16_wav(seg0, _make_harmonic_signal(0.6, amplitude=0.08, base_hz=180.0), 24000)
            write_pcm16_wav(seg1, _make_harmonic_signal(0.7, amplitude=0.35, base_hz=210.0), 24000)
            write_pcm16_wav(seg2, _make_harmonic_signal(0.5, amplitude=0.15, base_hz=240.0), 24000)

            out_wav = root / "master.wav"
            out_mp3 = root / "master.mp3"

            result = self.pipeline.assemble_and_export(
                raw_segment_wavs=[seg0, seg1, seg2],
                pauses_after_ms=[300, 800, 0],
                output_wav=out_wav,
                output_mp3=out_mp3,
                normalized_dir=root / "norm",
                normalization=NormalizationConfig(enabled=True, target_lufs=-16.0),
                sample_rate=24000,
            )

            self.assertTrue(result.wav_path.is_file())
            self.assertTrue(result.mp3_path.is_file())
            self.assertGreater(result.mp3_path.stat().st_size, 1000)
            self.assertEqual(result.total_pause_ms, 1100)
            self.assertEqual(result.segment_count, 3)

            # Duración esperada: 0.6 + 0.3 + 0.7 + 0.8 + 0.5 = 2.9 s
            sr, dur_s, channels = get_wav_info(result.wav_path)
            self.assertEqual(sr, 24000)
            self.assertEqual(channels, 1)
            self.assertAlmostEqual(dur_s, 2.9, delta=0.05)

    def test_generate_silence_wav_exact_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sil = Path(tmp) / "sil.wav"
            generate_silence_wav(sil, duration_ms=450, sample_rate=24000)
            sr, dur_s, ch = get_wav_info(sil)
            self.assertEqual(sr, 24000)
            self.assertEqual(ch, 1)
            self.assertAlmostEqual(dur_s, 0.45, delta=0.002)


if __name__ == "__main__":
    unittest.main()
