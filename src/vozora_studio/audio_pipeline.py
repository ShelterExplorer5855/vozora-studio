"""Procesamiento de audio: normalización lineal, pausas, unión FFmpeg y exportación WAV/MP3."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - entorno sin numpy
    np = None  # type: ignore

try:
    import soundfile as sf  # type: ignore
except ImportError:  # pragma: no cover - entorno sin soundfile
    sf = None  # type: ignore


_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)
_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


@dataclass(frozen=True)
class PauseConfig:
    """Control configurable de pausas entre frases y párrafos."""

    sentence_pause_ms: int = 350
    paragraph_pause_ms: int = 850

    def __post_init__(self) -> None:
        if self.sentence_pause_ms < 0 or self.paragraph_pause_ms < 0:
            raise ValueError("Las pausas deben ser >= 0 ms.")


@dataclass(frozen=True)
class NormalizationConfig:
    """Normalización de volumen estrictamente lineal para no alterar el timbre vocal.

    Mide sonoridad integrada (EBU R128 mediante FFmpeg ``loudnorm``) y pico verdadero,
    calcula una ganancia escalar única limitada por techo de pico (``true_peak_db``)
    y aplica solo escalado lineal (``volume=...dB``), evitando compresión dinámica
    o ecualización que deformen el timbre.
    """

    enabled: bool = True
    target_lufs: float = -16.0
    true_peak_db: float = -1.5
    max_gain_db: float = 12.0
    min_gain_db: float = -18.0
    edge_fade_ms: float = 5.0

    def __post_init__(self) -> None:
        if self.true_peak_db > 0.0:
            raise ValueError("true_peak_db debe ser <= 0.0 dBTP para evitar clipping.")
        if self.edge_fade_ms < 0.0:
            raise ValueError("edge_fade_ms debe ser >= 0.")


@dataclass(frozen=True)
class LoudnessMeasurement:
    """Medición acústica previa a la normalización lineal."""

    integrated_lufs: Optional[float]
    true_peak_db: Optional[float]
    applied_gain_db: float
    method: str


@dataclass(frozen=True)
class AudioAssemblyResult:
    """Resultado final de ensamblaje y exportación."""

    wav_path: Path
    mp3_path: Path
    duration_s: float
    sample_rate: int
    segment_count: int
    total_pause_ms: int
    normalized: bool
    segment_gains_db: Tuple[float, ...]


def ensure_ffmpeg(ffmpeg_bin: str = "ffmpeg") -> str:
    """Comprueba que FFmpeg esté accesible y devuelve su ruta resuelta."""
    resolved = shutil.which(ffmpeg_bin)
    if not resolved:
        raise RuntimeError(
            f"No se encontró '{ffmpeg_bin}' en el PATH. FFmpeg es requerido para "
            "normalización, unión de segmentos y exportación MP3."
        )
    return resolved


def write_pcm16_wav(path: Path | str, samples: Any, sample_rate: int) -> Path:
    """Escribe un archivo WAV mono PCM-16 sin pérdida (usa soundfile o stdlib wave)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if sf is not None and np is not None:
        arr = np.asarray(samples, dtype=np.float32).squeeze()
        arr = np.clip(arr, -1.0, 1.0)
        sf.write(str(out_path), arr, int(sample_rate), subtype="PCM_16")
        return out_path

    # Fallback puro con biblioteca estándar wave + struct.
    pcm_values: List[int] = []
    for sample in samples:
        clipped = max(-1.0, min(1.0, float(sample)))
        pcm_values.append(int(round(clipped * 32767.0)))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(struct.pack(f"<{len(pcm_values)}h", *pcm_values))
    return out_path


def get_wav_info(path: Path | str) -> Tuple[int, float, int]:
    """Retorna (sample_rate, duration_s, n_channels) de un archivo WAV."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        n_channels = wf.getnchannels()
    duration_s = n_frames / float(sr) if sr > 0 else 0.0
    return sr, duration_s, n_channels


def generate_silence_wav(
    path: Path | str,
    duration_ms: int,
    sample_rate: int = 24000,
    channels: int = 1,
) -> Path:
    """Genera un archivo WAV PCM-16 de silencio exacto para pausas configurables."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(0, int(round(sample_rate * (duration_ms / 1000.0))))
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if n_frames > 0:
            wf.writeframes(b"\x00\x00" * (n_frames * channels))
    return out_path


def _run_ffmpeg(args: Sequence[str], ffmpeg_bin: str = "ffmpeg") -> subprocess.CompletedProcess[str]:
    cmd = [ffmpeg_bin, "-hide_banner", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-800:]
        raise RuntimeError(
            f"FFmpeg falló (código {proc.returncode}) ejecutando {' '.join(cmd[:6])}: {stderr_tail}"
        )
    return proc


def _parse_float_safe(raw: Any) -> Optional[float]:
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _escape_concat_path(path: Path) -> str:
    """Escapa rutas para la directiva `file '...'` del demuxer concat de FFmpeg."""
    resolved = str(path.resolve())
    return resolved.replace("'", "'\\''")


class AudioPipeline:
    """Pipeline FFmpeg para normalización lineal, pausas, unión y exportación WAV/MP3."""

    def __init__(self, ffmpeg_bin: str = "ffmpeg", mp3_bitrate: str = "192k") -> None:
        self.ffmpeg_bin = ensure_ffmpeg(ffmpeg_bin)
        self.mp3_bitrate = mp3_bitrate

    def measure_loudness(
        self,
        wav_path: Path | str,
        config: NormalizationConfig,
    ) -> LoudnessMeasurement:
        """Mide sonoridad EBU R128 (loudnorm) con respaldo volumedetect para clips muy cortos."""
        src = Path(wav_path)
        proc = _run_ffmpeg(
            [
                "-i",
                str(src),
                "-af",
                f"loudnorm=I={config.target_lufs}:TP={config.true_peak_db}:LRA=11:print_format=json",
                "-f",
                "null",
                "-",
            ],
            ffmpeg_bin=self.ffmpeg_bin,
        )

        integrated: Optional[float] = None
        true_peak: Optional[float] = None
        method = "ebu_r128_linear"

        match = _LOUDNORM_JSON_RE.search(proc.stderr or "")
        if match:
            try:
                data = json.loads(match.group(0))
                integrated = _parse_float_safe(data.get("input_i"))
                true_peak = _parse_float_safe(data.get("input_tp"))
            except json.JSONDecodeError:
                integrated = None
                true_peak = None

        # En segmentos extremadamente cortos (<0.4 s) EBU R128 puede devolver -inf.
        if integrated is None or integrated <= -70.0:
            vd_proc = _run_ffmpeg(
                ["-i", str(src), "-af", "volumedetect", "-f", "null", "-"],
                ffmpeg_bin=self.ffmpeg_bin,
            )
            mean_match = _MEAN_VOL_RE.search(vd_proc.stderr or "")
            max_match = _MAX_VOL_RE.search(vd_proc.stderr or "")
            mean_db = _parse_float_safe(mean_match.group(1)) if mean_match else None
            max_db = _parse_float_safe(max_match.group(1)) if max_match else None
            if mean_db is None or mean_db <= -80.0:
                return LoudnessMeasurement(
                    integrated_lufs=None,
                    true_peak_db=max_db,
                    applied_gain_db=0.0,
                    method="silence_skip",
                )
            integrated = mean_db
            true_peak = max_db
            method = "volumedetect_linear"

        desired_gain = config.target_lufs - integrated
        # Limitar ganancia por techo de pico para evitar distorsión/clipping sin compresor.
        if true_peak is not None:
            headroom_gain = config.true_peak_db - true_peak
            desired_gain = min(desired_gain, headroom_gain)

        clamped_gain = max(config.min_gain_db, min(config.max_gain_db, desired_gain))
        return LoudnessMeasurement(
            integrated_lufs=integrated,
            true_peak_db=true_peak,
            applied_gain_db=round(clamped_gain, 3),
            method=method,
        )

    def normalize_wav_linear(
        self,
        input_wav: Path | str,
        output_wav: Path | str,
        config: NormalizationConfig,
        *,
        sample_rate: Optional[int] = None,
    ) -> LoudnessMeasurement:
        """Aplica normalización de volumen estrictamente lineal sin alterar el timbre."""
        src = Path(input_wav)
        dst = Path(output_wav)
        dst.parent.mkdir(parents=True, exist_ok=True)

        sr, duration_s, _ = get_wav_info(src)
        target_sr = sample_rate or sr

        if not config.enabled:
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            return LoudnessMeasurement(
                integrated_lufs=None,
                true_peak_db=None,
                applied_gain_db=0.0,
                method="disabled",
            )

        measurement = self.measure_loudness(src, config)
        filters: List[str] = []
        if abs(measurement.applied_gain_db) >= 0.05:
            filters.append(f"volume={measurement.applied_gain_db:.3f}dB")

        # Micro-fade en bordes para prevenir clics DC al unir segmentos consecutivos.
        fade_s = config.edge_fade_ms / 1000.0
        if fade_s > 0.0 and duration_s > (fade_s * 2.5):
            fade_out_start = max(0.0, duration_s - fade_s)
            filters.append(f"afade=t=in:st=0:d={fade_s:.4f}")
            filters.append(f"afade=t=out:st={fade_out_start:.4f}:d={fade_s:.4f}")

        if not filters and sr == target_sr:
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            return measurement

        args = ["-y", "-i", str(src)]
        if filters:
            args.extend(["-af", ",".join(filters)])
        args.extend(["-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
        _run_ffmpeg(args, ffmpeg_bin=self.ffmpeg_bin)
        return measurement

    def stitch_segments(
        self,
        segment_wavs: Sequence[Path | str],
        pauses_after_ms: Sequence[int],
        output_wav: Path | str,
        *,
        sample_rate: int = 24000,
    ) -> Tuple[Path, float, int]:
        """Une segmentos WAV intercalando pausas exactas mediante el demuxer concat de FFmpeg."""
        if not segment_wavs:
            raise ValueError("Se requiere al menos un segmento WAV para concatenar.")
        if len(segment_wavs) != len(pauses_after_ms):
            raise ValueError(
                "segment_wavs y pauses_after_ms deben tener exactamente la misma longitud."
            )

        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        total_pause_ms = 0

        if len(segment_wavs) == 1 and pauses_after_ms[0] == 0:
            single_src = Path(segment_wavs[0])
            _run_ffmpeg(
                [
                    "-y",
                    "-i",
                    str(single_src),
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(out_path),
                ],
                ffmpeg_bin=self.ffmpeg_bin,
            )
            _, dur_s, _ = get_wav_info(out_path)
            return out_path, dur_s, 0

        with tempfile.TemporaryDirectory(prefix="vozora_concat_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            silence_cache: Dict[int, Path] = {}
            concat_entries: List[str] = []

            for idx, (seg_wav, pause_ms) in enumerate(zip(segment_wavs, pauses_after_ms)):
                seg_path = Path(seg_wav)
                if not seg_path.is_file():
                    raise FileNotFoundError(f"Segmento WAV inexistente: {seg_path}")
                concat_entries.append(f"file '{_escape_concat_path(seg_path)}'")

                is_last = idx == len(segment_wavs) - 1
                if not is_last and pause_ms > 0:
                    if pause_ms not in silence_cache:
                        sil_path = tmp_path / f"silence_{pause_ms}ms.wav"
                        generate_silence_wav(sil_path, pause_ms, sample_rate=sample_rate)
                        silence_cache[pause_ms] = sil_path
                    concat_entries.append(
                        f"file '{_escape_concat_path(silence_cache[pause_ms])}'"
                    )
                    total_pause_ms += pause_ms

            playlist_path = tmp_path / "concat_list.txt"
            playlist_path.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")

            _run_ffmpeg(
                [
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(playlist_path),
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(out_path),
                ],
                ffmpeg_bin=self.ffmpeg_bin,
            )

        _, duration_s, _ = get_wav_info(out_path)
        return out_path, duration_s, total_pause_ms

    def export_mp3(
        self,
        input_wav: Path | str,
        output_mp3: Path | str,
        *,
        bitrate: Optional[str] = None,
    ) -> Path:
        """Exporta el WAV maestro a MP3 mediante FFmpeg + libmp3lame."""
        src = Path(input_wav)
        dst = Path(output_mp3)
        dst.parent.mkdir(parents=True, exist_ok=True)
        _run_ffmpeg(
            [
                "-y",
                "-i",
                str(src),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                bitrate or self.mp3_bitrate,
                str(dst),
            ],
            ffmpeg_bin=self.ffmpeg_bin,
        )
        return dst

    def assemble_and_export(
        self,
        raw_segment_wavs: Sequence[Path | str],
        pauses_after_ms: Sequence[int],
        output_wav: Path | str,
        output_mp3: Path | str,
        *,
        normalized_dir: Path | str,
        normalization: NormalizationConfig | None = None,
        sample_rate: int = 24000,
    ) -> AudioAssemblyResult:
        """Normaliza cada segmento linealmente, los une con pausas vía FFmpeg y exporta WAV+MP3."""
        norm_cfg = normalization or NormalizationConfig()
        norm_root = Path(normalized_dir)
        norm_root.mkdir(parents=True, exist_ok=True)

        prepared_wavs: List[Path] = []
        gains: List[float] = []

        for idx, raw_wav in enumerate(raw_segment_wavs):
            norm_wav = norm_root / f"seg_{idx:04d}_norm.wav"
            measurement = self.normalize_wav_linear(
                raw_wav,
                norm_wav,
                norm_cfg,
                sample_rate=sample_rate,
            )
            prepared_wavs.append(norm_wav)
            gains.append(measurement.applied_gain_db)

        master_wav, duration_s, total_pause_ms = self.stitch_segments(
            prepared_wavs,
            pauses_after_ms,
            output_wav,
            sample_rate=sample_rate,
        )
        master_mp3 = self.export_mp3(master_wav, output_mp3)

        return AudioAssemblyResult(
            wav_path=master_wav,
            mp3_path=master_mp3,
            duration_s=duration_s,
            sample_rate=sample_rate,
            segment_count=len(prepared_wavs),
            total_pause_ms=total_pause_ms,
            normalized=norm_cfg.enabled,
            segment_gains_db=tuple(gains),
        )
