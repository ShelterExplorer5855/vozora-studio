"""Registro estructurado de benchmarks, RTF y consumo de VRAM."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


BENCHMARK_COLUMNS = (
    "timestamp_utc",
    "version",
    "job_id",
    "mode",
    "profile",
    "voice_key",
    "num_steps",
    "guidance_scale",
    "speed",
    "seed",
    "device",
    "cuda_used",
    "total_chars",
    "segment_count",
    "resumed_segments",
    "audio_duration_s",
    "synthesis_time_s",
    "postprocess_time_s",
    "total_wall_time_s",
    "rtf",
    "realtime_factor_x",
    "vram_peak_gb",
    "vram_mean_segment_gb",
    "normalized",
    "target_lufs",
    "sentence_pause_ms",
    "paragraph_pause_ms",
)


@dataclass(frozen=True)
class BenchmarkRecord:
    """Métrica estructurada de una generación (corta o larga)."""

    timestamp_utc: str
    version: str
    job_id: str
    mode: str  # single | long_form
    profile: str
    voice_key: str
    num_steps: int
    guidance_scale: float
    speed: float
    seed: int
    device: str
    cuda_used: bool
    total_chars: int
    segment_count: int
    resumed_segments: int
    audio_duration_s: float
    synthesis_time_s: float
    postprocess_time_s: float
    total_wall_time_s: float
    rtf: float
    realtime_factor_x: float
    vram_peak_gb: float
    vram_mean_segment_gb: float
    normalized: bool
    target_lufs: float
    sentence_pause_ms: int
    paragraph_pause_ms: int

    @classmethod
    def build(
        cls,
        *,
        job_id: str,
        profile: str,
        voice_key: str,
        num_steps: int,
        guidance_scale: float,
        speed: float,
        seed: int,
        device: str,
        cuda_used: bool,
        total_chars: int,
        segment_count: int,
        resumed_segments: int,
        audio_duration_s: float,
        synthesis_time_s: float,
        postprocess_time_s: float,
        total_wall_time_s: float,
        vram_peak_gb: float,
        vram_mean_segment_gb: float,
        normalized: bool,
        target_lufs: float,
        sentence_pause_ms: int,
        paragraph_pause_ms: int,
        version: str = "1.1.0",
    ) -> "BenchmarkRecord":
        safe_dur = max(float(audio_duration_s), 1e-9)
        safe_synth = max(float(synthesis_time_s), 0.0)
        rtf = safe_synth / safe_dur if safe_synth > 0 else 0.0
        rt_factor = (1.0 / rtf) if rtf > 0 else 0.0
        return cls(
            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            version=version,
            job_id=job_id,
            mode="long_form" if segment_count > 1 else "single",
            profile=profile,
            voice_key=voice_key,
            num_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            speed=float(speed),
            seed=int(seed),
            device=device,
            cuda_used=bool(cuda_used),
            total_chars=int(total_chars),
            segment_count=int(segment_count),
            resumed_segments=int(resumed_segments),
            audio_duration_s=round(float(audio_duration_s), 3),
            synthesis_time_s=round(safe_synth, 3),
            postprocess_time_s=round(float(postprocess_time_s), 3),
            total_wall_time_s=round(float(total_wall_time_s), 3),
            rtf=round(rtf, 4),
            realtime_factor_x=round(rt_factor, 2),
            vram_peak_gb=round(float(vram_peak_gb), 3),
            vram_mean_segment_gb=round(float(vram_mean_segment_gb), 3),
            normalized=bool(normalized),
            target_lufs=float(target_lufs),
            sentence_pause_ms=int(sentence_pause_ms),
            paragraph_pause_ms=int(paragraph_pause_ms),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkRecord":
        return cls(**data)


class BenchmarkStore:
    """Almacena historial de benchmarks en JSONL y CSV (local y Google Drive)."""

    def __init__(
        self,
        local_dir: Path | str,
        drive_dir: Optional[Path | str] = None,
    ) -> None:
        self.local_dir = Path(local_dir) / "benchmarks"
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.drive_dir: Optional[Path] = (
            Path(drive_dir) / "benchmarks" if drive_dir is not None else None
        )
        if self.drive_dir is not None:
            self.drive_dir.mkdir(parents=True, exist_ok=True)

    @property
    def local_jsonl_path(self) -> Path:
        return self.local_dir / "benchmarks.jsonl"

    @property
    def local_csv_path(self) -> Path:
        return self.local_dir / "benchmarks.csv"

    @property
    def drive_jsonl_path(self) -> Optional[Path]:
        return (self.drive_dir / "benchmarks.jsonl") if self.drive_dir is not None else None

    @property
    def drive_csv_path(self) -> Optional[Path]:
        return (self.drive_dir / "benchmarks.csv") if self.drive_dir is not None else None

    def _append_to_root(self, root: Path, record: BenchmarkRecord) -> None:
        root.mkdir(parents=True, exist_ok=True)
        data = record.to_dict()

        jsonl_path = root / "benchmarks.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(data, ensure_ascii=False) + "\n")

        csv_path = root / "benchmarks.csv"
        write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=BENCHMARK_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow({col: data[col] for col in BENCHMARK_COLUMNS})

    def record(self, benchmark: BenchmarkRecord) -> BenchmarkRecord:
        """Persiste el registro en local y, si está configurado, también en Drive."""
        self._append_to_root(self.local_dir, benchmark)
        if self.drive_dir is not None:
            self._append_to_root(self.drive_dir, benchmark)
        return benchmark

    def load_recent(self, limit: int = 15) -> List[BenchmarkRecord]:
        """Carga los últimos registros priorizando Drive si existe y tiene historial."""
        source = self.drive_jsonl_path if (self.drive_jsonl_path and self.drive_jsonl_path.is_file()) else self.local_jsonl_path
        if not source.is_file():
            return []

        records: List[BenchmarkRecord] = []
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(BenchmarkRecord.from_dict(json.loads(line)))
            except (ValueError, TypeError, KeyError):
                continue
        return list(reversed(records[-limit:]))

    def format_markdown_table(self, limit: int = 10) -> str:
        """Genera una tabla Markdown legible con los benchmarks recientes."""
        rows = self.load_recent(limit=limit)
        if not rows:
            return "_Todavía no hay registros de benchmark en este entorno._"

        lines = [
            "| Fecha (UTC) | Perfil | Segs | Audio (s) | Síntesis (s) | RTF | VRAM pico (GB) | Dispositivo |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in rows:
            vram_label = f"{r.vram_peak_gb:.2f}" if r.cuda_used else "N/A (CPU)"
            lines.append(
                f"| {r.timestamp_utc} | {r.profile} | {r.segment_count} | "
                f"{r.audio_duration_s:.2f} | {r.synthesis_time_s:.2f} | "
                f"{r.rtf:.3f} | {vram_label} | {r.device} |"
            )
        return "\n".join(lines)
