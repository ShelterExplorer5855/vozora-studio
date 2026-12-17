"""Persistencia atómica, guardado automático en Google Drive y recuperación de trabajos."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .audio_pipeline import NormalizationConfig
from .segmentation import SegmentationConfig, TextSegment, compute_text_hash


MANIFEST_FILENAME = "manifest.json"
RECOVERABLE_STATUSES = {"pending", "in_progress", "failed"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def generate_job_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    """Escribe JSON de forma atómica para evitar manifiestos truncados ante desconexiones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def copy_file_atomic(src: Path, dst: Path) -> Path:
    """Copia un archivo mediante archivo temporal + reemplazo atómico (ideal para Drive)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return dst
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=dst.suffix, dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


@dataclass
class JobSegmentState:
    """Estado persistente de un segmento individual."""

    index: int
    text: str
    text_hash: str
    paragraph_index: int
    is_paragraph_end: bool
    pause_after_ms: int
    status: str = "pending"  # pending | completed | failed
    raw_wav_name: Optional[str] = None
    duration_s: float = 0.0
    synthesis_s: float = 0.0
    rtf: float = 0.0
    vram_peak_gb: float = 0.0
    seed_used: int = 0
    error: Optional[str] = None

    @classmethod
    def from_segment(cls, seg: TextSegment) -> "JobSegmentState":
        return cls(
            index=seg.index,
            text=seg.text,
            text_hash=seg.text_hash,
            paragraph_index=seg.paragraph_index,
            is_paragraph_end=seg.is_paragraph_end,
            pause_after_ms=seg.pause_after_ms,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobSegmentState":
        return cls(**data)


@dataclass
class JobManifest:
    """Manifiesto completo de un trabajo de síntesis recuperable."""

    job_id: str
    version: str
    status: str  # pending | in_progress | completed | failed
    created_at: str
    updated_at: str
    profile: str
    voice_key: str
    num_steps: int
    guidance_scale: float
    speed: float
    seed: int
    seed_strategy: str
    source_name: str
    source_format: str
    total_chars: int
    text_hash: str
    segmentation: Dict[str, Any]
    normalization: Dict[str, Any]
    segments: List[JobSegmentState] = field(default_factory=list)
    outputs: Dict[str, str] = field(default_factory=dict)
    last_error: Optional[str] = None

    @property
    def completed_count(self) -> int:
        return sum(1 for seg in self.segments if seg.status == "completed")

    @property
    def total_segments(self) -> int:
        return len(self.segments)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobManifest":
        segments = [JobSegmentState.from_dict(s) for s in data.get("segments", [])]
        copied = dict(data)
        copied["segments"] = segments
        return cls(**copied)

    def summary_label(self) -> str:
        return (
            f"{self.job_id} | {self.profile} | "
            f"{self.completed_count}/{self.total_segments} segs | "
            f"{self.status} ({self.total_chars} chars)"
        )


class JobStorage:
    """Gestiona directorios locales y sincronización automática con Google Drive."""

    def __init__(
        self,
        local_output_dir: Path | str,
        drive_persist_dir: Optional[Path | str] = None,
    ) -> None:
        self.local_output_dir = Path(local_output_dir)
        self.local_output_dir.mkdir(parents=True, exist_ok=True)
        self.local_jobs_dir = self.local_output_dir / "jobs"
        self.local_jobs_dir.mkdir(parents=True, exist_ok=True)

        self.drive_persist_dir: Optional[Path] = (
            Path(drive_persist_dir) if drive_persist_dir is not None else None
        )
        self.drive_jobs_dir: Optional[Path] = None
        if self.drive_persist_dir is not None:
            self.drive_persist_dir.mkdir(parents=True, exist_ok=True)
            self.drive_jobs_dir = self.drive_persist_dir / "jobs"
            self.drive_jobs_dir.mkdir(parents=True, exist_ok=True)

    def local_job_dir(self, job_id: str) -> Path:
        job_dir = self.local_jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "raw").mkdir(exist_ok=True)
        (job_dir / "normalized").mkdir(exist_ok=True)
        return job_dir

    def drive_job_dir(self, job_id: str) -> Optional[Path]:
        if self.drive_jobs_dir is None:
            return None
        job_dir = self.drive_jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "raw").mkdir(exist_ok=True)
        return job_dir

    def raw_segment_path(self, job_id: str, segment_index: int) -> Path:
        return self.local_job_dir(job_id) / "raw" / f"seg_{segment_index:04d}.wav"

    def normalized_dir(self, job_id: str) -> Path:
        return self.local_job_dir(job_id) / "normalized"

    def create_manifest(
        self,
        *,
        text: str,
        segments: List[TextSegment],
        profile: str,
        voice_key: str,
        num_steps: int,
        guidance_scale: float,
        speed: float,
        seed: int,
        seed_strategy: str,
        segmentation_config: SegmentationConfig,
        normalization_config: NormalizationConfig,
        source_name: str = "editor",
        source_format: str = "text",
        job_id: Optional[str] = None,
        version: str = "1.1.0",
    ) -> JobManifest:
        jid = job_id or generate_job_id()
        now = utc_now_iso()
        manifest = JobManifest(
            job_id=jid,
            version=version,
            status="pending",
            created_at=now,
            updated_at=now,
            profile=profile,
            voice_key=voice_key,
            num_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            speed=float(speed),
            seed=int(seed),
            seed_strategy=seed_strategy,
            source_name=source_name,
            source_format=source_format,
            total_chars=len(text),
            text_hash=compute_text_hash(text),
            segmentation=asdict(segmentation_config),
            normalization=asdict(normalization_config),
            segments=[JobSegmentState.from_segment(s) for s in segments],
        )
        self.save_manifest(manifest)
        return manifest

    def save_manifest(self, manifest: JobManifest) -> Path:
        """Persiste el manifiesto localmente y lo replica automáticamente en Google Drive."""
        manifest.updated_at = utc_now_iso()
        payload = manifest.to_dict()
        local_manifest = self.local_job_dir(manifest.job_id) / MANIFEST_FILENAME
        write_json_atomic(local_manifest, payload)

        drive_dir = self.drive_job_dir(manifest.job_id)
        if drive_dir is not None:
            write_json_atomic(drive_dir / MANIFEST_FILENAME, payload)

        return local_manifest

    def autosave_segment_to_drive(self, job_id: str, segment_wav: Path) -> Optional[Path]:
        """Respalda un segmento recién sintetizado en Google Drive de forma atómica."""
        drive_dir = self.drive_job_dir(job_id)
        if drive_dir is None:
            return None
        dst = drive_dir / "raw" / segment_wav.name
        return copy_file_atomic(segment_wav, dst)

    def persist_final_outputs(
        self,
        wav_path: Path,
        mp3_path: Path,
        metadata: Dict[str, Any],
    ) -> Dict[str, str]:
        """Guarda WAV, MP3 y JSON de metadatos en local y en Drive (layout compatible V1.0)."""
        local_meta = wav_path.with_suffix(".json")
        write_json_atomic(local_meta, metadata)

        saved: Dict[str, str] = {
            "wav": str(wav_path),
            "mp3": str(mp3_path),
            "metadata_json": str(local_meta),
        }

        if self.drive_persist_dir is not None:
            drive_wav = copy_file_atomic(wav_path, self.drive_persist_dir / wav_path.name)
            drive_mp3 = copy_file_atomic(mp3_path, self.drive_persist_dir / mp3_path.name)
            drive_meta = write_json_atomic(
                self.drive_persist_dir / f"{wav_path.stem}.json", metadata
            )
            saved["drive_wav"] = str(drive_wav)
            saved["drive_mp3"] = str(drive_mp3)
            saved["drive_metadata_json"] = str(drive_meta)

        return saved

    def _read_manifest_file(self, path: Path) -> Optional[JobManifest]:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return JobManifest.from_dict(data)
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def load_manifest(self, job_id: str) -> JobManifest:
        """Carga el manifiesto más reciente (local o Drive) y restaura segmentos faltantes."""
        local_path = self.local_jobs_dir / job_id / MANIFEST_FILENAME
        drive_path = (
            self.drive_jobs_dir / job_id / MANIFEST_FILENAME
            if self.drive_jobs_dir is not None
            else None
        )

        local_m = self._read_manifest_file(local_path)
        drive_m = self._read_manifest_file(drive_path) if drive_path else None

        if local_m is None and drive_m is None:
            raise FileNotFoundError(f"No se encontró el trabajo '{job_id}' en local ni en Drive.")

        chosen: JobManifest
        if local_m is not None and drive_m is not None:
            # Elegir el que tenga más segmentos completados o timestamp más reciente.
            if (drive_m.completed_count, drive_m.updated_at) > (
                local_m.completed_count,
                local_m.updated_at,
            ):
                chosen = drive_m
            else:
                chosen = local_m
        else:
            chosen = local_m or drive_m  # type: ignore[assignment]

        # Si el entorno efímero de Colab se reinició, restaurar WAVs desde Drive.
        self._restore_segments_from_drive(chosen)
        return chosen

    def _restore_segments_from_drive(self, manifest: JobManifest) -> int:
        """Restaura segmentos WAV ya completados desde Drive hacia el directorio local."""
        if self.drive_jobs_dir is None:
            return 0
        drive_raw_dir = self.drive_jobs_dir / manifest.job_id / "raw"
        if not drive_raw_dir.is_dir():
            return 0

        restored = 0
        for seg in manifest.segments:
            if not seg.raw_wav_name:
                continue
            local_wav = self.local_job_dir(manifest.job_id) / "raw" / seg.raw_wav_name
            drive_wav = drive_raw_dir / seg.raw_wav_name
            if (not local_wav.is_file() or local_wav.stat().st_size == 0) and (
                drive_wav.is_file() and drive_wav.stat().st_size > 0
            ):
                copy_file_atomic(drive_wav, local_wav)
                restored += 1
        return restored

    def list_jobs(self, include_completed: bool = False) -> List[JobManifest]:
        """Lista trabajos conocidos combinando local y Drive, ordenados del más reciente al más antiguo."""
        candidates: Dict[str, JobManifest] = {}

        roots = [self.local_jobs_dir]
        if self.drive_jobs_dir is not None and self.drive_jobs_dir.is_dir():
            roots.append(self.drive_jobs_dir)

        for root in roots:
            if not root.is_dir():
                continue
            for entry in root.iterdir():
                if not entry.is_dir():
                    continue
                manifest = self._read_manifest_file(entry / MANIFEST_FILENAME)
                if manifest is None:
                    continue
                existing = candidates.get(manifest.job_id)
                if existing is None or (manifest.completed_count, manifest.updated_at) > (
                    existing.completed_count,
                    existing.updated_at,
                ):
                    candidates[manifest.job_id] = manifest

        results = list(candidates.values())
        if not include_completed:
            results = [m for m in results if m.status in RECOVERABLE_STATUSES]

        results.sort(key=lambda m: m.updated_at, reverse=True)
        return results

    def list_recoverable_jobs(self) -> List[JobManifest]:
        """Lista trabajos interrumpidos o pendientes listos para reanudar."""
        return self.list_jobs(include_completed=False)
