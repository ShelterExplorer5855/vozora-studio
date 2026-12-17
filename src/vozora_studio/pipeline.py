"""Orquestador principal de síntesis corta y larga con checkpoints, progreso y Drive."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .audio_pipeline import (
    AudioAssemblyResult,
    AudioPipeline,
    NormalizationConfig,
    write_pcm16_wav,
)
from .benchmarks import BenchmarkRecord, BenchmarkStore
from .engine import OmniVoiceEngine, validate_seed
from .presets import DEFAULT_PRESET_NAME, get_preset
from .segmentation import SegmentationConfig, segment_text
from .storage import JobManifest, JobStorage


@dataclass(frozen=True)
class ProgressEvent:
    """Evento emitido para barras de progreso (Gradio, CLI o notebook)."""

    stage: str  # segmenting | synthesizing | normalizing | stitching | exporting | saving_drive | completed
    fraction: float  # 0.0 .. 1.0
    completed_segments: int
    total_segments: int
    message: str
    eta_s: Optional[float] = None


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass
class SynthesisRequest:
    """Parámetros de una solicitud de síntesis (compatible con V1.0 + extensiones V1.1)."""

    text: str
    profile: str = DEFAULT_PRESET_NAME
    num_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    speed: Optional[float] = None
    seed: int = 42
    seed_strategy: str = "constant"
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    source_name: str = "editor"
    source_format: str = "text"
    job_id: Optional[str] = None


@dataclass
class SynthesisResult:
    """Resultado integral devuelto tras completar (o reanudar) un trabajo."""

    job_id: str
    manifest: JobManifest
    assembly: AudioAssemblyResult
    benchmark: BenchmarkRecord
    saved_paths: Dict[str, str]
    resumed_segments: int

    def format_stats_markdown(self) -> str:
        b = self.benchmark
        drive_note = (
            "Guardada en Drive"
            if "drive_wav" in self.saved_paths
            else "Guardada localmente"
        )
        vram_line = (
            f"- VRAM máxima PyTorch: {b.vram_peak_gb:.2f} GB "
            f"(media por segmento: {b.vram_mean_segment_gb:.2f} GB)"
            if b.cuda_used
            else "- VRAM máxima PyTorch: N/A (ejecución sin GPU CUDA)"
        )
        resumed_line = (
            f"\n- Segmentos recuperados de checkpoint: {self.resumed_segments}/{b.segment_count}"
            if self.resumed_segments > 0
            else ""
        )
        norm_line = (
            f"Activada (objetivo {b.target_lufs:.1f} LUFS, lineal)"
            if b.normalized
            else "Desactivada"
        )
        return (
            f"### Generación completada · {drive_note}\n"
            f"- Trabajo: `{self.job_id}`\n"
            f"- Perfil: {b.profile}\n"
            f"- Segmentos: {b.segment_count} ({b.total_chars} caracteres){resumed_line}\n"
            f"- Duración total: {b.audio_duration_s:.2f} s "
            f"(pausas: {self.assembly.total_pause_ms / 1000.0:.2f} s)\n"
            f"- Síntesis: {b.synthesis_time_s:.2f} s | Postproceso FFmpeg: {b.postprocess_time_s:.2f} s\n"
            f"- RTF: {b.rtf:.3f} ({b.realtime_factor_x:.2f}x tiempo real)\n"
            f"{vram_line}\n"
            f"- Normalización: {norm_line}\n"
            f"- Semilla: {b.seed}"
        )


def _emit(cb: Optional[ProgressCallback], event: ProgressEvent) -> None:
    if cb is not None:
        cb(event)


class LongFormSynthesisPipeline:
    """Coordina segmentación, síntesis secuencial, FFmpeg, recuperación, Drive y benchmarks."""

    def __init__(
        self,
        engine: OmniVoiceEngine,
        storage: JobStorage,
        *,
        audio_pipeline: Optional[AudioPipeline] = None,
        benchmark_store: Optional[BenchmarkStore] = None,
        version: str = "1.1.0",
    ) -> None:
        self.engine = engine
        self.storage = storage
        self.audio_pipeline = audio_pipeline or AudioPipeline()
        self.benchmark_store = benchmark_store or BenchmarkStore(
            local_dir=storage.local_output_dir,
            drive_dir=storage.drive_persist_dir,
        )
        self.version = version

    def run(
        self,
        request: SynthesisRequest,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> SynthesisResult:
        """Ejecuta una nueva generación (corta o larga) desde texto."""
        clean_text = request.text.strip()
        if not clean_text:
            raise ValueError("Introduce un texto para narrar.")

        preset = get_preset(request.profile)
        num_steps = int(request.num_steps if request.num_steps is not None else preset.num_steps)
        guidance = float(
            request.guidance_scale if request.guidance_scale is not None else preset.guidance_scale
        )
        speed = float(request.speed if request.speed is not None else preset.speed)
        seed = validate_seed(request.seed)

        _emit(
            progress_callback,
            ProgressEvent(
                stage="segmenting",
                fraction=0.02,
                completed_segments=0,
                total_segments=0,
                message="Segmentando texto respetando frases y párrafos…",
            ),
        )
        segments = segment_text(clean_text, request.segmentation)
        if not segments:
            raise ValueError("No se encontraron segmentos narrables en el texto proporcionado.")

        manifest = self.storage.create_manifest(
            text=clean_text,
            segments=segments,
            profile=preset.name,
            voice_key=preset.voice_key,
            num_steps=num_steps,
            guidance_scale=guidance,
            speed=speed,
            seed=seed,
            seed_strategy=request.seed_strategy,
            segmentation_config=request.segmentation,
            normalization_config=request.normalization,
            source_name=request.source_name,
            source_format=request.source_format,
            job_id=request.job_id,
            version=self.version,
        )
        return self._execute_manifest(manifest, progress_callback=progress_callback)

    def resume(
        self,
        job_id: str,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> SynthesisResult:
        """Recupera un trabajo interrumpido y sintetiza solo los segmentos pendientes."""
        manifest = self.storage.load_manifest(job_id)
        if not manifest.segments:
            raise ValueError(f"El trabajo '{job_id}' no contiene segmentos válidos.")
        return self._execute_manifest(manifest, progress_callback=progress_callback)

    def _execute_manifest(
        self,
        manifest: JobManifest,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> SynthesisResult:
        wall_start = time.perf_counter()
        total_segments = manifest.total_segments
        manifest.status = "in_progress"
        manifest.last_error = None
        self.storage.save_manifest(manifest)

        # Validar cuáles segmentos completados realmente conservan un WAV íntegro.
        resumed_segments = 0
        for seg in manifest.segments:
            wav_path = self.storage.raw_segment_path(manifest.job_id, seg.index)
            if (
                seg.status == "completed"
                and seg.raw_wav_name
                and wav_path.is_file()
                and wav_path.stat().st_size > 44
            ):
                resumed_segments += 1
            elif seg.status == "completed":
                # El archivo WAV se perdió: marcar para resintetizar limpiamente.
                seg.status = "pending"
                seg.raw_wav_name = None

        done_count = resumed_segments
        session_synth_times: List[float] = []
        cuda_used_any = False

        _emit(
            progress_callback,
            ProgressEvent(
                stage="synthesizing",
                fraction=0.05 + 0.75 * (done_count / max(total_segments, 1)),
                completed_segments=done_count,
                total_segments=total_segments,
                message=(
                    f"Reanudando trabajo {manifest.job_id}: "
                    f"{done_count}/{total_segments} segmentos recuperados…"
                    if resumed_segments > 0
                    else f"Iniciando síntesis secuencial de {total_segments} segmento(s)…"
                ),
            ),
        )

        # Síntesis secuencial conservando exactamente el mismo prompt vocal cacheado.
        for seg in manifest.segments:
            if seg.status == "completed":
                continue

            try:
                seg_result = self.engine.synthesize_segment(
                    text=seg.text,
                    voice_key=manifest.voice_key,
                    num_steps=manifest.num_steps,
                    guidance_scale=manifest.guidance_scale,
                    speed=manifest.speed,
                    seed=manifest.seed,
                    segment_index=seg.index,
                    seed_strategy=manifest.seed_strategy,
                )
                wav_path = self.storage.raw_segment_path(manifest.job_id, seg.index)
                write_pcm16_wav(wav_path, seg_result.audio, seg_result.sample_rate)
                self.storage.autosave_segment_to_drive(manifest.job_id, wav_path)

                seg.status = "completed"
                seg.raw_wav_name = wav_path.name
                seg.duration_s = round(seg_result.duration_s, 4)
                seg.synthesis_s = round(seg_result.synthesis_s, 4)
                seg.rtf = round(seg_result.rtf, 4)
                seg.vram_peak_gb = round(seg_result.vram_peak_gb, 4)
                seg.seed_used = seg_result.seed_used
                seg.error = None
                cuda_used_any = cuda_used_any or seg_result.cuda_used

                self.storage.save_manifest(manifest)

                done_count += 1
                session_synth_times.append(seg_result.synthesis_s)
                remaining = total_segments - done_count
                avg_seg_s = sum(session_synth_times) / len(session_synth_times)
                eta_s = avg_seg_s * remaining if remaining > 0 else 0.0

                _emit(
                    progress_callback,
                    ProgressEvent(
                        stage="synthesizing",
                        fraction=0.05 + 0.75 * (done_count / max(total_segments, 1)),
                        completed_segments=done_count,
                        total_segments=total_segments,
                        message=(
                            f"Segmento {done_count}/{total_segments} sintetizado "
                            f"(RTF {seg_result.rtf:.3f})"
                        ),
                        eta_s=eta_s,
                    ),
                )
            except Exception as exc:
                seg.status = "failed"
                seg.error = str(exc)
                manifest.status = "failed"
                manifest.last_error = f"Segmento {seg.index}: {exc}"
                self.storage.save_manifest(manifest)
                raise

        # Fase de normalización lineal, pausas, unión FFmpeg y exportación WAV + MP3.
        post_start = time.perf_counter()
        norm_cfg = NormalizationConfig(**manifest.normalization)
        raw_wavs = [
            self.storage.raw_segment_path(manifest.job_id, seg.index)
            for seg in manifest.segments
        ]
        pauses_ms = [seg.pause_after_ms for seg in manifest.segments]

        _emit(
            progress_callback,
            ProgressEvent(
                stage="stitching",
                fraction=0.84,
                completed_segments=total_segments,
                total_segments=total_segments,
                message="Normalizando volumen linealmente y uniendo segmentos con FFmpeg…",
            ),
        )

        final_wav = self.storage.local_output_dir / f"Vozora_{manifest.job_id}.wav"
        final_mp3 = final_wav.with_suffix(".mp3")

        assembly = self.audio_pipeline.assemble_and_export(
            raw_segment_wavs=raw_wavs,
            pauses_after_ms=pauses_ms,
            output_wav=final_wav,
            output_mp3=final_mp3,
            normalized_dir=self.storage.normalized_dir(manifest.job_id),
            normalization=norm_cfg,
            sample_rate=self.engine.sample_rate,
        )
        postprocess_s = time.perf_counter() - post_start

        _emit(
            progress_callback,
            ProgressEvent(
                stage="saving_drive",
                fraction=0.94,
                completed_segments=total_segments,
                total_segments=total_segments,
                message="Guardando audio maestro, metadatos y benchmarks en Google Drive…",
            ),
        )

        total_synth_s = sum(seg.synthesis_s for seg in manifest.segments)
        vram_values = [seg.vram_peak_gb for seg in manifest.segments]
        vram_peak = max(vram_values) if vram_values else 0.0
        vram_mean = (sum(vram_values) / len(vram_values)) if vram_values else 0.0
        cuda_flag = cuda_used_any or (vram_peak > 0.0)
        wall_total_s = time.perf_counter() - wall_start

        benchmark = BenchmarkRecord.build(
            job_id=manifest.job_id,
            profile=manifest.profile,
            voice_key=manifest.voice_key,
            num_steps=manifest.num_steps,
            guidance_scale=manifest.guidance_scale,
            speed=manifest.speed,
            seed=manifest.seed,
            device=self.engine.device_name,
            cuda_used=cuda_flag,
            total_chars=manifest.total_chars,
            segment_count=total_segments,
            resumed_segments=resumed_segments,
            audio_duration_s=assembly.duration_s,
            synthesis_time_s=total_synth_s,
            postprocess_time_s=postprocess_s,
            total_wall_time_s=wall_total_s,
            vram_peak_gb=vram_peak,
            vram_mean_segment_gb=vram_mean,
            normalized=norm_cfg.enabled,
            target_lufs=norm_cfg.target_lufs,
            sentence_pause_ms=int(manifest.segmentation.get("sentence_pause_ms", 0)),
            paragraph_pause_ms=int(manifest.segmentation.get("paragraph_pause_ms", 0)),
            version=self.version,
        )

        # Reconstruir texto completo desde los segmentos para retrocompatibilidad con metadatos V1.0.
        reconstructed_parts: List[str] = []
        current_para: List[str] = []
        for seg in manifest.segments:
            current_para.append(seg.text)
            if seg.is_paragraph_end:
                reconstructed_parts.append(" ".join(current_para))
                current_para = []
        if current_para:
            reconstructed_parts.append(" ".join(current_para))
        reconstructed_text = "\n\n".join(reconstructed_parts)

        # Metadatos JSON retrocompatibles con las claves de V1.0 + campos V1.1.
        metadata: Dict[str, Any] = {
            "version": self.version,
            "job_id": manifest.job_id,
            "perfil": manifest.profile,
            "voice_key": manifest.voice_key,
            "texto": reconstructed_text,
            "texto_chars": manifest.total_chars,
            "texto_hash": manifest.text_hash,
            "source_name": manifest.source_name,
            "source_format": manifest.source_format,
            "pasos": manifest.num_steps,
            "guidance": manifest.guidance_scale,
            "velocidad": manifest.speed,
            "semilla": manifest.seed,
            "segmentos": total_segments,
            "segmentos_recuperados": resumed_segments,
            "duracion_s": assembly.duration_s,
            "pausas_totales_ms": assembly.total_pause_ms,
            "procesamiento_s": total_synth_s,
            "postproceso_s": postprocess_s,
            "rtf": benchmark.rtf,
            "vram_gb": benchmark.vram_peak_gb,
            "cuda_used": benchmark.cuda_used,
            "normalizacion": manifest.normalization,
            "ganancias_segmento_db": list(assembly.segment_gains_db),
            "wav": final_wav.name,
            "mp3": final_mp3.name,
        }

        saved_paths = self.storage.persist_final_outputs(final_wav, final_mp3, metadata)
        self.benchmark_store.record(benchmark)

        manifest.status = "completed"
        manifest.outputs = saved_paths
        manifest.last_error = None
        self.storage.save_manifest(manifest)

        _emit(
            progress_callback,
            ProgressEvent(
                stage="completed",
                fraction=1.0,
                completed_segments=total_segments,
                total_segments=total_segments,
                message="Síntesis completada y respaldada correctamente.",
                eta_s=0.0,
            ),
        )

        return SynthesisResult(
            job_id=manifest.job_id,
            manifest=manifest,
            assembly=assembly,
            benchmark=benchmark,
            saved_paths=saved_paths,
            resumed_segments=resumed_segments,
        )
