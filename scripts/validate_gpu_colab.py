"""Suite de validación real en GPU CUDA para Google Colab (Vozora Studio V1.1).

Ejecuta pruebas reales con k2-fsa/OmniVoice sobre CUDA (sin simular métricas GPU):
1. Verificación de entorno CUDA + FFmpeg + integridad en solo lectura de referencias.
2. Regresión V1.0 (texto corto, 1 segmento).
3. Síntesis de texto largo (> 6 000 caracteres) con pausas, normalización lineal y Drive.
4. Importación real de guion Markdown/SRT + síntesis.
5. Recuperación real de trabajo interrumpido tras borrado del directorio local (/content).

Uso en Google Colab (Celda 6 tras cargar `engine` o por CLI):
    python scripts/validate_gpu_colab.py --base /content/drive/MyDrive/VozoraStudio/vozora_workspace
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vozora_studio import (
    AudioPipeline,
    BenchmarkStore,
    JobStorage,
    LongFormSynthesisPipeline,
    NormalizationConfig,
    OmniVoiceEngine,
    SegmentationConfig,
    SynthesisRequest,
    import_document,
    load_voice_profiles,
)


SHORT_V1_TEXT = (
    "Hola, esta es una prueba corta de regresión de Vozora Studio versión uno punto uno. "
    "Verificamos calidad vocal, tiempo de síntesis, RTF y consumo real de memoria VRAM en GPU CUDA."
)


def build_long_form_test_text(min_chars: int = 6200) -> str:
    """Construye un guion narrativo en español de > 6 000 caracteres con varios párrafos."""
    paragraphs_seed = [
        (
            "Bienvenidos a la validación de textos largos de Vozora Studio. "
            "En esta prueba comprobamos cómo la segmentación inteligente divide un guion extenso "
            "respetando cada oración, los signos de puntuación y los límites naturales de párrafo. "
            "De esta manera evitamos cortes bruscos y mantenemos una cadencia cómoda para el oyente."
        ),
        (
            "Un punto crítico en la síntesis neuronal de larga duración es conservar exactamente "
            "la misma identidad vocal desde el primer segundo hasta el cierre del episodio. "
            "Para lograrlo, el motor prepara una sola vez el prompt de clonación desde la grabación "
            "de referencia en modo solo lectura y lo reutiliza de forma secuencial en cada bloque."
        ),
        (
            "Además del timbre, la consistencia del volumen resulta fundamental cuando ensamblamos "
            "múltiples fragmentos en una pista continua. En lugar de aplicar compresión agresiva "
            "o ecualización que alteren el carácter original de la voz, el pipeline mide la sonoridad "
            "EBU R128 de cada segmento y aplica una ganancia estrictamente lineal respetando el techo de pico."
        ),
        (
            "Entre frases consecutivas y cambios de párrafo se insertan pausas configurables en milisegundos. "
            "Después, FFmpeg une todos los segmentos normalizados y sus silencios exactos mediante el demuxer "
            "concat, generando tanto un archivo maestro WAV sin pérdida como una versión MP3 lista para publicar."
        ),
        (
            "Finalmente, cada bloque completado se guarda de forma atómica en Google Drive junto con "
            "su manifiesto de progreso. Si una sesión de Google Colab se interrumpe de manera inesperada, "
            "el estudio puede restaurar los fragmentos ya sintetizados y reanudar el trabajo exactamente "
            "en el segmento pendiente sin repetir cálculos costosos en GPU."
        ),
    ]
    blocks: List[str] = []
    total = 0
    idx = 0
    while total < min_chars:
        para = paragraphs_seed[idx % len(paragraphs_seed)]
        numbered = f"Sección {idx + 1}. {para}"
        blocks.append(numbered)
        total += len(numbered) + 2
        idx += 1
    return "\n\n".join(blocks)


SAMPLE_SRT_SCRIPT = """1
00:00:00,400 --> 00:00:03,200
<i>Prueba de importación desde subtítulos SRT.</i>

2
00:00:03,500 --> 00:00:06,400
Comprobamos limpieza de etiquetas y continuidad narrativa.

3
00:00:09,000 --> 00:00:12,100
Tras una pausa larga se genera un nuevo párrafo automáticamente.
"""


@dataclass
class GpuTestCaseReport:
    name: str
    passed: bool
    details: Dict[str, Any]
    error: Optional[str] = None


def _hash_reference_files(base_dir: Path) -> Dict[str, str]:
    profiles = load_voice_profiles(base_dir)
    hashes: Dict[str, str] = {}
    for key, cfg in profiles.items():
        ref_path = Path(cfg["ref_audio"])
        hashes[key] = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    return hashes


class _InterruptAfterNCallsEngine:
    """Wrapper temporal sobre el motor real para provocar una interrupción controlada tras N segmentos."""

    def __init__(self, inner: OmniVoiceEngine, fail_after_calls: int) -> None:
        self._inner = inner
        self._fail_after_calls = fail_after_calls
        self.calls = 0

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def synthesize_segment(self, *args: Any, **kwargs: Any) -> Any:
        if self.calls >= self._fail_after_calls:
            raise RuntimeError(
                f"Interrupción controlada de validación tras {self._fail_after_calls} segmentos."
            )
        self.calls += 1
        return self._inner.synthesize_segment(*args, **kwargs)


def run_gpu_validation_suite(
    *,
    base_dir: Path | str,
    engine: Optional[OmniVoiceEngine] = None,
    local_work_dir: Path | str = "/content/vozora_gpu_validation_tmp",
    require_cuda: bool = True,
) -> Dict[str, Any]:
    """Ejecuta la validación integral V1.1 en GPU CUDA real y guarda el reporte en Drive."""
    base = Path(base_dir)
    env = OmniVoiceEngine.verify_runtime_environment(
        require_cuda=require_cuda,
        require_ffmpeg=True,
    )

    if engine is None:
        engine = OmniVoiceEngine(
            model_id="k2-fsa/OmniVoice",
            device_map="cuda" if env["cuda_available"] else "cpu",
            dtype_name="float16",
            clear_cuda_cache_between_segments=True,
        )
        engine.load_model(require_cuda=require_cuda)

    if not engine.loaded_voice_keys:
        engine.prepare_voice_prompts(base)

    ref_hashes_before = _hash_reference_files(base)

    work_root = Path(local_work_dir)
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    drive_validation_root = base / "produccion" / "validacion_v1_1"
    drive_validation_root.mkdir(parents=True, exist_ok=True)

    storage = JobStorage(
        local_output_dir=work_root / "output",
        drive_persist_dir=drive_validation_root,
    )
    benchmarks = BenchmarkStore(
        local_dir=work_root / "output",
        drive_dir=drive_validation_root,
    )
    audio_pipe = AudioPipeline(mp3_bitrate="192k")
    pipeline = LongFormSynthesisPipeline(
        engine=engine,
        storage=storage,
        audio_pipeline=audio_pipe,
        benchmark_store=benchmarks,
    )

    cases: List[GpuTestCaseReport] = []
    suite_start = time.perf_counter()

    # 1. Prueba corta de regresión V1.0
    try:
        res_short = pipeline.run(
            SynthesisRequest(
                text=SHORT_V1_TEXT,
                profile="Lectura — Natural",
                seed=42,
                segmentation=SegmentationConfig(max_chars=500),
                normalization=NormalizationConfig(enabled=True, target_lufs=-16.0),
                source_name="validation_short",
                source_format="text",
            )
        )
        assert res_short.assembly.wav_path.is_file()
        assert res_short.assembly.mp3_path.is_file()
        assert Path(res_short.saved_paths["drive_wav"]).is_file()
        assert Path(res_short.saved_paths["drive_mp3"]).is_file()
        if require_cuda:
            assert res_short.benchmark.cuda_used is True
            assert res_short.benchmark.vram_peak_gb > 0.0
        cases.append(
            GpuTestCaseReport(
                name="1_short_v1_regression",
                passed=True,
                details={
                    "profile": res_short.benchmark.profile,
                    "segments": res_short.benchmark.segment_count,
                    "audio_duration_s": res_short.benchmark.audio_duration_s,
                    "synthesis_time_s": res_short.benchmark.synthesis_time_s,
                    "postprocess_time_s": res_short.benchmark.postprocess_time_s,
                    "rtf": res_short.benchmark.rtf,
                    "realtime_factor_x": res_short.benchmark.realtime_factor_x,
                    "vram_peak_gb": res_short.benchmark.vram_peak_gb,
                    "cuda_used": res_short.benchmark.cuda_used,
                },
            )
        )
    except Exception as exc:
        cases.append(
            GpuTestCaseReport(name="1_short_v1_regression", passed=False, details={}, error=str(exc))
        )

    # 2. Prueba larga (> 6 000 caracteres)
    try:
        long_text = build_long_form_test_text(min_chars=6200)
        res_long = pipeline.run(
            SynthesisRequest(
                text=long_text,
                profile="Narración — Refinado",
                seed=42,
                segmentation=SegmentationConfig(
                    max_chars=350,
                    sentence_pause_ms=350,
                    paragraph_pause_ms=850,
                ),
                normalization=NormalizationConfig(enabled=True, target_lufs=-16.0),
                source_name="validation_long_6200",
                source_format="text",
            )
        )
        assert res_long.benchmark.total_chars > 6000
        assert res_long.benchmark.segment_count >= 15
        assert res_long.assembly.wav_path.is_file()
        assert res_long.assembly.mp3_path.is_file()
        assert Path(res_long.saved_paths["drive_wav"]).is_file()
        assert Path(res_long.saved_paths["drive_mp3"]).is_file()
        if require_cuda:
            assert res_long.benchmark.cuda_used is True
            assert res_long.benchmark.vram_peak_gb > 0.0
        cases.append(
            GpuTestCaseReport(
                name="2_long_form_over_6000_chars",
                passed=True,
                details={
                    "profile": res_long.benchmark.profile,
                    "total_chars": res_long.benchmark.total_chars,
                    "segments": res_long.benchmark.segment_count,
                    "audio_duration_s": res_long.benchmark.audio_duration_s,
                    "total_pause_s": round(res_long.assembly.total_pause_ms / 1000.0, 2),
                    "synthesis_time_s": res_long.benchmark.synthesis_time_s,
                    "postprocess_time_s": res_long.benchmark.postprocess_time_s,
                    "rtf": res_long.benchmark.rtf,
                    "realtime_factor_x": res_long.benchmark.realtime_factor_x,
                    "vram_peak_gb": res_long.benchmark.vram_peak_gb,
                    "vram_mean_segment_gb": res_long.benchmark.vram_mean_segment_gb,
                    "cuda_used": res_long.benchmark.cuda_used,
                },
            )
        )
    except Exception as exc:
        cases.append(
            GpuTestCaseReport(
                name="2_long_form_over_6000_chars", passed=False, details={}, error=str(exc)
            )
        )

    # 3. Importación SRT real + síntesis
    try:
        srt_path = work_root / "sample_validation.srt"
        srt_path.write_text(SAMPLE_SRT_SCRIPT, encoding="utf-8")
        doc = import_document(srt_path)
        res_srt = pipeline.run(
            SynthesisRequest(
                text=doc.text,
                profile="Lectura — Expresivo",
                seed=77,
                segmentation=SegmentationConfig(max_chars=240),
                normalization=NormalizationConfig(enabled=True, target_lufs=-16.0),
                source_name=doc.source_name,
                source_format=doc.source_format,
            )
        )
        assert doc.paragraph_count == 2
        assert res_srt.assembly.wav_path.is_file()
        assert res_srt.assembly.mp3_path.is_file()
        cases.append(
            GpuTestCaseReport(
                name="3_srt_import_and_synthesis",
                passed=True,
                details={
                    "paragraphs": doc.paragraph_count,
                    "segments": res_srt.benchmark.segment_count,
                    "audio_duration_s": res_srt.benchmark.audio_duration_s,
                    "rtf": res_srt.benchmark.rtf,
                    "vram_peak_gb": res_srt.benchmark.vram_peak_gb,
                },
            )
        )
    except Exception as exc:
        cases.append(
            GpuTestCaseReport(
                name="3_srt_import_and_synthesis", passed=False, details={}, error=str(exc)
            )
        )

    # 4. Recuperación real tras interrupción + borrado de /content local
    try:
        recovery_text = "\n\n".join(
            [
                "Primer bloque de recuperación en GPU CUDA guardado automáticamente en Drive.",
                "Segundo bloque también sintetizado y respaldado antes de simular desconexión.",
                "Tercer bloque que debe generarse únicamente tras restaurar el trabajo.",
                "Cuarto y último bloque para cerrar la prueba de resiliencia en Colab.",
            ]
        )
        rec_local = work_root / "recovery_ephemeral_local"
        rec_storage_1 = JobStorage(
            local_output_dir=rec_local,
            drive_persist_dir=drive_validation_root,
        )
        failing_engine = _InterruptAfterNCallsEngine(engine, fail_after_calls=2)
        rec_pipe_1 = LongFormSynthesisPipeline(
            engine=failing_engine,  # type: ignore[arg-type]
            storage=rec_storage_1,
            audio_pipeline=audio_pipe,
            benchmark_store=benchmarks,
        )
        job_id = "gpu_recovery_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        interrupted = False
        try:
            rec_pipe_1.run(
                SynthesisRequest(
                    text=recovery_text,
                    profile="Narración — Natural",
                    seed=99,
                    job_id=job_id,
                    segmentation=SegmentationConfig(max_chars=140, min_chars=20),
                )
            )
        except RuntimeError:
            interrupted = True
        assert interrupted, "La interrupción controlada no se disparó."

        # Borrar almacenamiento local efímero para simular reinicio real de runtime Colab.
        shutil.rmtree(rec_local)
        assert not rec_local.exists()

        rec_storage_2 = JobStorage(
            local_output_dir=rec_local,
            drive_persist_dir=drive_validation_root,
        )
        rec_pipe_2 = LongFormSynthesisPipeline(
            engine=engine,
            storage=rec_storage_2,
            audio_pipeline=audio_pipe,
            benchmark_store=benchmarks,
        )
        res_rec = rec_pipe_2.resume(job_id)
        assert res_rec.resumed_segments == 2
        assert res_rec.manifest.status == "completed"
        assert res_rec.assembly.wav_path.is_file()
        assert res_rec.assembly.mp3_path.is_file()
        cases.append(
            GpuTestCaseReport(
                name="4_interrupted_job_recovery_from_drive",
                passed=True,
                details={
                    "job_id": job_id,
                    "total_segments": res_rec.benchmark.segment_count,
                    "resumed_segments": res_rec.resumed_segments,
                    "audio_duration_s": res_rec.benchmark.audio_duration_s,
                    "rtf": res_rec.benchmark.rtf,
                    "vram_peak_gb": res_rec.benchmark.vram_peak_gb,
                },
            )
        )
    except Exception as exc:
        cases.append(
            GpuTestCaseReport(
                name="4_interrupted_job_recovery_from_drive",
                passed=False,
                details={},
                error=str(exc),
            )
        )

    # 5. Comprobación de integridad de grabaciones originales (solo lectura)
    ref_hashes_after = _hash_reference_files(base)
    originals_intact = ref_hashes_before == ref_hashes_after
    cases.append(
        GpuTestCaseReport(
            name="5_original_recordings_unmodified",
            passed=originals_intact,
            details={"voices_checked": list(ref_hashes_before.keys())},
            error=None if originals_intact else "Cambió el hash SHA-256 de una referencia original.",
        )
    )

    all_passed = all(c.passed for c in cases)
    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": "1.1.0",
        "branch": "feature/long-form-synthesis",
        "environment": {
            "python": sys.version.split()[0],
            "cuda_available": env["cuda_available"],
            "gpu_name": env["gpu_name"] or engine.device_name,
            "ffmpeg_path": env["ffmpeg_path"],
        },
        "all_passed": all_passed,
        "total_elapsed_s": round(time.perf_counter() - suite_start, 2),
        "cases": [asdict(c) for c in cases],
    }

    report_json_path = drive_validation_root / "gpu_validation_report_v1.1.json"
    report_md_path = drive_validation_root / "gpu_validation_report_v1.1.md"
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = format_validation_report_markdown(report)
    report_md_path.write_text(md_text, encoding="utf-8")
    report["report_json_path"] = str(report_json_path)
    report["report_md_path"] = str(report_md_path)
    return report


def format_validation_report_markdown(report: Dict[str, Any]) -> str:
    env = report["environment"]
    status_emoji = "APROBADA" if report["all_passed"] else "CON FALLOS"
    lines = [
        f"## Validación GPU CUDA · Vozora Studio v{report['version']} ({status_emoji})",
        f"- Fecha (UTC): `{report['timestamp_utc']}`",
        f"- GPU / Dispositivo: `{env['gpu_name']}` (CUDA: `{env['cuda_available']}`)",
        f"- Python: `{env['python']}`",
        f"- Tiempo total suite: `{report['total_elapsed_s']} s`",
        "",
        "| Prueba | Estado | Métricas clave |",
        "| --- | --- | --- |",
    ]
    for case in report["cases"]:
        st = "OK" if case["passed"] else f"FAIL: {case['error']}"
        metrics = ", ".join(f"{k}={v}" for k, v in case["details"].items())
        lines.append(f"| `{case['name']}` | {st} | {metrics} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecuta la suite de validación GPU CUDA de Vozora Studio V1.1."
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("/content/drive/MyDrive/VozoraStudio/vozora_workspace"),
        help="Ruta base privada en Google Drive con perfiles.json y referencias.",
    )
    parser.add_argument(
        "--local-work-dir",
        type=Path,
        default=Path("/content/vozora_gpu_validation_tmp"),
        help="Directorio temporal efímero local en Colab.",
    )
    args = parser.parse_args()

    report = run_gpu_validation_suite(
        base_dir=args.base,
        local_work_dir=args.local_work_dir,
        require_cuda=True,
    )
    print(format_validation_report_markdown(report))
    print("\nReporte guardado en Drive:", report["report_md_path"])
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
