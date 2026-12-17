"""Pruebas integrales del pipeline V1.1: identidad vocal, progreso, recuperación, Drive, benchmarks y cuaderno."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vozora_studio.audio_pipeline import AudioPipeline, NormalizationConfig, write_pcm16_wav
from vozora_studio.benchmarks import BenchmarkStore
from vozora_studio.engine import OmniVoiceEngine
from vozora_studio.pipeline import LongFormSynthesisPipeline, ProgressEvent, SynthesisRequest
from vozora_studio.segmentation import SegmentationConfig
from vozora_studio.storage import JobStorage
from vozora_studio.ui import cambiar_perfil, format_recoverable_choices, parse_uploaded_script


class FakeOmniVoiceBackend:
    """Doble determinista en CPU para pruebas (nunca simula métricas CUDA/GPU)."""

    sampling_rate = 24000

    def __init__(self, fail_on_call: Optional[int] = None) -> None:
        self.fail_on_call = fail_on_call
        self.generate_calls: List[dict[str, Any]] = []
        self.prompt_calls: List[tuple[str, str]] = []

    def create_voice_clone_prompt(self, ref_audio: str, ref_text: str) -> object:
        self.prompt_calls.append((ref_audio, ref_text))
        # Objeto único por referencia para comprobar identidad con `is`.
        return {"token": f"prompt::{Path(ref_audio).name}", "ref_text": ref_text}

    def generate(
        self,
        text: str,
        voice_clone_prompt: Any,
        num_step: int,
        guidance_scale: float,
        speed: float,
    ) -> Sequence[Any]:
        call_num = len(self.generate_calls)
        self.generate_calls.append(
            {
                "text": text,
                "prompt": voice_clone_prompt,
                "num_step": num_step,
                "guidance_scale": guidance_scale,
                "speed": speed,
            }
        )
        if self.fail_on_call is not None and call_num == self.fail_on_call:
            raise RuntimeError("Interrupción simulada en medio del trabajo")

        # Duración proporcional al texto (mínimo 0.45 s para medición EBU R128 real).
        dur_s = max(0.45, min(1.2, len(text) / 140.0))
        n = int(round(dur_s * self.sampling_rate))
        samples = [
            0.18 * math.sin(2.0 * math.pi * 200.0 * (i / self.sampling_rate))
            for i in range(n)
        ]
        return [samples]


class TestPipelineRecoveryAndBenchmarks(unittest.TestCase):
    def _create_fake_project_base(self, root: Path) -> tuple[Path, Path, Path]:
        base = root / "vozora_workspace"
        refs = base / "refs"
        refs.mkdir(parents=True)
        creator_ref = refs / "creator_orig.wav"
        narrator_ref = refs / "narrator_orig.wav"
        write_pcm16_wav(creator_ref, [0.1] * 4800, 24000)
        write_pcm16_wav(narrator_ref, [0.1] * 4800, 24000)

        perfiles = {
            "lectura": {
                "ref_audio": "refs/creator_orig.wav",
                "ref_text": "Referencia original creator.",
            },
            "narracion": {
                "ref_audio": "refs/narrator_orig.wav",
                "ref_text": "Referencia original narrator.",
            },
        }
        (base / "perfiles.json").write_text(json.dumps(perfiles), encoding="utf-8")
        return base, creator_ref, narrator_ref

    def test_end_to_end_long_form_preserves_voice_identity_progress_drive_and_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, creator_ref, narrator_ref = self._create_fake_project_base(root)
            orig_creator_hash = hashlib.sha256(creator_ref.read_bytes()).hexdigest()
            orig_narrator_hash = hashlib.sha256(narrator_ref.read_bytes()).hexdigest()

            backend = FakeOmniVoiceBackend()
            engine = OmniVoiceEngine(model=backend, device_map="cpu")
            engine.prepare_voice_prompts(base)

            local_out = root / "local_output"
            drive_out = base / "produccion"
            storage = JobStorage(local_output_dir=local_out, drive_persist_dir=drive_out)
            benchmarks = BenchmarkStore(local_dir=local_out, drive_dir=drive_out)
            pipeline = LongFormSynthesisPipeline(
                engine=engine,
                storage=storage,
                audio_pipeline=AudioPipeline(),
                benchmark_store=benchmarks,
            )

            text = (
                "Primer párrafo con varias oraciones para validar la síntesis secuencial. "
                "Esta segunda oración permanece dentro del mismo bloque o pasa al siguiente.\n\n"
                "Segundo párrafo independiente con pausa más larga al final del primero. "
                "El motor debe conservar exactamente la misma identidad vocal.\n\n"
                "Tercer párrafo de cierre para comprobar la exportación en WAV y MP3."
            )

            events: List[ProgressEvent] = []
            result = pipeline.run(
                SynthesisRequest(
                    text=text,
                    profile="Narración — Refinado",
                    seed=1234,
                    segmentation=SegmentationConfig(
                        max_chars=120,
                        min_chars=20,
                        sentence_pause_ms=250,
                        paragraph_pause_ms=750,
                    ),
                    normalization=NormalizationConfig(enabled=True, target_lufs=-16.0),
                ),
                progress_callback=events.append,
            )

            # 1. Varios segmentos sintetizados secuencialmente con el MISMO prompt vocal cacheado.
            self.assertGreaterEqual(len(backend.generate_calls), 3)
            expected_prompt = engine.get_voice_prompt("narracion")
            for call in backend.generate_calls:
                self.assertIs(call["prompt"], expected_prompt)
                self.assertEqual(call["num_step"], 64)
                self.assertEqual(call["guidance_scale"], 3.0)
                self.assertEqual(call["speed"], 0.95)

            # 2. Grabaciones originales intactas.
            self.assertEqual(hashlib.sha256(creator_ref.read_bytes()).hexdigest(), orig_creator_hash)
            self.assertEqual(hashlib.sha256(narrator_ref.read_bytes()).hexdigest(), orig_narrator_hash)

            # 3. Progreso monotónico hasta 1.0.
            self.assertTrue(events)
            self.assertEqual(events[-1].stage, "completed")
            self.assertEqual(events[-1].fraction, 1.0)
            fractions = [e.fraction for e in events]
            self.assertEqual(fractions, sorted(fractions))

            # 4. Guardado automático en Drive (WAV, MP3 y JSON retrocompatible V1.0).
            self.assertIn("drive_wav", result.saved_paths)
            self.assertIn("drive_mp3", result.saved_paths)
            self.assertTrue(Path(result.saved_paths["drive_wav"]).is_file())
            self.assertTrue(Path(result.saved_paths["drive_mp3"]).is_file())
            meta = json.loads(Path(result.saved_paths["drive_metadata_json"]).read_text("utf-8"))
            self.assertEqual(meta["perfil"], "Narración — Refinado")
            self.assertIn("texto", meta)
            self.assertFalse(meta["cuda_used"])

            # 5. Benchmarks persistidos en JSONL y CSV en local y Drive sin simular GPU.
            self.assertTrue(benchmarks.local_jsonl_path.is_file())
            self.assertTrue(benchmarks.drive_csv_path.is_file())
            with benchmarks.drive_csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["job_id"], result.job_id)
            self.assertEqual(rows[0]["cuda_used"], "False")
            self.assertEqual(float(rows[0]["vram_peak_gb"]), 0.0)
            self.assertIn("N/A (CPU)", benchmarks.format_markdown_table())

    def test_interrupted_job_recovery_even_after_colab_local_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _, _ = self._create_fake_project_base(root)

            # Fase 1: falla en el segmento índice 2 (tras completar 0 y 1).
            failing_backend = FakeOmniVoiceBackend(fail_on_call=2)
            engine1 = OmniVoiceEngine(model=failing_backend, device_map="cpu")
            engine1.prepare_voice_prompts(base)

            local_out = root / "colab_ephemeral_content"
            drive_out = base / "produccion"
            storage1 = JobStorage(local_output_dir=local_out, drive_persist_dir=drive_out)
            pipeline1 = LongFormSynthesisPipeline(engine=engine1, storage=storage1)

            text = "\n\n".join(
                [
                    "Bloque uno con contenido suficientemente largo para ser independiente.",
                    "Bloque dos que también debe quedar respaldado en Google Drive.",
                    "Bloque tres donde simulamos una caída de sesión de Google Colab.",
                    "Bloque cuatro que se completará tras recuperar el trabajo.",
                ]
            )

            job_id = "20261217_test_recovery"
            with self.assertRaises(RuntimeError):
                pipeline1.run(
                    SynthesisRequest(
                        text=text,
                        profile="Lectura — Natural",
                        job_id=job_id,
                        segmentation=SegmentationConfig(max_chars=120, min_chars=20),
                    )
                )

            # Simular reinicio completo de /content de Colab borrando todo el directorio local.
            shutil.rmtree(local_out)
            self.assertFalse(local_out.exists())

            # Fase 2: nueva sesión conectada al mismo Google Drive.
            healthy_backend = FakeOmniVoiceBackend(fail_on_call=None)
            engine2 = OmniVoiceEngine(model=healthy_backend, device_map="cpu")
            engine2.prepare_voice_prompts(base)

            storage2 = JobStorage(local_output_dir=local_out, drive_persist_dir=drive_out)
            pipeline2 = LongFormSynthesisPipeline(engine=engine2, storage=storage2)

            recoverable = storage2.list_recoverable_jobs()
            self.assertEqual([m.job_id for m in recoverable], [job_id])
            self.assertEqual(recoverable[0].completed_count, 2)
            self.assertEqual(recoverable[0].status, "failed")

            choices = format_recoverable_choices(pipeline2)
            self.assertEqual(len(choices), 1)
            self.assertEqual(choices[0][1], job_id)

            resumed_result = pipeline2.resume(job_id)
            self.assertEqual(resumed_result.resumed_segments, 2)
            # Solo deben haberse sintetizado los 2 segmentos restantes (índices 2 y 3).
            self.assertEqual(len(healthy_backend.generate_calls), 2)
            self.assertEqual(resumed_result.manifest.status, "completed")
            self.assertTrue(resumed_result.assembly.wav_path.is_file())
            self.assertTrue(resumed_result.assembly.mp3_path.is_file())
            # Ya no debe aparecer en la lista de trabajos pendientes.
            self.assertEqual(storage2.list_recoverable_jobs(), [])

    def test_ui_helpers_and_colab_notebook_validity(self) -> None:
        self.assertEqual(cambiar_perfil("Lectura — Expresivo"), (32, 3.0, 0.95))

        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "script.md"
            md_path.write_text("# Título\n\nHola **mundo**.", encoding="utf-8")
            text, status, name, fmt = parse_uploaded_script(str(md_path))
            self.assertEqual(text, "Título.\n\nHola mundo.")
            self.assertEqual(name, "script.md")
            self.assertEqual(fmt, "markdown")
            self.assertIn("script.md", status)

        nb_path = Path(__file__).resolve().parents[1] / "Vozora_Studio.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"]["accelerator"], "GPU")
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 6)

        for idx, cell in enumerate(code_cells):
            source = "".join(cell["source"])
            non_magic = "\n".join(
                line for line in source.splitlines() if not line.lstrip().startswith("%")
            )
            ast.parse(non_magic, filename=f"colab_cell_{idx + 1}.py")

    def test_v1_single_segment_compatibility_and_seed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _, _ = self._create_fake_project_base(root)
            backend = FakeOmniVoiceBackend()
            engine = OmniVoiceEngine(model=backend, device_map="cpu")
            engine.prepare_voice_prompts(base)

            storage = JobStorage(local_output_dir=root / "out", drive_persist_dir=base / "produccion")
            pipeline = LongFormSynthesisPipeline(engine=engine, storage=storage)

            result = pipeline.run(
                SynthesisRequest(
                    text="Prueba corta compatible con V1.0.",
                    profile="Lectura — Natural",
                    seed=42,
                    normalization=NormalizationConfig(enabled=False),
                )
            )
            self.assertEqual(result.benchmark.mode, "single")
            self.assertEqual(result.benchmark.segment_count, 1)
            self.assertFalse(result.assembly.normalized)
            self.assertEqual(result.assembly.segment_gains_db, (0.0,))
            self.assertTrue(result.assembly.wav_path.is_file())
            self.assertTrue(result.assembly.mp3_path.is_file())

            with self.assertRaises(ValueError):
                pipeline.run(
                    SynthesisRequest(
                        text="Semilla inválida.",
                        profile="Lectura — Natural",
                        seed=-1,
                    )
                )

    def test_colab_gpu_validation_script_structure_with_mock_backend(self) -> None:
        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        sys.path.insert(0, str(scripts_dir))
        from validate_gpu_colab import format_validation_report_markdown, run_gpu_validation_suite

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _, _ = self._create_fake_project_base(root)
            backend = FakeOmniVoiceBackend()
            engine = OmniVoiceEngine(model=backend, device_map="cpu")
            engine.prepare_voice_prompts(base)

            report = run_gpu_validation_suite(
                base_dir=base,
                engine=engine,
                local_work_dir=root / "val_tmp",
                require_cuda=False,
            )
            self.assertTrue(report["all_passed"], msg=json.dumps(report, indent=2))
            self.assertEqual(len(report["cases"]), 5)
            self.assertTrue(Path(report["report_json_path"]).is_file())
            self.assertTrue(Path(report["report_md_path"]).is_file())
            md = format_validation_report_markdown(report)
            self.assertIn("2_long_form_over_6000_chars", md)
            self.assertIn("4_interrupted_job_recovery_from_drive", md)


if __name__ == "__main__":
    unittest.main()
