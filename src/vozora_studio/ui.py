"""Interfaz Gradio V1.1 retrocompatible con Vozora Studio V1.0."""

from __future__ import annotations

from getpass import getpass
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .audio_pipeline import NormalizationConfig
from .importers import import_document
from .pipeline import LongFormSynthesisPipeline, ProgressEvent, SynthesisRequest
from .presets import DEFAULT_PRESET_NAME, get_preset_parameters, list_preset_names
from .segmentation import SegmentationConfig


def cambiar_perfil(nombre: str) -> Tuple[int, float, float]:
    """Devuelve (pasos, guidance, velocidad) para el perfil vocal seleccionado."""
    return get_preset_parameters(nombre)


def format_recoverable_choices(pipeline: LongFormSynthesisPipeline) -> List[Tuple[str, str]]:
    """Construye opciones (etiqueta, job_id) para el selector de recuperación."""
    jobs = pipeline.storage.list_recoverable_jobs()
    return [(job.summary_label(), job.job_id) for job in jobs]


def parse_uploaded_script(file_path: Optional[str]) -> Tuple[str, str, str, str]:
    """Importa un archivo TXT, Markdown o SRT subido desde Gradio.

    Retorna ``(texto_extraido, mensaje_estado, nombre_archivo, formato)``.
    """
    if not file_path:
        return "", "_No se seleccionó ningún archivo._", "editor", "text"

    doc = import_document(file_path)
    warning_block = ""
    if doc.warnings:
        warning_block = "\n- Avisos: " + "; ".join(doc.warnings)
    status = (
        f"**Archivo importado:** `{doc.source_name}` ({doc.source_format.upper()}) · "
        f"{doc.paragraph_count} párrafo(s) · {doc.char_count} caracteres{warning_block}"
    )
    return doc.text, status, doc.source_name, doc.source_format


def _make_gradio_progress_adapter(progress: Any):
    """Adapta ProgressEvent al callable gr.Progress() de Gradio."""

    def _callback(event: ProgressEvent) -> None:
        if progress is None:
            return
        desc = event.message
        if event.eta_s is not None and event.eta_s > 0.5 and event.stage == "synthesizing":
            desc = f"{desc} · ETA ~{event.eta_s:.0f} s"
        try:
            progress(event.fraction, desc=desc)
        except Exception:
            pass

    return _callback


def build_gradio_app(pipeline: LongFormSynthesisPipeline) -> Any:
    """Construye la aplicación Gradio Blocks preservando la interfaz V1.0 + funciones V1.1."""
    try:
        import gradio as gr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Gradio no está instalado. Instálalo con `pip install gradio`."
        ) from exc

    preset_names = list_preset_names()

    def _on_import_file(file_obj: Optional[str]):
        if not file_obj:
            return gr.update(), "_Selecciona un archivo .txt, .md o .srt._", "editor", "text"
        try:
            text, status, src_name, src_fmt = parse_uploaded_script(file_obj)
        except Exception as exc:
            raise gr.Error(f"Error importando archivo: {exc}") from exc
        if not text:
            raise gr.Error("El archivo importado no contiene texto narrable.")
        return text, status, src_name, src_fmt

    def _refresh_recovery():
        choices = format_recoverable_choices(pipeline)
        value = choices[0][1] if choices else None
        return gr.update(choices=choices, value=value)

    def _refresh_benchmarks() -> str:
        return pipeline.benchmark_store.format_markdown_table(limit=15)

    def _generar_voz(
        texto: str,
        perfil: str,
        pasos: int,
        guidance: float,
        velocidad: float,
        semilla: int,
        max_chars: int,
        pausa_frases_ms: int,
        pausa_parrafos_ms: int,
        normalizar: bool,
        objetivo_lufs: float,
        source_name: str,
        source_format: str,
        progress=gr.Progress(track_tqdm=False),
    ):
        try:
            req = SynthesisRequest(
                text=texto,
                profile=perfil,
                num_steps=int(pasos),
                guidance_scale=float(guidance),
                speed=float(velocidad),
                seed=int(semilla),
                segmentation=SegmentationConfig(
                    max_chars=int(max_chars),
                    sentence_pause_ms=int(pausa_frases_ms),
                    paragraph_pause_ms=int(pausa_parrafos_ms),
                ),
                normalization=NormalizationConfig(
                    enabled=bool(normalizar),
                    target_lufs=float(objetivo_lufs),
                ),
                source_name=source_name or "editor",
                source_format=source_format or "text",
            )
            result = pipeline.run(
                req,
                progress_callback=_make_gradio_progress_adapter(progress),
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            raise gr.Error(f"Error durante la síntesis: {exc}") from exc

        wav_str = str(result.assembly.wav_path)
        mp3_str = str(result.assembly.mp3_path)
        stats_md = result.format_stats_markdown()
        bench_md = pipeline.benchmark_store.format_markdown_table(limit=15)
        choices = format_recoverable_choices(pipeline)
        rec_update = gr.update(choices=choices, value=choices[0][1] if choices else None)
        return wav_str, wav_str, mp3_str, stats_md, rec_update, bench_md

    def _reanudar_trabajo(
        job_id: Optional[str],
        progress=gr.Progress(track_tqdm=False),
    ):
        if not job_id:
            raise gr.Error("Selecciona un trabajo interrumpido para reanudar.")
        try:
            result = pipeline.resume(
                job_id,
                progress_callback=_make_gradio_progress_adapter(progress),
            )
        except Exception as exc:
            raise gr.Error(f"No se pudo reanudar el trabajo '{job_id}': {exc}") from exc

        wav_str = str(result.assembly.wav_path)
        mp3_str = str(result.assembly.mp3_path)
        stats_md = result.format_stats_markdown()
        bench_md = pipeline.benchmark_store.format_markdown_table(limit=15)
        choices = format_recoverable_choices(pipeline)
        rec_update = gr.update(choices=choices, value=choices[0][1] if choices else None)
        return wav_str, wav_str, mp3_str, stats_md, rec_update, bench_md

    initial_choices = format_recoverable_choices(pipeline)
    initial_choice_val = initial_choices[0][1] if initial_choices else None
    initial_benchmarks = pipeline.benchmark_store.format_markdown_table(limit=15)

    with gr.Blocks(title="Vozora Studio") as app:
        gr.Markdown(
            "# Vozora Studio · v1.1\n"
            "OmniVoice · Síntesis corta y de textos largos · GPU Colab · Guardado automático en Drive"
        )

        source_name_state = gr.State("editor")
        source_format_state = gr.State("text")

        with gr.Row():
            with gr.Column(scale=3):
                texto = gr.Textbox(
                    label="Texto para narrar",
                    lines=12,
                    placeholder="Escribe o importa tu guion (TXT, Markdown o SRT)…",
                )
                with gr.Row():
                    archivo_import = gr.File(
                        label="Importar archivo (.txt, .md, .srt)",
                        file_types=[".txt", ".md", ".markdown", ".srt"],
                        type="filepath",
                    )
                estado_import = gr.Markdown("_Opcional: sube un archivo .txt, .md o .srt para cargarlo._")
                perfil = gr.Dropdown(
                    preset_names,
                    value=DEFAULT_PRESET_NAME,
                    label="Perfil vocal",
                )
                generar = gr.Button("Generar voz", variant="primary")

            with gr.Column(scale=2):
                pasos = gr.Slider(16, 96, value=32, step=8, label="Pasos de difusión")
                guidance = gr.Slider(1.0, 4.0, value=2.0, step=0.1, label="Guidance Scale")
                velocidad = gr.Slider(0.75, 1.25, value=0.90, step=0.05, label="Velocidad")
                semilla = gr.Number(value=42, precision=0, label="Semilla")

                with gr.Accordion("Textos largos, pausas y volumen (V1.1)", open=True):
                    max_chars = gr.Slider(
                        120,
                        1200,
                        value=350,
                        step=10,
                        label="Máx. caracteres por segmento",
                    )
                    pausa_frases_ms = gr.Slider(
                        0,
                        1500,
                        value=350,
                        step=50,
                        label="Pausa entre frases (ms)",
                    )
                    pausa_parrafos_ms = gr.Slider(
                        0,
                        3000,
                        value=850,
                        step=50,
                        label="Pausa entre párrafos (ms)",
                    )
                    normalizar = gr.Checkbox(
                        value=True,
                        label="Normalizar volumen (ganancia lineal, preserva timbre)",
                    )
                    objetivo_lufs = gr.Slider(
                        -24.0,
                        -12.0,
                        value=-16.0,
                        step=0.5,
                        label="Sonoridad objetivo (LUFS)",
                    )

        audio_salida = gr.Audio(label="Voz generada", type="filepath")
        with gr.Row():
            descargar_wav = gr.File(label="Descargar WAV")
            descargar_mp3 = gr.File(label="Descargar MP3")
        estadisticas = gr.Markdown()

        with gr.Accordion("Recuperación de trabajos interrumpidos", open=False):
            with gr.Row():
                trabajos_recuperables = gr.Dropdown(
                    choices=initial_choices,
                    value=initial_choice_val,
                    label="Trabajos pendientes / interrumpidos (Local y Drive)",
                )
            with gr.Row():
                btn_actualizar_trabajos = gr.Button("Actualizar lista")
                btn_reanudar = gr.Button("Reanudar trabajo seleccionado", variant="secondary")

        with gr.Accordion("Historial de benchmarks (RTF y VRAM)", open=False):
            tabla_benchmarks = gr.Markdown(value=initial_benchmarks)
            btn_actualizar_benchmarks = gr.Button("Actualizar benchmarks")

        perfil.change(
            cambiar_perfil,
            inputs=perfil,
            outputs=[pasos, guidance, velocidad],
        )
        archivo_import.change(
            _on_import_file,
            inputs=archivo_import,
            outputs=[texto, estado_import, source_name_state, source_format_state],
            api_name=False,
        )
        generar.click(
            _generar_voz,
            inputs=[
                texto,
                perfil,
                pasos,
                guidance,
                velocidad,
                semilla,
                max_chars,
                pausa_frases_ms,
                pausa_parrafos_ms,
                normalizar,
                objetivo_lufs,
                source_name_state,
                source_format_state,
            ],
            outputs=[
                audio_salida,
                descargar_wav,
                descargar_mp3,
                estadisticas,
                trabajos_recuperables,
                tabla_benchmarks,
            ],
            concurrency_id="omnivoice",
            concurrency_limit=1,
            api_name=False,
        )
        btn_actualizar_trabajos.click(
            _refresh_recovery,
            outputs=trabajos_recuperables,
            api_name=False,
        )
        btn_reanudar.click(
            _reanudar_trabajo,
            inputs=[trabajos_recuperables],
            outputs=[
                audio_salida,
                descargar_wav,
                descargar_mp3,
                estadisticas,
                trabajos_recuperables,
                tabla_benchmarks,
            ],
            concurrency_id="omnivoice",
            concurrency_limit=1,
            api_name=False,
        )
        btn_actualizar_benchmarks.click(
            _refresh_benchmarks,
            outputs=tabla_benchmarks,
            api_name=False,
        )

    app.queue(default_concurrency_limit=1)
    return app


def launch_studio(
    app: Any,
    *,
    base_dir: Path | str,
    password: Optional[str] = None,
    username: str = "vozora",
    share: bool = True,
    min_password_length: int = 12,
) -> Any:
    """Lanza la interfaz Gradio con las mismas medidas de seguridad que V1.0."""
    clave = password if password is not None else getpass(
        f"Elige una contraseña privada (mínimo {min_password_length} caracteres): "
    )
    if len(clave) < min_password_length:
        raise ValueError(
            f"Utiliza una contraseña de al menos {min_password_length} caracteres."
        )
    print(f"Usuario: {username}. Usa la contraseña que acabas de introducir.")
    return app.launch(
        share=share,
        auth=(username, clave),
        debug=False,
        blocked_paths=[str(Path(base_dir))],
    )
