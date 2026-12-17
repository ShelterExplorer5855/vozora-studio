"""Motor modular OmniVoice con conservación de identidad vocal y telemetría VRAM/RTF."""

from __future__ import annotations

import array
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence

from .presets import REQUIRED_VOICE_KEYS, load_voice_profiles

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - entorno sin numpy
    np = None  # type: ignore

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - entorno sin torch
    torch = None  # type: ignore


MAX_SEED_EXCLUSIVE = 2**32


class OmniVoiceBackend(Protocol):
    """Protocolo mínimo que cumple el modelo k2-fsa/OmniVoice (o un doble de pruebas)."""

    sampling_rate: int

    def create_voice_clone_prompt(self, ref_audio: str, ref_text: str) -> Any:
        ...

    def generate(
        self,
        text: str,
        voice_clone_prompt: Any,
        num_step: int,
        guidance_scale: float,
        speed: float,
    ) -> Sequence[Any]:
        ...


@dataclass(frozen=True)
class VoiceReferenceSpec:
    """Especificación de solo lectura de una referencia vocal."""

    voice_key: str
    ref_audio_path: Path
    ref_text: str


@dataclass
class SegmentSynthesisResult:
    """Resultado de síntesis de un segmento individual."""

    audio: Any  # np.ndarray float32 1D cuando numpy está disponible, o array('f')
    sample_rate: int
    duration_s: float
    synthesis_s: float
    rtf: float
    vram_peak_gb: float
    seed_used: int
    voice_key: str
    cuda_used: bool


def validate_seed(seed: int) -> int:
    """Valida que la semilla esté en el rango entero [0, 2**32)."""
    parsed = int(seed)
    if not 0 <= parsed < MAX_SEED_EXCLUSIVE:
        raise ValueError(f"Semilla fuera de rango [0, {MAX_SEED_EXCLUSIVE - 1}]: {parsed}")
    return parsed


def derive_segment_seed(
    base_seed: int,
    segment_index: int,
    strategy: str = "constant",
) -> int:
    """Calcula la semilla determinista para un segmento.

    - ``constant`` (por defecto): mantiene exactamente la misma semilla base en cada
      segmento para maximizar la estabilidad tímbrica y prosódica junto al prompt cacheado.
    - ``incremental``: deriva ``(base_seed + segment_index) % 2**32``.
    """
    base = validate_seed(base_seed)
    if segment_index < 0:
        raise ValueError("segment_index debe ser >= 0.")
    if strategy == "constant":
        return base
    if strategy == "incremental":
        return (base + segment_index) % MAX_SEED_EXCLUSIVE
    raise ValueError(f"Estrategia de semilla no soportada: '{strategy}'")


def _seed_all_rngs(seed: int, use_cuda: bool) -> None:
    """Fija las semillas de Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if use_cuda and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _to_mono_float32(raw_audio: Any) -> Any:
    """Normaliza la salida del modelo a un vector 1D float32."""
    if torch is not None and isinstance(raw_audio, torch.Tensor):
        raw_audio = raw_audio.detach().cpu().numpy()

    if np is not None:
        arr = np.asarray(raw_audio, dtype=np.float32).squeeze()
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim > 1:
            # Si el modelo entrega varios canales (C, N) o (N, C), promediar a mono.
            if arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.mean(axis=-1)
        return np.ascontiguousarray(arr, dtype=np.float32)

    # Fallback sin numpy (pruebas CPU ligeras).
    if isinstance(raw_audio, array.array):
        return array.array("f", raw_audio)
    flat: list[float] = []
    for item in raw_audio:
        if isinstance(item, (list, tuple)):
            flat.extend(float(x) for x in item)
        else:
            flat.append(float(item))
    return array.array("f", flat)


class OmniVoiceEngine:
    """Encapsula carga del modelo OmniVoice, prompts vocales cacheados y síntesis."""

    def __init__(
        self,
        model: Optional[OmniVoiceBackend] = None,
        *,
        model_id: str = "k2-fsa/OmniVoice",
        device_map: str = "cuda",
        dtype_name: str = "float16",
        clear_cuda_cache_between_segments: bool = True,
        default_sample_rate: int = 24000,
    ) -> None:
        self.model: Optional[OmniVoiceBackend] = model
        self.model_id = model_id
        self.device_map = device_map
        self.dtype_name = dtype_name
        self.clear_cuda_cache_between_segments = clear_cuda_cache_between_segments
        self.default_sample_rate = default_sample_rate
        self._voice_prompts: Dict[str, Any] = {}
        self._voice_specs: Dict[str, VoiceReferenceSpec] = {}

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def cuda_available(self) -> bool:
        return bool(torch is not None and torch.cuda.is_available())

    @property
    def device_name(self) -> str:
        if self.cuda_available and self.device_map != "cpu":
            return str(torch.cuda.get_device_name(0))
        return "CPU (sin aceleración CUDA)"

    @property
    def sample_rate(self) -> int:
        if self.model is None:
            return self.default_sample_rate
        return int(getattr(self.model, "sampling_rate", self.default_sample_rate))

    @property
    def loaded_voice_keys(self) -> tuple[str, ...]:
        return tuple(self._voice_prompts.keys())

    @staticmethod
    def verify_runtime_environment(require_cuda: bool = True, require_ffmpeg: bool = True) -> Dict[str, Any]:
        """Comprueba prerrequisitos del entorno principal (Google Colab GPU + FFmpeg)."""
        ffmpeg_path = shutil.which("ffmpeg")
        if require_ffmpeg and not ffmpeg_path:
            raise RuntimeError("FFmpeg no está disponible en este entorno.")

        has_torch = torch is not None
        has_cuda = bool(has_torch and torch.cuda.is_available())
        if require_cuda and not has_cuda:
            raise RuntimeError(
                "No se detectó GPU CUDA. Activa un entorno GPU en Google Colab "
                "(macOS Intel / CPU local no está soportado en V1.1)."
            )

        return {
            "torch_installed": has_torch,
            "cuda_available": has_cuda,
            "gpu_name": torch.cuda.get_device_name(0) if has_cuda else None,
            "ffmpeg_path": ffmpeg_path,
        }

    def load_model(self, require_cuda: bool = True) -> OmniVoiceBackend:
        """Carga el modelo preentrenado k2-fsa/OmniVoice en GPU CUDA."""
        self.verify_runtime_environment(require_cuda=require_cuda, require_ffmpeg=False)
        if torch is None:
            raise ImportError("PyTorch es obligatorio para cargar OmniVoice.")

        try:
            from omnivoice import OmniVoice  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "El paquete 'omnivoice' no está instalado. En Google Colab ejecuta: "
                "pip install -q git+https://github.com/k2-fsa/OmniVoice.git"
            ) from exc

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if self.dtype_name not in dtype_map:
            raise ValueError(f"dtype no soportado: {self.dtype_name}")

        self.model = OmniVoice.from_pretrained(
            self.model_id,
            device_map=self.device_map,
            dtype=dtype_map[self.dtype_name],
        )
        return self.model

    def prepare_voice_prompts(
        self,
        base_dir: Path | str,
        profiles_filename: str = "perfiles.json",
        required_voices: tuple[str, ...] = REQUIRED_VOICE_KEYS,
    ) -> Dict[str, VoiceReferenceSpec]:
        """Precalcula y cachea los prompts de clonación vocal desde archivos de solo lectura.

        Nunca modifica ni sobrescribe las grabaciones originales.
        """
        if self.model is None:
            raise RuntimeError("Debes cargar el modelo antes de preparar prompts vocales.")

        profiles = load_voice_profiles(
            base_dir=base_dir,
            profiles_filename=profiles_filename,
            required_voices=required_voices,
        )
        for voice_key, cfg in profiles.items():
            ref_path = Path(cfg["ref_audio"])
            prompt = self.model.create_voice_clone_prompt(
                ref_audio=str(ref_path),
                ref_text=cfg["ref_text"],
            )
            self._voice_prompts[voice_key] = prompt
            self._voice_specs[voice_key] = VoiceReferenceSpec(
                voice_key=voice_key,
                ref_audio_path=ref_path,
                ref_text=cfg["ref_text"],
            )
        return dict(self._voice_specs)

    def register_voice_prompt(
        self,
        voice_key: str,
        prompt: Any,
        ref_audio_path: Optional[Path | str] = None,
        ref_text: str = "",
    ) -> None:
        """Registra manualmente un prompt vocal cacheado (útil para inyección o pruebas)."""
        self._voice_prompts[voice_key] = prompt
        if ref_audio_path is not None:
            self._voice_specs[voice_key] = VoiceReferenceSpec(
                voice_key=voice_key,
                ref_audio_path=Path(ref_audio_path),
                ref_text=ref_text,
            )

    def get_voice_prompt(self, voice_key: str) -> Any:
        """Devuelve el prompt cacheado para asegurar identidad vocal constante entre segmentos."""
        if voice_key not in self._voice_prompts:
            disponibles = ", ".join(sorted(self._voice_prompts)) or "(ninguno)"
            raise KeyError(
                f"No hay prompt vocal preparado para '{voice_key}'. Cargados: {disponibles}"
            )
        return self._voice_prompts[voice_key]

    def synthesize_segment(
        self,
        text: str,
        voice_key: str,
        *,
        num_steps: int,
        guidance_scale: float,
        speed: float,
        seed: int,
        segment_index: int = 0,
        seed_strategy: str = "constant",
    ) -> SegmentSynthesisResult:
        """Sintetiza un segmento preservando el prompt vocal cacheado y midiendo RTF/VRAM."""
        if self.model is None:
            raise RuntimeError("El modelo OmniVoice no está cargado.")

        clean_text = text.strip()
        if not clean_text:
            raise ValueError("No se puede sintetizar un segmento vacío.")

        prompt = self.get_voice_prompt(voice_key)
        effective_seed = derive_segment_seed(seed, segment_index, strategy=seed_strategy)

        use_cuda = self.cuda_available and self.device_map != "cpu"
        _seed_all_rngs(effective_seed, use_cuda=use_cuda)

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        start = time.perf_counter()
        if torch is not None:
            with torch.inference_mode():
                audios = self.model.generate(
                    text=clean_text,
                    voice_clone_prompt=prompt,
                    num_step=int(num_steps),
                    guidance_scale=float(guidance_scale),
                    speed=float(speed),
                )
        else:
            audios = self.model.generate(
                text=clean_text,
                voice_clone_prompt=prompt,
                num_step=int(num_steps),
                guidance_scale=float(guidance_scale),
                speed=float(speed),
            )

        if use_cuda:
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - start, 1e-9)

        if not audios:
            raise RuntimeError("El modelo devolvió una lista de audio vacía.")

        audio_mono = _to_mono_float32(audios[0])
        sr = self.sample_rate
        sample_count = len(audio_mono)
        duration_s = sample_count / float(sr) if sr > 0 else 0.0
        if duration_s <= 0.0:
            raise RuntimeError("El modelo devolvió audio vacío.")

        vram_peak_gb = 0.0
        if use_cuda:
            vram_peak_gb = float(torch.cuda.max_memory_allocated()) / (1024**3)
            if self.clear_cuda_cache_between_segments:
                torch.cuda.empty_cache()

        return SegmentSynthesisResult(
            audio=audio_mono,
            sample_rate=sr,
            duration_s=duration_s,
            synthesis_s=elapsed,
            rtf=elapsed / duration_s,
            vram_peak_gb=vram_peak_gb,
            seed_used=effective_seed,
            voice_key=voice_key,
            cuda_used=use_cuda,
        )

    def get_loaded_voice_metadata(self) -> Mapping[str, Dict[str, str]]:
        """Retorna metadatos no sensibles de las voces cargadas (solo nombres/longitudes)."""
        return {
            key: {
                "voice_key": spec.voice_key,
                "ref_audio_name": spec.ref_audio_path.name,
                "ref_text_chars": str(len(spec.ref_text)),
            }
            for key, spec in self._voice_specs.items()
        }
