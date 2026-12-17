"""Configuraciones vocales optimizadas preservadas de Vozora Studio V1.0."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Tuple


@dataclass(frozen=True)
class VoicePreset:
    """Configuración inmutable de hiperparámetros para un perfil vocal."""

    name: str
    voice_key: str
    num_steps: int
    guidance_scale: float
    speed: float

    def to_legacy_tuple(self) -> Tuple[str, int, float, float]:
        """Devuelve la tupla compatible con V1.0: (voice_key, pasos, guidance, velocidad)."""
        return (self.voice_key, self.num_steps, self.guidance_scale, self.speed)

    def to_slider_tuple(self) -> Tuple[int, float, float]:
        """Devuelve (pasos, guidance, velocidad) para actualizar sliders de Gradio."""
        return (self.num_steps, self.guidance_scale, self.speed)


# Cinco configuraciones vocales optimizadas — preservadas exactamente desde V1.0.0.
OPTIMIZED_PRESETS: Tuple[VoicePreset, ...] = (
    VoicePreset(
        name="Lectura — Natural",
        voice_key="lectura",
        num_steps=32,
        guidance_scale=2.0,
        speed=0.90,
    ),
    VoicePreset(
        name="Lectura — Expresivo",
        voice_key="lectura",
        num_steps=32,
        guidance_scale=3.0,
        speed=0.95,
    ),
    VoicePreset(
        name="Lectura — Refinado",
        voice_key="lectura",
        num_steps=64,
        guidance_scale=2.0,
        speed=0.95,
    ),
    VoicePreset(
        name="Narración — Natural",
        voice_key="narracion",
        num_steps=32,
        guidance_scale=2.0,
        speed=0.90,
    ),
    VoicePreset(
        name="Narración — Refinado",
        voice_key="narracion",
        num_steps=64,
        guidance_scale=3.0,
        speed=0.95,
    ),
)

DEFAULT_PRESET_NAME: str = OPTIMIZED_PRESETS[0].name
REQUIRED_VOICE_KEYS: Tuple[str, ...] = ("lectura", "narracion")

# Mapa legacy compatible con la interfaz y cuaderno V1.0.
PRESETS: Dict[str, Tuple[str, int, float, float]] = {
    preset.name: preset.to_legacy_tuple() for preset in OPTIMIZED_PRESETS
}

_PRESETS_BY_NAME: Dict[str, VoicePreset] = {
    preset.name: preset for preset in OPTIMIZED_PRESETS
}


def list_preset_names() -> List[str]:
    """Retorna los nombres de los cinco perfiles optimizados en su orden canónico."""
    return [preset.name for preset in OPTIMIZED_PRESETS]


def get_preset(name: str) -> VoicePreset:
    """Obtiene un perfil optimizado por nombre."""
    if name not in _PRESETS_BY_NAME:
        disponibles = ", ".join(list_preset_names())
        raise KeyError(f"Perfil vocal desconocido: '{name}'. Disponibles: {disponibles}")
    return _PRESETS_BY_NAME[name]


def get_preset_parameters(name: str) -> Tuple[int, float, float]:
    """Compatibilidad directa con cambiar_perfil(nombre) de V1.0."""
    return get_preset(name).to_slider_tuple()


def load_voice_profiles(
    base_dir: Path | str,
    profiles_filename: str = "perfiles.json",
    required_voices: Tuple[str, ...] = REQUIRED_VOICE_KEYS,
) -> Dict[str, Dict[str, str]]:
    """Carga y valida perfiles.json sin modificar ningún archivo de referencia.

    Verifica que las rutas de audio de referencia existan y permanezcan dentro de
    ``base_dir`` para evitar recorridos de ruta inseguros.
    """
    base_path = Path(base_dir).resolve()
    profiles_path = base_path / profiles_filename
    if not profiles_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo de perfiles vocales: {profiles_path}"
        )

    with profiles_path.open("r", encoding="utf-8") as fh:
        raw_profiles = json.load(fh)

    if not isinstance(raw_profiles, Mapping):
        raise ValueError("El archivo perfiles.json debe contener un objeto JSON.")

    validated: Dict[str, Dict[str, str]] = {}
    for voice_key in required_voices:
        if voice_key not in raw_profiles:
            raise KeyError(
                f"Falta la configuración de referencia '{voice_key}' en {profiles_path}"
            )
        entry = raw_profiles[voice_key]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Configuración inválida para '{voice_key}'.")

        ref_audio_rel = entry.get("ref_audio")
        ref_text = entry.get("ref_text")
        if not ref_audio_rel or not isinstance(ref_audio_rel, str):
            raise ValueError(f"Falta 'ref_audio' válido para '{voice_key}'.")
        if not ref_text or not isinstance(ref_text, str):
            raise ValueError(f"Falta 'ref_text' válido para '{voice_key}'.")

        ref_audio_path = (base_path / ref_audio_rel).resolve()
        if not ref_audio_path.is_relative_to(base_path):
            raise ValueError(
                f"Ruta de referencia fuera del directorio base para '{voice_key}': {ref_audio_rel}"
            )
        if not ref_audio_path.is_file():
            raise FileNotFoundError(
                f"Falta el archivo de audio de referencia para '{voice_key}': {ref_audio_path}"
            )

        validated[voice_key] = {
            "ref_audio": str(ref_audio_path),
            "ref_text": ref_text,
        }

    return validated
