"""Pruebas de preservación de las cinco configuraciones vocales optimizadas."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vozora_studio.presets import (
    OPTIMIZED_PRESETS,
    PRESETS,
    get_preset,
    get_preset_parameters,
    list_preset_names,
    load_voice_profiles,
)


class TestPresets(unittest.TestCase):
    def test_five_v1_presets_preserved_exactly(self) -> None:
        expected = {
            "Lectura — Natural": ("lectura", 32, 2.0, 0.90),
            "Lectura — Expresivo": ("lectura", 32, 3.0, 0.95),
            "Lectura — Refinado": ("lectura", 64, 2.0, 0.95),
            "Narración — Natural": ("narracion", 32, 2.0, 0.90),
            "Narración — Refinado": ("narracion", 64, 3.0, 0.95),
        }
        self.assertEqual(len(OPTIMIZED_PRESETS), 5)
        self.assertEqual(PRESETS, expected)
        self.assertEqual(list_preset_names(), list(expected.keys()))

        for name, (voice_key, steps, guidance, speed) in expected.items():
            preset = get_preset(name)
            self.assertEqual(preset.voice_key, voice_key)
            self.assertEqual(preset.num_steps, steps)
            self.assertEqual(preset.guidance_scale, guidance)
            self.assertEqual(preset.speed, speed)
            self.assertEqual(get_preset_parameters(name), (steps, guidance, speed))

    def test_unknown_preset_raises(self) -> None:
        with self.assertRaises(KeyError):
            get_preset("Perfil Inexistente")

    def test_load_voice_profiles_read_only_and_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            refs = base / "refs"
            refs.mkdir()
            creator_wav = refs / "creator.wav"
            narrator_wav = refs / "narrator.wav"
            creator_wav.write_bytes(b"RIFF-fake-creator-audio")
            narrator_wav.write_bytes(b"RIFF-fake-narrator-audio")

            before_hash = hashlib.sha256(creator_wav.read_bytes()).hexdigest()

            perfiles = {
                "lectura": {
                    "ref_audio": "refs/creator.wav",
                    "ref_text": "Hola, soy Lectura.",
                },
                "narracion": {
                    "ref_audio": "refs/narrator.wav",
                    "ref_text": "Bienvenidos a la narración.",
                },
            }
            (base / "perfiles.json").write_text(json.dumps(perfiles), encoding="utf-8")

            loaded = load_voice_profiles(base)
            self.assertEqual(Path(loaded["lectura"]["ref_audio"]), creator_wav.resolve())
            self.assertEqual(Path(loaded["narracion"]["ref_audio"]), narrator_wav.resolve())
            # Grabación original intacta.
            self.assertEqual(hashlib.sha256(creator_wav.read_bytes()).hexdigest(), before_hash)

            # Intento de path traversal debe fallar.
            perfiles["lectura"]["ref_audio"] = "../outside.wav"
            (base / "perfiles.json").write_text(json.dumps(perfiles), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_voice_profiles(base)


if __name__ == "__main__":
    unittest.main()
