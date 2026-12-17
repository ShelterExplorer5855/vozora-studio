"""Pruebas de segmentación inteligente para textos cortos y largos."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vozora_studio.segmentation import SegmentationConfig, segment_text, split_into_sentences


class TestSegmentation(unittest.TestCase):
    def test_abbreviations_and_decimals_not_split(self) -> None:
        paragraph = (
            "El Dr. García explicó que la versión 1.1 alcanza un RTF de 0.361 en GPU. "
            "La Sra. López añadió datos, etc. sin cortar la frase! ¿Funciona bien?"
        )
        sentences = split_into_sentences(paragraph)
        self.assertEqual(len(sentences), 3)
        self.assertIn("Dr. García", sentences[0])
        self.assertIn("0.361", sentences[0])
        self.assertIn("Sra. López", sentences[1])
        self.assertEqual(sentences[2], "¿Funciona bien?")

    def test_long_form_over_6000_chars_respects_max_chars_and_pauses(self) -> None:
        sentence = (
            "Esta es una oración completa de prueba diseñada para verificar la segmentación "
            "inteligente en narraciones largas con identidad vocal constante."
        )
        para = " ".join([sentence] * 8)
        long_text = "\n\n".join([para] * 7)  # > 7500 caracteres
        self.assertGreater(len(long_text), 6000)

        cfg = SegmentationConfig(
            max_chars=320,
            min_chars=60,
            sentence_pause_ms=300,
            paragraph_pause_ms=900,
        )
        segments = segment_text(long_text, cfg)
        self.assertGreater(len(segments), 15)

        for idx, seg in enumerate(segments):
            self.assertEqual(seg.index, idx)
            self.assertLessEqual(len(seg.text), cfg.max_chars)
            if idx == len(segments) - 1:
                self.assertEqual(seg.pause_after_ms, 0)
            elif seg.is_paragraph_end:
                self.assertEqual(seg.pause_after_ms, 900)
            else:
                self.assertEqual(seg.pause_after_ms, 300)

    def test_clause_splitting_for_oversized_sentence(self) -> None:
        oversized = (
            "Cuando preparamos un documental técnico sobre síntesis neuronal, "
            "necesitamos dividir las cláusulas muy extensas con cuidado; "
            "así evitamos cortes abruptos en mitad de una palabra, "
            "preservando la naturalidad respiratoria del locutor en todo momento."
        )
        cfg = SegmentationConfig(max_chars=90, min_chars=20)
        segments = segment_text(oversized, cfg)
        self.assertGreaterEqual(len(segments), 3)
        for seg in segments:
            self.assertLessEqual(len(seg.text), 90)
        # Ninguna palabra truncada.
        reconstructed = " ".join(seg.text for seg in segments)
        self.assertEqual(reconstructed, oversized)

    def test_quoted_sentences_and_empty_text(self) -> None:
        self.assertEqual(segment_text("   \n\n  "), [])
        text = 'Él dijo: "Esto funciona muy bien." Luego continuó con calma.'
        sentences = split_into_sentences(text)
        self.assertEqual(len(sentences), 2)
        self.assertEqual(sentences[0], 'Él dijo: "Esto funciona muy bien."')
        self.assertEqual(sentences[1], "Luego continuó con calma.")


if __name__ == "__main__":
    unittest.main()
