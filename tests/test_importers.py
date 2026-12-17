"""Pruebas para importación de archivos TXT, Markdown y SRT."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vozora_studio.importers import import_document, parse_markdown, parse_srt, parse_txt


class TestImporters(unittest.TestCase):
    def test_parse_txt_preserves_paragraphs(self) -> None:
        raw = "Primera línea\nsegunda línea del mismo párrafo.\r\n\r\nSegundo párrafo limpio."
        doc = parse_txt(raw, source_name="guion.txt")
        self.assertEqual(doc.source_format, "txt")
        self.assertEqual(doc.paragraph_count, 2)
        self.assertEqual(
            doc.text,
            "Primera línea segunda línea del mismo párrafo.\n\nSegundo párrafo limpio.",
        )

    def test_parse_markdown_strips_syntax_and_keeps_narration(self) -> None:
        md = """---
title: Episodio 1
author: Ejemplo
---

# Introducción

Este es un **guion** con *énfasis*, `código` y un [enlace útil](https://example.com).

<!-- comentario oculto -->

![diagrama](img.png)

```python
print("no narrar código")
```

- Primer punto clave.
- Segundo punto clave.

> Una cita destacada.
"""
        doc = parse_markdown(md, source_name="episodio.md")
        self.assertEqual(doc.source_format, "markdown")
        self.assertIn("Introducción.", doc.text)
        self.assertIn("Este es un guion con énfasis, código y un enlace útil.", doc.text)
        self.assertIn("Primer punto clave.", doc.text)
        self.assertIn("Una cita destacada.", doc.text)
        self.assertNotIn("print(", doc.text)
        self.assertNotIn("comentario oculto", doc.text)
        self.assertNotIn("https://example.com", doc.text)
        self.assertNotIn("diagrama", doc.text)
        self.assertGreaterEqual(len(doc.warnings), 2)

    def test_parse_srt_cleans_tags_and_groups_paragraphs_by_gap(self) -> None:
        srt = """1
00:00:00,500 --> 00:00:02,000
<i>Hola a todos,</i>
bienvenidos al episodio.

2
00:00:02,200 --> 00:00:04,500
{\\an8}Hoy exploramos síntesis vocal.

3
00:00:07,000 --> 00:00:09,200
En este segundo bloque cambiamos de tema.
"""
        doc = parse_srt(srt, source_name="subtitulos.srt", paragraph_gap_s=1.5)
        self.assertEqual(doc.source_format, "srt")
        self.assertEqual(len(doc.srt_cues), 3)
        self.assertEqual(doc.paragraph_count, 2)
        paragraphs = doc.text.split("\n\n")
        self.assertEqual(len(paragraphs), 2)
        self.assertIn("Hola a todos, bienvenidos al episodio.", paragraphs[0])
        self.assertIn("Hoy exploramos síntesis vocal.", paragraphs[0])
        self.assertNotIn("<i>", paragraphs[0])
        self.assertNotIn("\\an8", paragraphs[0])
        self.assertEqual(paragraphs[1], "En este segundo bloque cambiamos de tema.")

    def test_import_document_dispatch_and_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            txt_file = root / "latin.txt"
            txt_file.write_bytes("Narración en español con acentúación.".encode("latin-1"))
            doc = import_document(txt_file)
            self.assertIn("Narración en español", doc.text)
            self.assertTrue(any("latin-1" in w for w in doc.warnings))

            bad_file = root / "doc.pdf"
            bad_file.write_bytes(b"%PDF-1.4")
            with self.assertRaises(ValueError):
                import_document(bad_file)


if __name__ == "__main__":
    unittest.main()
