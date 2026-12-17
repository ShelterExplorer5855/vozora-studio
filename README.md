# Vozora Studio

Estudio de síntesis vocal de textos largos con OmniVoice, Gradio y FFmpeg. Importa TXT, Markdown y SRT, ajusta pausas y volumen, y exporta WAV y MP3. Los trabajos guardan puntos de recuperación en Drive y registran RTF y VRAM.

## Usar en Google Colab

1. Abre `Vozora_Studio.ipynb` en Colab y selecciona un entorno con GPU CUDA.
2. En tu Drive, crea `VozoraStudio/vozora_workspace`. Añade dos grabaciones que tengas permiso para usar y crea `perfiles.json` en la misma carpeta.
3. Ejecuta las celdas 1 a 5. Cuando se solicite el repositorio, pega la URL HTTPS de esta página. Introduce una contraseña privada para Gradio.
4. Para validar en una GPU real, ejecuta 1 a 4 y después 6. La validación crea su reporte dentro de `produccion/validacion_v1_1` en tu Drive.

Formato de `perfiles.json` con rutas relativas a la carpeta:

```json
{
  "lectura": {
    "ref_audio": "lectura.wav",
    "ref_text": "Sustituye esto por la transcripción exacta de lectura.wav."
  },
  "narracion": {
    "ref_audio": "narracion.wav",
    "ref_text": "Sustituye esto por la transcripción exacta de narracion.wav."
  }
}
```

Los perfiles, audios, transcripciones, trabajos y credenciales pertenecen a tu entorno privado. Los ejemplos de pruebas generan sus datos localmente.

## Pruebas en CPU

Con Python 3.10 o posterior y FFmpeg en el PATH:

```bash
python -m pip install -e .
python -m unittest discover -v
```

Las pruebas usan un doble de OmniVoice. La celda 6 mide rendimiento y VRAM en el entorno CUDA. La importación SRT extrae el guion y agrupa párrafos según pausas. La duración final de la narración puede diferir de los tiempos de los subtítulos.
