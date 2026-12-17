# Vozora Studio

Estudio de síntesis vocal de textos largos con OmniVoice, Gradio y FFmpeg. Importa TXT, Markdown y SRT, ajusta pausas y volumen, y exporta WAV y MP3. Los trabajos guardan puntos de recuperación en Colab o en Drive y registran RTF y VRAM.

## Usar en Google Colab

Abre [Vozora_Studio.ipynb en Colab](https://colab.research.google.com/github/ShelterExplorer5855/vozora-studio/blob/main/Vozora_Studio.ipynb) y selecciona un entorno con GPU CUDA.

- **Demo (por defecto)**. Deja activado `MODO_DEMO` en la celda 1. El cuaderno genera dos referencias en español con eSpeak. Drive no se monta y los audios, trabajos y reportes permanecen en el almacenamiento temporal de Colab. Descarga lo que quieras conservar antes de que termine la sesión.
- **Referencias propias con Drive**. Desactiva `MODO_DEMO`. Crea `VozoraStudio/vozora_workspace` en tu Drive y añade `perfiles.json` y dos grabaciones que tengas permiso para usar.

Ejecuta las celdas 1 a 5 para abrir Gradio con una contraseña privada. Para validar CUDA sin iniciar Gradio, ejecuta las celdas 1 a 4 y después la 6. El reporte aparece al final de la celda 6 y se guarda bajo `produccion/validacion_v1_1` en la carpeta de referencias del modo elegido.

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

## Benchmark en Tesla T4

La suite aprobó los cinco casos en Google Colab el 17 de diciembre de 2026 con CUDA, Python 3.13.18 y dos referencias sintéticas eSpeak. Se probó el commit público `6d1664a` con el almacenamiento temporal de Colab. La suite tomó 376,21 s y comprobó que ambos WAV de referencia quedaron intactos.

| Caso | RTF | VRAM pico (GiB) |
| --- | ---: | ---: |
| Síntesis corta | 0,2945 | 2,099 |
| Narración larga, 6.480 caracteres en 23 segmentos | 0,5734 | 2,299 |
| Importación y síntesis SRT | 0,4006 | 2,044 |
| Recuperación local, 2 de 4 segmentos recuperados | 0,4252 | 2,045 |

El RTF divide el tiempo de síntesis por la duración del audio. La VRAM refleja el pico de memoria asignada por PyTorch. La narración larga produjo 566,36 s de audio en 324,73 s de síntesis, equivalentes a 1,74× el tiempo real.

## Pruebas en CPU

Con Python 3.10 o posterior y FFmpeg en el PATH:

```bash
python -m pip install -e .
python -m unittest discover -v
```

Las pruebas usan un doble de OmniVoice. La celda 6 mide rendimiento y VRAM en el entorno CUDA. La importación SRT extrae el guion y agrupa párrafos según pausas. La duración final de la narración puede diferir de los tiempos de los subtítulos.
