"""Datos del laboratorio (I1): canciones sintéticas, lectura de audio y descarga.

Los audios nunca van a git: se guardan en ``destino`` (carpeta ``data/``,
ignorada por git; en Docker es un volumen).

Lectura de audio: WAV con la biblioteca estándar (``wave``); cualquier otro
formato (MP3, ...) con ``ffmpeg``/``ffprobe`` como programa externo, solo para
decodificar (declarar en el informe).
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import urllib.request
import wave
import zipfile
from pathlib import Path

import numpy as np

FMA_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
FS_CANCIONES = 44100          # solo se aceptan clips a esta frecuencia
SEMILLA_LISTA = 13318         # fija el orden (y por tanto la lista) de canciones
_EXT_AUDIO = (".mp3", ".wav")


# ---------------------------------------------------------------- sintética
def cancion_sintetica(duracion, fs, semilla):
    """Melodía sintética reproducible.

    Secuencia de notas (0,2-0,5 s) de una escala pentatónica entre 220 y
    ~880 Hz, cada una con 3 armónicos y envolvente ataque/decaimiento. Dos
    semillas distintas dan canciones distintas.

    Retorna ``x`` float64 de forma ``(n,)``, ``n = round(duracion*fs)``, con
    pico máximo 0,9 (dentro de [-1, 1]).
    """
    n = int(np.floor(duracion * fs + 0.5))
    rng = np.random.default_rng(semilla)
    escala = 220.0 * 2 ** (np.array([0, 2, 4, 7, 9, 12, 14, 16]) / 12)
    x = np.zeros(n)
    i = 0
    while i < n:
        largo = min(int(rng.uniform(0.2, 0.5) * fs), n - i)
        if largo < 2:
            break
        f0 = rng.choice(escala)
        t = np.arange(largo) / fs
        nota = np.zeros(largo)
        for k, amp in enumerate((1.0, 0.5, 0.25), start=1):
            if k * f0 < 0.45 * fs:  # sin armónicos cerca de Nyquist
                nota += amp * np.sin(2 * np.pi * k * f0 * t)
        env = np.minimum(1.0, t / 0.01) * np.exp(-3.0 * t / (largo / fs))
        x[i:i + largo] = nota * env
        i += largo
    pico = np.max(np.abs(x)) if n else 0.0
    return 0.9 * x / pico if pico > 0 else x


# ----------------------------------------------------------------- lectura
def guardar_wav(ruta, x, fs):
    """Escribe ``x`` (float en [-1,1], ``(n,)`` o ``(n, canales)``) como WAV int16."""
    x = np.asarray(x, dtype=np.float64)
    canales = 1 if x.ndim == 1 else x.shape[1]
    pcm = np.round(np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(canales)
        w.setsampwidth(2)
        w.setframerate(int(fs))
        w.writeframes(pcm.tobytes())


def _wav_a_float(ruta):
    with wave.open(str(ruta), "rb") as w:
        canales, ancho, fs, nframes = (
            w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        datos = w.readframes(nframes)
    if ancho == 1:
        x = (np.frombuffer(datos, np.uint8).astype(np.float64) - 128.0) / 128.0
    elif ancho == 2:
        x = np.frombuffer(datos, "<i2").astype(np.float64) / 32768.0
    elif ancho == 3:
        b = np.frombuffer(datos, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float64) / 8388608.0
    elif ancho == 4:
        x = np.frombuffer(datos, "<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"WAV de {ancho} bytes por muestra no soportado")
    return x.reshape(-1, canales), fs


def _info_ffprobe(ruta):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels", "-of", "json", str(ruta)],
        check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["sample_rate"]), int(s["channels"])


def _info_audio(ruta):
    """(fs, canales) leyendo solo el encabezado."""
    if Path(ruta).suffix.lower() == ".wav":
        try:
            with wave.open(str(ruta), "rb") as w:
                return w.getframerate(), w.getnchannels()
        except wave.Error:
            pass
    return _info_ffprobe(ruta)


def _decodificar_ffmpeg(ruta):
    fs, canales = _info_ffprobe(ruta)
    crudo = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(ruta), "-f", "f32le",
         "-acodec", "pcm_f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(crudo, "<f4").astype(np.float64).reshape(-1, canales), fs


def cargar_audio(ruta):
    """Lee un archivo de audio.

    Retorna ``(x, fs)``: ``x`` float64 en [-1, 1], forma ``(n,)`` si es mono o
    ``(n, canales)`` si tiene varios canales; ``fs`` en Hz (la del archivo,
    sin remuestrear).
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(ruta)
    x = None
    if ruta.suffix.lower() == ".wav":
        try:
            x, fs = _wav_a_float(ruta)
        except wave.Error:  # p. ej. WAV float: lo decodifica ffmpeg
            x = None
    if x is None:
        x, fs = _decodificar_ffmpeg(ruta)
    x = np.clip(x, -1.0, 1.0)
    return (x[:, 0].copy() if x.shape[1] == 1 else x), fs


# ---------------------------------------------------------------- descarga
def _descargar(url, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    parcial = ruta.with_suffix(ruta.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(parcial, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    parcial.replace(ruta)


def descargar_canciones(destino, n, url=FMA_URL, sinteticas=False):
    """Deja ``n`` canciones de 44,1 kHz en ``destino/canciones`` y devuelve sus rutas.

    Lista fija y reproducible: los clips del zip se ordenan por nombre, se
    barajan con ``SEMILLA_LISTA`` y se recorren en ese orden descartando los que
    no estén a 44,1 kHz. Por eso la lista de ``n`` es prefijo de la de ``m > n``.

    * El zip (FMA small, ~7,2 GiB) se descarga **una sola vez** a
      ``destino/_cache``; reintentar reutiliza lo ya descargado/extraído.
    * ``manifiesto.json`` registra la lista elegida.
    * ``sinteticas=True`` no descarga nada: genera ``n`` WAV con
      ``cancion_sintetica`` (30 s, 44,1 kHz). Útil para pruebas y demos sin red.
    """
    destino = Path(destino)
    carpeta = destino / "canciones"
    carpeta.mkdir(parents=True, exist_ok=True)
    manifiesto = carpeta / "manifiesto.json"

    if sinteticas:
        rutas = []
        for i in range(n):
            r = carpeta / f"sintetica_{i:03d}.wav"
            if not r.exists():
                guardar_wav(r, cancion_sintetica(30.0, FS_CANCIONES, semilla=i),
                            FS_CANCIONES)
            rutas.append(r)
        return rutas

    previas = []
    if manifiesto.exists():
        previas = [carpeta / nombre for nombre in json.loads(manifiesto.read_text())]
        previas = [r for r in previas if r.exists()]
        if len(previas) >= n:
            return previas[:n]

    cache = destino / "_cache" / Path(url).name
    if not cache.exists():
        _descargar(url, cache)

    with zipfile.ZipFile(cache) as z:
        candidatos = sorted(
            m for m in z.namelist() if m.lower().endswith(_EXT_AUDIO))
        random.Random(SEMILLA_LISTA).shuffle(candidatos)
        rutas = []
        for miembro in candidatos:
            if len(rutas) == n:
                break
            r = carpeta / Path(miembro).name
            if not r.exists():
                with z.open(miembro) as src, open(r, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            try:
                ok = _info_audio(r)[0] == FS_CANCIONES
            except Exception:
                ok = False
            if ok:
                rutas.append(r)
            else:
                r.unlink(missing_ok=True)
    if len(rutas) < n:
        raise RuntimeError(
            f"Solo hay {len(rutas)} clips a {FS_CANCIONES} Hz; se pidieron {n}")
    manifiesto.write_text(json.dumps([r.name for r in rutas], indent=1))
    return rutas
