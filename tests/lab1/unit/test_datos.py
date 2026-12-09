import shutil
import subprocess
import wave
import zipfile

import numpy as np
import pytest

from psi_lab.lab1 import datos
from psi_lab.lab1.datos import (cancion_sintetica, cargar_audio,
                                descargar_canciones, guardar_wav)

hay_ffmpeg = shutil.which("ffmpeg") and shutil.which("ffprobe")


# ------------------------------------------------------------ cancion_sintetica
def test_cancion_sintetica_forma_rango_y_tipo():
    x = cancion_sintetica(3.0, 11025, semilla=1)
    assert x.shape == (round(3.0 * 11025),) and x.dtype == np.float64
    assert np.max(np.abs(x)) == pytest.approx(0.9)


def test_cancion_sintetica_reproducible_y_distinta_por_semilla():
    a = cancion_sintetica(2.0, 8000, 5)
    assert np.array_equal(a, cancion_sintetica(2.0, 8000, 5))
    assert not np.allclose(a, cancion_sintetica(2.0, 8000, 6))


def test_cancion_sintetica_energia_bajo_nyquist():
    fs = 11025
    x = cancion_sintetica(4.0, fs, 0)
    amp = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    assert f[np.argmax(amp)] < 0.45 * fs
    assert amp[f > 0.45 * fs].sum() < 1e-3 * amp.sum()


def test_fixture_cancion_sintetica_coincide_con_datos(cancion_sintetica):
    assert np.array_equal(cancion_sintetica(1.0, 11025, 3),
                          datos.cancion_sintetica(1.0, 11025, 3))


# --------------------------------------------------------------- cargar_audio
def test_cargar_audio_wav_mono_ida_y_vuelta(tmp_path, tono):
    x = 0.5 * tono(440, 22050, 0.5)
    guardar_wav(tmp_path / "a.wav", x, 22050)
    y, fs = cargar_audio(tmp_path / "a.wav")
    assert fs == 22050 and y.shape == x.shape and y.dtype == np.float64
    assert np.max(np.abs(y - x)) < 1e-4  # ~3 LSB de int16
    assert np.all(np.abs(y) <= 1)


def test_cargar_audio_wav_estereo_forma_n_canales(tmp_path, tono):
    x = np.stack([tono(300, 8000, 0.2), 0.5 * tono(500, 8000, 0.2)], axis=1)
    guardar_wav(tmp_path / "e.wav", x, 8000)
    y, fs = cargar_audio(tmp_path / "e.wav")
    assert y.shape == x.shape and fs == 8000
    assert np.max(np.abs(y - x)) < 1e-4  # ~3 LSB de int16


def test_cargar_audio_wav_24_bits(tmp_path):
    v = np.array([0, 1, -1, 4194304, -4194304, 8388607, -8388608], dtype=np.int32)
    b = np.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], axis=1).astype(np.uint8)
    with wave.open(str(tmp_path / "x.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(8000)
        w.writeframes(b.tobytes())
    y, fs = cargar_audio(tmp_path / "x.wav")
    assert np.allclose(y, v / 8388608.0) and fs == 8000


def test_cargar_audio_archivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_audio(tmp_path / "no_existe.wav")


@pytest.mark.skipif(not hay_ffmpeg, reason="ffmpeg no instalado")
def test_cargar_audio_mp3_via_ffmpeg(tmp_path, tono):
    guardar_wav(tmp_path / "t.wav", 0.5 * tono(1000, 44100, 1.0), 44100)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_path / "t.wav"),
                        str(tmp_path / "t.mp3")], capture_output=True)
    if r.returncode:
        pytest.skip("ffmpeg sin codificador mp3")
    y, fs = cargar_audio(tmp_path / "t.mp3")
    assert fs == 44100 and y.ndim == 1 and abs(len(y) - 44100) < 4000
    assert np.max(np.abs(y)) <= 1
    f = np.fft.rfftfreq(len(y), 1 / fs)[np.argmax(np.abs(np.fft.rfft(y)))]
    assert f == pytest.approx(1000, abs=2)


# ----------------------------------------------------------------- descargas
@pytest.fixture
def zip_falso(tmp_path):
    """Zip local con 8 WAV a 44,1 kHz y 2 a 8 kHz (a excluir)."""
    z = tmp_path / "fake_fma.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for i in range(10):
            fs = 8000 if i in (2, 7) else 44100
            p = tmp_path / f"{i:06d}.wav"
            guardar_wav(p, cancion_sintetica(0.5, fs, i), fs)
            zf.write(p, f"fake/{i:03d}/{i:06d}.wav")
    return z.as_uri()


def test_descargar_excluye_fs_distinta_y_es_prefijo_estable(tmp_path, zip_falso):
    d = tmp_path / "data"
    r3 = descargar_canciones(d, 3, url=zip_falso)
    assert len(r3) == 3
    assert all(datos._info_audio(r)[0] == 44100 for r in r3)
    r8 = descargar_canciones(tmp_path / "otra", 8, url=zip_falso)
    assert [r.name for r in r8[:3]] == [r.name for r in r3]  # lista fija
    assert {r.name for r in r8}.isdisjoint({"000002.wav", "000007.wav"})


def test_descargar_usa_cache_y_no_redescarga(tmp_path, zip_falso, monkeypatch):
    d = tmp_path / "data"
    descargar_canciones(d, 3, url=zip_falso)
    monkeypatch.setattr(datos, "_descargar",
                        lambda *a, **k: pytest.fail("no debe volver a descargar"))
    assert len(descargar_canciones(d, 3, url=zip_falso)) == 3
    assert len(descargar_canciones(d, 2, url=zip_falso)) == 2


def test_descargar_falla_si_no_hay_suficientes(tmp_path, zip_falso):
    with pytest.raises(RuntimeError):
        descargar_canciones(tmp_path / "data", 9, url=zip_falso)  # solo hay 8 válidas


def test_descargar_sinteticas_sin_red(tmp_path):
    r = descargar_canciones(tmp_path, 2, sinteticas=True)
    assert len(r) == 2
    x, fs = cargar_audio(r[0])
    assert fs == 44100 and len(x) == 30 * 44100
