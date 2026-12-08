"""Fixtures compartidas. Cada reemplazo lo escribe quien produce la pieza real.

Aquí: ``tono`` y ``cancion_sintetica``.
"""
import numpy as np
import pytest

from psi_lab.lab1 import datos


@pytest.fixture
def tono():
    """Fábrica de tonos: ``tono(f, fs, duracion, amplitud=1.0, fase=0.0)``.

    Retorna ``x`` float64 ``(n,)`` con ``n = round(duracion*fs)`` y
    ``x[k] = amplitud * sin(2π f k/fs + fase)``.
    """
    def _tono(f, fs, duracion, amplitud=1.0, fase=0.0):
        n = int(np.floor(duracion * fs + 0.5))
        k = np.arange(n)
        return amplitud * np.sin(2 * np.pi * f * k / fs + fase)
    return _tono


@pytest.fixture
def cancion_sintetica():
    """Fábrica ``cancion_sintetica(duracion=10.0, fs=11025, semilla=0)``.

    Mismo formato que ``datos.cancion_sintetica``: ``x`` float64 ``(n,)`` en
    [-1, 1]. Mientras no haya canciones reales, reemplaza a ``cargar_audio``.
    """
    def _cancion(duracion=10.0, fs=11025, semilla=0):
        return datos.cancion_sintetica(duracion, fs, semilla)
    return _cancion


#  espectrograma_sintetico

@pytest.fixture
def espectrograma_sintetico():
    """Espectrograma falso para probar sin la STFT real

    Parámetros: fs = 11025 Hz, N = 2048, H = 512 -> n_bins = 1025

    Retorna un dict con:
      t: (n_tramos,) float, centro de cada tramo en s
      f: (n_bins,) float, frecuencia de cada bin en Hz
      S: (n_bins, n_tramos) float64 >= 0, magnitud lineal
      picos: (n_picos, 2) int, (tramo, bin) de los picos puestos a mano,
             ordenados por tramo
    """
    fs, N, H = 11025, 2048, 512

    # cantidad de tramos y de bins (mitad del espectro mas el de nyquist)
    n_tramos = 100
    n_bins = N // 2 + 1
    rng = np.random.default_rng(0)

    # piso de ruido bajo
    S = 0.01 * rng.random((n_bins, n_tramos))

    # posiciones (tramo, bin) donde ponemos los picos a mano
    picos = np.array([[5, 100], [20, 300], [20, 600], [45, 150], [70, 800], [90, 400]])
    for tramo, b in picos:
        # pico claro sobre el ruido
        S[b, tramo] = 1.0

    # centro de cada tramo en segundos y frecuencia de cada bin en hz
    t = (np.arange(n_tramos) * H + N / 2) / fs
    f = np.arange(n_bins) * fs / N
    return {"t": t, "f": f, "S": S, "picos": picos}


#  picos_sinteticos

@pytest.fixture
def picos_sinteticos():
    """Constelacion falsa para probar sin la real

    Parametros: fs = 11025 Hz, N = 2048, H = 512 -> bins 0 a 1024

    Retorna picos: (n_picos, 2) int64, (tramo, bin), ordenados por tramo y luego por bin,
    con unos 20 picos por segundo en 300 tramos (~14 s)
    """
    rng = np.random.default_rng(1)
    n_tramos, n_bins = 300, 1025

    # alrededor de un pico por tramo, en bins al azar sin repetir dentro del tramo
    picos = []
    for tramo in range(n_tramos):
        for b in rng.choice(np.arange(10, n_bins), size=rng.integers(0, 3), replace=False):
            picos.append((tramo, int(b)))
    picos = np.array(picos, dtype=np.int64)
    return picos[np.lexsort((picos[:, 1], picos[:, 0]))]
