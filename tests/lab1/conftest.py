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
