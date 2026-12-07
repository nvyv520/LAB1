"""Tarea 1 · Muestreo y aliasing (I1).

Solo NumPy. Unidades: Hz y segundos en la API pública.

Deducción de ``frecuencia_alias``
---------------------------------
Al muestrear con periodo T = 1/fs, el espectro de la señal muestreada es el
espectro original repetido cada fs. Dos frecuencias f y f + k·fs (k entero)
dan exactamente las mismas muestras::

    cos(2π (f + k fs) n/fs) = cos(2π f n/fs + 2π k n) = cos(2π f n/fs)

Además, para señales reales, f y −f son indistinguibles (cos es par), de modo
que f se "pliega" a |f − k·fs| con k elegido para caer en [0, fs/2].
Con ``r = |f| mod fs`` queda::

    alias = r        si r <= fs/2
    alias = fs − r   si r >  fs/2
"""
from __future__ import annotations

import numpy as np


def muestrear(fun, fs: float, duracion: float):
    """Evalúa ``fun`` en los instantes de muestreo.

    Parámetros
    ----------
    fun : callable
        Función vectorizada ``fun(t)``; ``t`` en segundos, array 1D.
    fs : float
        Frecuencia de muestreo en Hz (> 0).
    duracion : float
        Duración en segundos (>= 0).

    Retorna
    -------
    (t, x) : tuple[np.ndarray, np.ndarray]
        Ambos float64 de forma ``(N,)`` con ``N = floor(duracion*fs + 0.5)``
        (redondeo al entero más cercano, .5 hacia arriba; decisión provisoria
        del plan, sección 8.3). ``t[n] = n/fs``, de modo que ``t[0] = 0`` y el
        instante ``duracion`` no se incluye.
    """
    if fs <= 0:
        raise ValueError("fs debe ser > 0")
    if duracion < 0:
        raise ValueError("duracion debe ser >= 0")
    n = int(np.floor(duracion * fs + 0.5))
    t = np.arange(n, dtype=np.float64) / fs
    x = np.asarray(fun(t), dtype=np.float64)
    if x.ndim == 0:  # función constante escalar -> se difunde a (N,)
        x = np.full(n, float(x))
    if x.shape != (n,):
        raise ValueError(f"fun(t) debe devolver forma {(n,)}, devolvió {x.shape}")
    return t, x


def frecuencia_alias(f, fs: float):
    """Frecuencia aparente (en [0, fs/2]) de una sinusoide de frecuencia ``f``
    muestreada a ``fs``.

    Acepta escalar o arreglo (se devuelve float o ndarray según la entrada).
    Ver la deducción en el docstring del módulo.
    """
    if fs <= 0:
        raise ValueError("fs debe ser > 0")
    f = np.asarray(f, dtype=np.float64)
    r = np.mod(np.abs(f), fs)
    alias = np.where(r > fs / 2, fs - r, r)
    return float(alias) if alias.ndim == 0 else alias
