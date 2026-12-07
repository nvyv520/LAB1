"""Caso aplicado · Opción B: reconocimiento por huella acústica ("mini-Shazam").

Flujo: preprocesamiento (mono, anti-aliasing, diezmado a 11025 Hz) ->
espectrograma (STFT) -> constelación de picos -> hashes de pares de picos ->
búsqueda por histograma de desfases -> evaluación.
"""

import numpy as np

from . import filtros

# ======================================================================
# §preprocesamiento (I1)
# ======================================================================

# Especificación PROVISORIA del anti-aliasing: la definitiva es de I4
# (tabla de la Tarea 4). Cuando llegue, solo cambian estas tres constantes.
ANTIALIASING_FC_REL = 0.9      # fc = ANTIALIASING_FC_REL * fs_out / 2
ANTIALIASING_N_COEF = 301      # impar
ANTIALIASING_VENTANA = "hamming"


def a_mono(x):
    """Convierte audio a mono.

    Parámetros
    ----------
    x : array_like, forma ``(n,)`` o ``(n, canales)``, float.

    Retorna
    -------
    np.ndarray float64 de forma ``(n,)``. Si ``x`` ya es mono se devuelve una
    copia; si es multicanal, el promedio de los canales (conserva el rango
    [-1, 1]).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x.copy()
    if x.ndim == 2:
        return x.mean(axis=1)
    raise ValueError(f"x debe ser 1D o 2D (n, canales); forma recibida {x.shape}")


def _filtro_antialiasing(fs_in, fs_out):
    return filtros.fir_pasabajos(
        ANTIALIASING_FC_REL * fs_out / 2, fs_in, ANTIALIASING_N_COEF,
        ANTIALIASING_VENTANA,
    )


def remuestrear(x, fs_in, fs_out=11025, h=None):
    """Reduce la frecuencia de muestreo de ``x`` de ``fs_in`` a ``fs_out``.

    Primero se filtra con un pasabajos (anti-aliasing) y luego se diezma;
    el orden importa: todo lo que supere fs_out/2 se pliega según
    ``frecuencia_alias``, así que debe eliminarse *antes* de descartar muestras.

    Parámetros
    ----------
    x : array 1D (mono), float.
    fs_in, fs_out : Hz. Requiere ``fs_out <= fs_in``.
    h : array 1D, opcional. Filtro FIR pasabajos, diseñado para ``fs_in``.
        Si es None se diseña con ``filtros.fir_pasabajos`` (I4).

    Retorna
    -------
    np.ndarray float64 mono a ``fs_out`` Hz, con ``ceil(len(x) * fs_out/fs_in)``
    muestras. Si ``fs_in/fs_out`` es entero, se diezma tomando cada M-ésima
    muestra; en otro caso se interpola linealmente la señal ya filtrada (queda
    como mejora posible usar un interpolador de mayor calidad).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("remuestrear espera audio mono (use a_mono antes)")
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError("fs_in y fs_out deben ser > 0")
    if fs_out > fs_in:
        raise ValueError("fs_out > fs_in: solo se admite reducir la frecuencia")
    if fs_out == fs_in:
        return x.copy()

    if h is None:
        h = _filtro_antialiasing(fs_in, fs_out)
    y = filtros.filtrar(x, np.asarray(h, dtype=np.float64))

    razon = fs_in / fs_out
    m = int(round(razon))
    if abs(razon - m) < 1e-9:
        return y[::m].copy()
    n_out = int(np.floor((len(y) - 1) / razon)) + 1
    pos = np.arange(n_out) * razon
    return np.interp(pos, np.arange(len(y)), y)


def preprocesar(x, fs, h=None, fs_out=11025):
    """Etapa 1 del pipeline: audio ``(x, fs)`` -> mono a ``fs_out`` Hz."""
    return remuestrear(a_mono(x), fs, fs_out, h)
