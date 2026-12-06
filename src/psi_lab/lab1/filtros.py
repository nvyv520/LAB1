"""Parte común 4 · Filtros FIR por ventana."""

import numpy as np


def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):
    """Sinc truncada y enventanada, normalizada a ganancia 1 en DC."""
    raise NotImplementedError


def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):
    """Pasaaltos obtenido desde el pasabajos (inversion espectral)."""
    raise NotImplementedError


def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Pasabanda obtenido desde pasabajos (resta de dos pasabajos)."""
    raise NotImplementedError


def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Rechazabanda obtenido desde el pasabanda (inversion espectral)."""
    raise NotImplementedError


def respuesta_frecuencia(h, fs, n=4096):
    """Retorna (freqs, H) con H complejo."""
    raise NotImplementedError


def filtrar(x, h):
    """Aplica h a x (largo igual a x), compensando el retardo (n_coef - 1) / 2."""
    raise NotImplementedError
