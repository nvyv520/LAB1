"""Parte común 4 · Filtros FIR por ventana."""

import numpy as np

#Temporal, despues borrar
def ventana(N, tipo="rect"):
    n = np.arange(N)

    # no se usa la ventana y no modifica la señal
    if tipo == "rect":
        return np.ones(N)
    # es un caso borde al no poder dividir con 0, devuelve 1
    if N == 1:
        return np.ones(1)

    # aplica hann
    if tipo == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * n / (N - 1))

    # aplica hamming
    if tipo == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))

    # ninguno de los casos anteriores
    raise ValueError(f"ventana desconocida: {tipo}")

_ventana = ventana

def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):
    """Sinc truncada y enventanada, normalizada a ganancia 1 en DC."""
    if not 0 < fc < fs / 2:
        raise ValueError("fc debe estar entre 0 y fs/2")
    n = np.arange(n_coef) - (n_coef - 1) / 2 #indices centrados en M
    h = 2 * fc / fs * np.sinc(2 * fc / fs * n) #pasabajos ideal (sinc)
    h = h * _ventana(n_coef, ventana) #suaviza el corte
    return h / np.sum(h) #ganancia 1 en DC

def _delta(n_coef):
    """Impulso en el centro: el filtro que deja pasar todo."""
    if n_coef % 2 == 0:
        raise ValueError("n_coef debe ser impar para la inversión espectral")
    d = np.zeros(n_coef)
    d[(n_coef - 1) // 2] = 1.0
    return d


def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):
    """Pasaaltos obtenido desde el pasabajos (inversion espectral)."""
    return _delta(n_coef) - fir_pasabajos(fc, fs, n_coef, ventana)


def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Pasabanda obtenido desde pasabajos (resta de dos pasabajos)."""
    if not f1 < f2:
        raise ValueError("se requiere f1 < f2")
    return fir_pasabajos(f2, fs, n_coef, ventana) - fir_pasabajos(f1, fs, n_coef, ventana)


def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Rechazabanda obtenido desde el pasabanda (inversion espectral)."""
    return _delta(n_coef) - fir_pasabanda(f1, f2, fs, n_coef, ventana)


def respuesta_frecuencia(h, fs, n=4096):
    """Retorna (freqs, H) con H complejo: H(f) = sum_k h[k] exp(-j 2 pi f k / fs)."""
    h = np.asarray(h)
    freqs = np.arange(n) * fs / (2 * n) #n frecuencias de 0 a fs/2
    k = np.arange(len(h)) #indices de los coeficientes 
    H = np.exp(-2j * np.pi * np.outer(freqs, k) / fs) @ h #la sumatoria para todas las f
    return freqs, H

#temporal
def _convolucion(x, h):
    """convolucion lineal completa por definicion (largo len(x) + len(h) - 1)."""
    y = np.zeros(len(x) + len(h) - 1)
    for k in range(len(h)):
        y[k:k + len(x)] += h[k] * x #copia de x desplazada k y escalada por h[k]
    return y


def filtrar(x, h):
    """Aplica h a x (largo igual a x), compensando el retardo (n_coef - 1) / 2."""
    y = _convolucion(np.asarray(x, dtype=float), np.asarray(h, dtype=float))
    d = (len(h) - 1) // 2 #retardo M del filtro
    return y[d:d + len(x)] #tramo alineado, mismo largo q x
