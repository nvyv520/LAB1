import numpy as np

from psi_lab.lab1.dft import fft


def _validar(x, h):
    x = np.asarray(x)
    h = np.asarray(h)
    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("x y h deben ser arreglos 1D")
    if len(x) == 0 or len(h) == 0:
        raise ValueError("x y h no pueden estar vacios")
    return x, h


def convolucion_directa(x, h):
    """Convolucion lineal completa (largo len(x) + len(h) - 1), por definicion."""
    x, h = _validar(x, h)

    # como es conmutativa, se recorre la mas corta para que el ciclo tenga menos vueltas
    if len(h) > len(x):
        x, h = h, x

    y = np.zeros(len(x) + len(h) - 1, dtype=np.result_type(x, h, float))
    for k in range(len(h)):
        # copia de x desplazada k muestras y escalada por h[k]
        y[k:k + len(x)] += h[k] * x
    return y


def _ifft(X):
    # inversa usando la misma fft: ifft(X) = conj(fft(conj(X))) / L
    return np.conj(fft(np.conj(X))) / len(X)


def convolucion_fft(x, h, rellenar=True):
    """Misma convolucion lineal, via el teorema de la convolucion.

    rellenar=False no completa con ceros hasta len(x) + len(h) - 1, y el
    resultado es la convolucion circular de largo max(len(x), len(h)).
    """
    x, h = _validar(x, h)
    largo = len(x) + len(h) - 1

    if rellenar:
        # potencia de 2 que alcanza para que la cola no se de la vuelta
        L = 1 << (largo - 1).bit_length()
    else:
        L = max(len(x), len(h))

    xp = np.zeros(L, dtype=complex)
    hp = np.zeros(L, dtype=complex)
    xp[:len(x)] = x
    hp[:len(h)] = h

    # producto punto a punto en frecuencia y vuelta al tiempo
    y = _ifft(fft(xp) * fft(hp))

    # si las entradas son reales la parte imaginaria es solo error numerico
    if not np.iscomplexobj(x) and not np.iscomplexobj(h):
        y = y.real
    return y[:largo] if rellenar else y
