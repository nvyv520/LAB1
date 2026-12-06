import numpy as np

from psi_lab.lab1.dft import ventana as _ventana


# espectrograma (STFT) con el formato del contrato, 
# divide la señal en tramos y calcula el espectro de cada uno
def espectrograma(x, fs, N=2048, H=512, ventana="hann"):
    """STFT por tramos con np.fft.rfft

    x: señal mono (n,), fs: Hz, N: largo del tramo, H: salto entre tramos

    Retorna (t, f, S):
      t: (n_tramos,) centro de cada tramo en s
      f: (n_bins,) frecuencia de cada bin en Hz, n_bins = N // 2 + 1
      S: (n_bins, n_tramos) float64 >= 0, magnitud lineal
    """
    x = np.asarray(x, dtype=float)

    # si la señal es mas corta que un tramo se rellena con ceros
    if len(x) < N:
        x = np.concatenate([x, np.zeros(N - len(x))])
        
    # cuantos tramos completos caben avanzando de a H muestras
    n_tramos = 1 + (len(x) - N) // H
    w = _ventana(N, ventana)

    # una columna por tramo, solo frecuencias positivas
    S = np.empty((N // 2 + 1, n_tramos))
    for m in range(n_tramos):
        # se corta el tramo y se aplica la ventana
        tramo = x[m * H : m * H + N] * w
        S[:, m] = np.abs(np.fft.rfft(tramo))

    # centro de cada tramo en segundos y frecuencia de cada bin en hz
    t = (np.arange(n_tramos) * H + N / 2) / fs
    f = np.arange(N // 2 + 1) * fs / N
    return t, f, S