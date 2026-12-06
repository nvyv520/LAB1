import numpy as np

# si no se especifica el tipo usa un rectangulo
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


def dft(x):
    """X[k] = sum_n x[n] e^{-j2πkn/N}  (costo N²)."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(-2j * np.pi * k * n / N)
    # multiplicacion de matriz x vector
    return W @ x


def idft(X):
    """x[n] = (1/N) sum_k X[k] e^{+j2πkn/N}."""
    X = np.asarray(X, dtype=complex)
    N = len(X)
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(2j * np.pi * k * n / N)
    return (W @ X) / N


def fft(x):
    """FFT radix-2 recursiva, O(N log N). Si N es impar usa dft."""
    x = np.asarray(x, dtype=complex)
    N = len(x)

    # caso base con una sola muestra
    if N <= 1:
        return x

    # si N no se puede partir en dos pasa a dft
    if N % 2 != 0:
        return dft(x)
    
    pares = fft(x[0::2])
    impares = fft(x[1::2])
    k = np.arange(N // 2)

    # corregir las fases impares
    giro = np.exp(-2j * np.pi * k / N) * impares
    return np.concatenate([pares + giro, pares - giro])


def espectro(x, fs, ventana="rect", nfft=None):
    x = np.asarray(x, dtype=float)
    N = len(x)

    # usa el largo de la señal
    if nfft is None:
        nfft = N

    w = _ventana(N, ventana)
    xw = np.zeros(nfft)
    xw[:N] = x * w
    X = fft(xw)

    # nos quedamso solo con la mitad de las frecuencias
    m = nfft // 2 + 1
    amp = np.abs(X[:m]) / np.sum(w)
    amp[1:] *= 2

    # no se duplican las frec. de nysquit
    if nfft % 2 == 0:
        amp[-1] /= 2

    # se cambia de indice
    freqs = np.arange(m) * fs / nfft
    return freqs, amp


def espectrograma(x, fs, N=1024, salto=512, tipo="hann"):
    x = np.asarray(x, dtype=float)
    w = ventana(N, tipo)
    inicios = range(0, len(x) - N + 1, salto)
    S = np.array([np.abs(fft(x[i:i + N] * w)[: N // 2 + 1]) for i in inicios]).T
    t = (np.array(list(inicios)) + N / 2) / fs
    f = np.arange(N // 2 + 1) * fs / N
    return t, f, 20 * np.log10(S + 1e-12)