import numpy as np
from psi_lab.lab1.dft import dft, idft, fft, espectro

rng = np.random.default_rng(0)

# compara nuestra dft con la fft de numpy
def test_dft_igual_a_numpy():
    x = rng.standard_normal(64)
    assert np.allclose(dft(x), np.fft.fft(x))

# aplicar dft y luego idft devuelve la señal original
def test_ida_y_vuelta():
    x = rng.standard_normal(50)
    assert np.allclose(idft(dft(x)).real, x)

# un seno de frecuencia k0 tiene su pico en el bin k0
def test_seno_da_pico_en_bin_correcto():
    N, k0 = 64, 5
    x = np.sin(2 * np.pi * k0 * np.arange(N) / N)
    X = np.abs(dft(x))
    assert np.argmax(X[: N // 2]) == k0

# la energia en el tiempo es igual a la energia en frecuencia (parseval)
def test_parseval():
    x = rng.standard_normal(128)
    X = dft(x)
    assert np.isclose(np.sum(x**2), np.sum(np.abs(X)**2) / len(x))

# compara nuestra fft con la de numpy para varios N, incluido uno no potencia de 2
def test_fft_igual_a_numpy():
    for N in (1, 2, 8, 64, 1024, 12):
        x = rng.standard_normal(N)
        assert np.allclose(fft(x), np.fft.fft(x))

# si x es real, X[N-k] es el conjugado de X[k]
def test_simetria_x_real():
    x = rng.standard_normal(32)
    X = dft(x)
    N = len(x)
    for k in range(1, N):
        assert np.isclose(X[N - k], np.conj(X[k]))

# el espectro de un seno da el pico en f0 con amplitud A
def test_espectro_seno():
    fs, f0, A = 1000, 125, 3.0
    t = np.arange(1000) / fs
    freqs, amp = espectro(A * np.sin(2 * np.pi * f0 * t), fs)
    i = np.argmax(amp)
    assert np.isclose(freqs[i], f0)
    assert np.isclose(amp[i], A)