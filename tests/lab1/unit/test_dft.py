import numpy as np
from psi_lab.lab1.dft import dft, idft, fft

rng = np.random.default_rng(0)

def test_dft_igual_a_numpy():
    x = rng.standard_normal(64)
    assert np.allclose(dft(x), np.fft.fft(x))

def test_ida_y_vuelta():
    x = rng.standard_normal(50)
    assert np.allclose(idft(dft(x)).real, x)

def test_seno_da_pico_en_bin_correcto():
    N, k0 = 64, 5
    x = np.sin(2 * np.pi * k0 * np.arange(N) / N)
    X = np.abs(dft(x))
    assert np.argmax(X[: N // 2]) == k0

def test_parseval():
    x = rng.standard_normal(128)
    X = dft(x)
    assert np.isclose(np.sum(x**2), np.sum(np.abs(X)**2) / len(x))

def test_fft_igual_a_numpy():
    for N in (1, 2, 8, 64, 1024, 12):
        x = rng.standard_normal(N)
        assert np.allclose(fft(x), np.fft.fft(x))