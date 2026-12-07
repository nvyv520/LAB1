import numpy as np

from psi_lab.lab1.caso_audio import espectrograma


# espectrograma 

# un tono de f0 tiene su maximo en el mismo bin en todos los tramos
def test_espectrograma_tono_puro():
    fs, N, H, f0 = 11025, 2048, 512, 1000.0
    t = np.arange(3 * fs) / fs
    x = np.sin(2 * np.pi * f0 * t)
    _, _, S = espectrograma(x, fs, N, H)
    bin_esperado = round(f0 * N / fs)
    assert np.all(np.argmax(S, axis=0) == bin_esperado)


# revisa que t, f y S tengan la forma y el tipo del contrato, y que f llegue a fs/2
def test_espectrograma_forma_y_tipo():
    fs, N, H = 11025, 2048, 512
    x = np.random.default_rng(0).standard_normal(2 * fs)
    t, f, S = espectrograma(x, fs, N, H)
    n_tramos = 1 + (len(x) - N) // H
    assert S.shape == (N // 2 + 1, n_tramos)
    assert S.dtype == np.float64 and np.all(S >= 0)
    assert t.shape == (n_tramos,) and f.shape == (N // 2 + 1,)
    assert np.isclose(f[-1], fs / 2)


# revisa que el espectrograma falso del conftest tenga el mismo formato que el real
def test_fixture_cumple_contrato(espectrograma_sintetico):
    S = espectrograma_sintetico["S"]
    assert S.shape == (1025, len(espectrograma_sintetico["t"]))
    assert S.dtype == np.float64 and np.all(S >= 0)