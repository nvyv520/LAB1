import numpy as np
import pytest

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft

rng = np.random.default_rng(0)

# incluye largo 1, x mas corta que h y largos que no son potencia de 2
LARGOS = [(1, 1), (1, 7), (10, 3), (5, 12), (64, 17), (100, 101)]


# ambas convoluciones coinciden con la de numpy y tienen el largo correcto
@pytest.mark.parametrize("conv", [convolucion_directa, convolucion_fft])
@pytest.mark.parametrize("nx, nh", LARGOS)
def test_coincide_con_np_convolve(conv, nx, nh):
    x = rng.standard_normal(nx)
    h = rng.standard_normal(nh)
    y = conv(x, h)
    assert len(y) == nx + nh - 1
    assert np.allclose(y, np.convolve(x, h))


# convolucionar con un impulso en d desplaza la señal d muestras
@pytest.mark.parametrize("conv", [convolucion_directa, convolucion_fft])
def test_impulso_desplazado_desplaza_la_senal(conv):
    x = rng.standard_normal(30)
    d = 7
    delta = np.zeros(10)
    delta[d] = 1.0
    y = conv(x, delta)
    assert np.allclose(y[d:d + len(x)], x)
    assert np.allclose(y[:d], 0) and np.allclose(y[d + len(x):], 0)


@pytest.mark.parametrize("conv", [convolucion_directa, convolucion_fft])
def test_es_conmutativa(conv):
    x = rng.standard_normal(25)
    h = rng.standard_normal(9)
    assert np.allclose(conv(x, h), conv(h, x))


@pytest.mark.parametrize("conv", [convolucion_directa, convolucion_fft])
def test_es_lineal(conv):
    x1, x2 = rng.standard_normal(20), rng.standard_normal(20)
    h = rng.standard_normal(6)
    a, b = 2.5, -1.5
    assert np.allclose(conv(a * x1 + b * x2, h), a * conv(x1, h) + b * conv(x2, h))


def test_salida_real_si_entradas_reales():
    x, h = rng.standard_normal(16), rng.standard_normal(5)
    assert np.isrealobj(convolucion_fft(x, h))
    assert np.isrealobj(convolucion_directa(x, h))


def test_entradas_complejas():
    x = rng.standard_normal(12) + 1j * rng.standard_normal(12)
    h = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    assert np.allclose(convolucion_directa(x, h), np.convolve(x, h))
    assert np.allclose(convolucion_fft(x, h), np.convolve(x, h))


# sin relleno sale la convolucion circular: la cola se suma al comienzo
def test_sin_relleno_da_convolucion_circular():
    x, h = rng.standard_normal(32), rng.standard_normal(8)
    L = len(x)
    circular = np.real(np.fft.ifft(np.fft.fft(x, L) * np.fft.fft(h, L)))
    y = convolucion_fft(x, h, rellenar=False)
    assert len(y) == L
    assert np.allclose(y, circular)
    lineal = np.convolve(x, h)
    assert np.allclose(y[:len(h) - 1], lineal[:len(h) - 1] + lineal[L:])


@pytest.mark.parametrize("conv", [convolucion_directa, convolucion_fft])
def test_rechaza_entradas_vacias_o_2d(conv):
    with pytest.raises(ValueError):
        conv([], [1.0])
    with pytest.raises(ValueError):
        conv(np.ones((2, 2)), [1.0])
