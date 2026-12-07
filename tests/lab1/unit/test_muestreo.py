import numpy as np
import pytest

from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def _pico(x, fs):
    """Frecuencia (Hz) del máximo del espectro de amplitud de un lado."""
    amp = np.abs(np.fft.rfft(x))
    return np.fft.rfftfreq(len(x), 1 / fs)[np.argmax(amp)]


# ------------------------------------------------------------------ muestrear
def test_muestrear_forma_y_tiempos():
    t, x = muestrear(lambda t: 2 * t, fs=100.0, duracion=0.5)
    assert t.shape == x.shape == (50,)
    assert t.dtype == x.dtype == np.float64
    assert t[0] == 0.0
    assert np.allclose(np.diff(t), 1 / 100.0)
    assert t[-1] < 0.5  # el instante final no se incluye
    assert np.allclose(x, 2 * t)


@pytest.mark.parametrize("fs,dur,n", [(10, 0.3, 3), (8000, 1.0, 8000), (11025, 0.25, 2756)])
def test_muestrear_largo_es_redondeo(fs, dur, n):
    t, _ = muestrear(np.sin, fs, dur)
    assert len(t) == n


def test_muestrear_constante_escalar():
    _, x = muestrear(lambda t: 3.0, fs=10, duracion=1)
    assert np.array_equal(x, np.full(10, 3.0))


def test_muestrear_valores_seno():
    fs, f = 1000.0, 50.0
    t, x = muestrear(lambda t: np.sin(2 * np.pi * f * t), fs, 0.1)
    assert np.allclose(x, np.sin(2 * np.pi * f * np.arange(100) / fs))


def test_muestrear_rechaza_parametros_invalidos():
    with pytest.raises(ValueError):
        muestrear(np.sin, 0, 1)
    with pytest.raises(ValueError):
        muestrear(np.sin, 10, -1)
    with pytest.raises(ValueError):  # forma incorrecta
        muestrear(lambda t: np.ones(3), 10, 1)


# ------------------------------------------------------------ frecuencia_alias
@pytest.mark.parametrize("f", [3, 7, 13, 23])
def test_tabla_tarea1_fs10_todas_dan_3hz(f):
    assert frecuencia_alias(f, 10) == 3


@pytest.mark.parametrize("f,fs,esperado", [
    (0, 10, 0), (5, 10, 5), (10, 10, 0), (4.999, 10, 4.999),
    (6, 10, 4), (-3, 10, 3), (8000, 11025, 3025), (8000, 44100, 8000),
])
def test_frecuencia_alias_casos(f, fs, esperado):
    assert frecuencia_alias(f, fs) == pytest.approx(esperado)


def test_frecuencia_alias_vectorizada_y_tipos():
    a = frecuencia_alias(np.array([3, 7, 13, 23]), 10)
    assert isinstance(a, np.ndarray) and np.allclose(a, 3)
    assert isinstance(frecuencia_alias(3, 10), float)


def test_frecuencia_alias_siempre_en_rango():
    rng = np.random.default_rng(0)
    f = rng.uniform(-1e5, 1e5, 1000)
    a = frecuencia_alias(f, 1234.5)
    assert np.all((a >= 0) & (a <= 1234.5 / 2))


def test_frecuencia_alias_rechaza_fs_invalida():
    with pytest.raises(ValueError):
        frecuencia_alias(1, 0)


# ------------------------------------------------- pruebas del espectro
def test_pico_del_espectro_cae_en_frecuencia_alias_aleatorio():
    """Para f y fs aleatorios, el pico del espectro muestreado cae en el alias."""
    rng = np.random.default_rng(13318)
    T = 8.0
    comprobadas = 0
    while comprobadas < 40:
        fs = rng.uniform(20, 200)
        f = rng.uniform(0, 5 * fs)
        a = frecuencia_alias(f, fs)
        if a < 3 / T or a > fs / 2 - 3 / T:  # cerca de DC/Nyquist el pico se parte
            continue
        _, x = muestrear(lambda t: np.cos(2 * np.pi * f * t + 0.3), fs, T)
        assert abs(_pico(x, fs) - a) <= 1 / T + 1e-9, (f, fs, a)
        comprobadas += 1


def test_tabla_medida_vs_predicha_fs10():
    for f in (3, 7, 13, 23):
        _, x = muestrear(lambda t: np.sin(2 * np.pi * f * t), 10, 10)
        assert _pico(x, 10) == pytest.approx(frecuencia_alias(f, 10))


def test_muestras_identicas_3_y_13_hz_y_signo_invertido_7_hz():
    fs, dur = 10, 2
    _, x3 = muestrear(lambda t: np.sin(2 * np.pi * 3 * t), fs, dur)
    _, x13 = muestrear(lambda t: np.sin(2 * np.pi * 13 * t), fs, dur)
    _, x7 = muestrear(lambda t: np.sin(2 * np.pi * 7 * t), fs, dur)
    assert np.allclose(x3, x13)
    assert np.allclose(x7, -x3)


def test_tabla_alias_del_script_coincide_con_la_teoria(tmp_path):
    import csv
    from psi_lab.lab1.experimentos.fig_muestreo import tabla_alias
    with open(tabla_alias(tmp_path)) as fh:
        filas = list(csv.DictReader(fh))
    assert [int(f["f_Hz"]) for f in filas] == [3, 7, 13, 23]
    assert all(float(f["predicha_Hz"]) == float(f["medida_Hz"]) == 3.0 for f in filas)
