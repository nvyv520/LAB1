import numpy as np
import pytest
from scipy.signal import firwin

from psi_lab.lab1 import caso_audio, filtros
from psi_lab.lab1.caso_audio import a_mono, preprocesar, remuestrear
from psi_lab.lab1.muestreo import frecuencia_alias


def _pico(x, fs):
    amp = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / fs)[np.argmax(amp)], amp.max()


@pytest.fixture
def filtros_de_referencia(monkeypatch):
    def filtrar(x, h):  # largo len(x), sin retardo (h de largo impar)
        d = (len(h) - 1) // 2
        return np.convolve(x, h, mode="full")[d:d + len(x)]
    monkeypatch.setattr(filtros, "filtrar", filtrar)
    monkeypatch.setattr(
        filtros, "fir_pasabajos",
        lambda fc, fs, n_coef, ventana: firwin(n_coef, fc, window=ventana, fs=fs))


@pytest.fixture
def h_44k():
    return firwin(301, 0.9 * 11025 / 2, window="hamming", fs=44100)


# --------------------------------------------------------------------- a_mono
def test_a_mono_mono_se_conserva_y_copia():
    x = np.array([0.1, -0.2, 0.3])
    y = a_mono(x)
    assert np.array_equal(x, y) and y is not x and y.dtype == np.float64


def test_a_mono_estereo_promedia_canales():
    x = np.array([[1.0, 0.0], [0.5, -0.5], [-1.0, -1.0]])
    assert np.allclose(a_mono(x), [0.5, 0.0, -1.0])


def test_a_mono_rechaza_3d():
    with pytest.raises(ValueError):
        a_mono(np.zeros((2, 2, 2)))


# ----------------------------------------------------------------- remuestrear
def test_remuestrear_largo_y_tipo(filtros_de_referencia, h_44k):
    y = remuestrear(np.zeros(44100), 44100, 11025, h=h_44k)
    assert y.shape == (11025,) and y.dtype == np.float64


def test_remuestrear_misma_fs_devuelve_copia():
    x = np.arange(5.0)
    y = remuestrear(x, 11025, 11025)
    assert np.array_equal(x, y) and y is not x


def test_remuestrear_conserva_tono_en_banda(filtros_de_referencia, h_44k, tono):
    x = tono(1000, 44100, 2.0)
    y = remuestrear(x, 44100, 11025, h=h_44k)
    f, _ = _pico(y, 11025)
    assert f == pytest.approx(1000, abs=11025 / len(y) * 1.5)


def test_demo_8khz_a_44k_sin_filtro_aparece_en_3025(tono):
    """Sin anti-aliasing (diezmar directo) el tono de 8 kHz cae en 3 025 Hz."""
    x = tono(8000, 44100, 2.0)
    y = x[::4]
    f, _ = _pico(y, 11025)
    assert frecuencia_alias(8000, 11025) == 3025
    assert f == pytest.approx(3025, abs=11025 / len(y) * 1.5)


def test_demo_8khz_con_filtro_se_atenua(filtros_de_referencia, h_44k, tono):
    x = tono(8000, 44100, 2.0)
    sin_filtro = x[::4]
    con_filtro = remuestrear(x, 44100, 11025, h=h_44k)
    # descartar bordes de la convolución antes de medir
    a = np.max(np.abs(sin_filtro[200:-200]))
    b = np.max(np.abs(con_filtro[200:-200]))
    assert 20 * np.log10(b / a) < -40


def test_remuestrear_h_por_defecto_usa_fir_pasabajos(filtros_de_referencia, tono):
    x = tono(8000, 44100, 1.0)
    y = remuestrear(x, 44100, 11025)  # h=None -> filtros.fir_pasabajos
    assert np.max(np.abs(y[200:-200])) < 0.01


def test_remuestrear_razon_no_entera(filtros_de_referencia, tono):
    fs_in = 48000
    h = firwin(301, 0.9 * 11025 / 2, window="hamming", fs=fs_in)
    x = tono(1000, fs_in, 2.0)
    y = remuestrear(x, fs_in, 11025, h=h)
    assert len(y) == int(np.floor((len(x) - 1) / (fs_in / 11025))) + 1
    f, _ = _pico(y, 11025)
    assert f == pytest.approx(1000, abs=11025 / len(y) * 1.5)


def test_remuestrear_valida_entradas():
    with pytest.raises(ValueError):
        remuestrear(np.zeros((10, 2)), 44100)
    with pytest.raises(ValueError):
        remuestrear(np.zeros(10), 8000, 11025)
    with pytest.raises(ValueError):
        remuestrear(np.zeros(10), 0, 11025)


def test_remuestrear_sin_filtro_disponible_falla_claro():
    """Mientras filtros.py sea el esqueleto, h=None debe fallar explícitamente."""
    try:
        filtros.fir_pasabajos(1, 2, 3, "hamming")
    except NotImplementedError:
        with pytest.raises(NotImplementedError):
            remuestrear(np.zeros(100), 44100, 11025)
    else:
        pytest.skip("filtros.py real presente")


# ------------------------------------------------------------------ preprocesar
def test_preprocesar_estereo_a_mono_11025(filtros_de_referencia, h_44k, tono):
    m = tono(1000, 44100, 1.0)
    est = np.stack([m, m], axis=1)
    y = preprocesar(est, 44100, h=h_44k)
    assert y.shape == (11025,)
    assert np.allclose(y, remuestrear(m, 44100, 11025, h=h_44k))
