import numpy as np
from scipy.ndimage import maximum_filter

from psi_lab.lab1.caso_audio import constelacion, espectrograma, huellas


def _es_contrato(picos):
    return (picos.ndim == 2 and picos.shape[1] == 2 and picos.dtype == np.int64
            and np.array_equal(picos, picos[np.lexsort((picos[:, 1], picos[:, 0]))]))


# encuentra exactamente los picos puestos a mano en el espectrograma falso
def test_encuentra_los_picos_del_espectrograma_sintetico(espectrograma_sintetico):
    picos = constelacion(espectrograma_sintetico["S"])
    assert np.array_equal(picos, espectrograma_sintetico["picos"])


def test_forma_tipo_y_orden(espectrograma_sintetico):
    picos = constelacion(espectrograma_sintetico["S"])
    assert _es_contrato(picos)


# cada pico es el maximo de su vecindad y supera el umbral sobre la mediana
def test_cada_pico_es_maximo_local_sobre_el_umbral():
    rng = np.random.default_rng(0)
    S = rng.random((200, 80)) ** 4
    vecindad, umbral = (9, 5), 6.0
    picos = constelacion(S, vecindad, umbral)
    assert len(picos) > 0
    S_db = 20 * np.log10(S + 1e-12)
    maximos = maximum_filter(S_db, size=vecindad, mode="nearest")
    for tramo, b in picos:
        assert S_db[b, tramo] == maximos[b, tramo]
        assert S_db[b, tramo] > np.median(S_db) + umbral


# subir el umbral nunca agrega picos
def test_umbral_mas_alto_da_menos_picos():
    S = np.random.default_rng(1).random((200, 80)) ** 4
    assert len(constelacion(S, umbral=20)) <= len(constelacion(S, umbral=5))


# el umbral es relativo, asi que el volumen no cambia la constelacion
def test_no_depende_del_volumen(espectrograma_sintetico):
    S = espectrograma_sintetico["S"]
    assert np.array_equal(constelacion(S), constelacion(1000 * S))


def test_silencio_no_tiene_picos():
    picos = constelacion(np.zeros((1025, 50)))
    assert picos.shape == (0, 2)


# un tono puro deja picos solo en su bin
def test_tono_puro_da_picos_en_su_bin(tono):
    fs, N, H, f0 = 11025, 2048, 512, 1000.0
    _, _, S = espectrograma(tono(f0, fs, 5.0), fs, N, H)
    picos = constelacion(S)
    assert len(picos) > 0
    assert np.all(np.abs(picos[:, 1] - round(f0 * N / fs)) <= 1)


# la salida se puede usar directo en huellas
def test_encaja_con_huellas(cancion_sintetica):
    _, _, S = espectrograma(cancion_sintetica(duracion=5.0), 11025)
    picos = constelacion(S)
    pares = huellas(picos)
    assert len(pares) > 0
    (f1, f2, dt), t1 = pares[0]
    assert isinstance(f1, int) and isinstance(dt, int) and dt >= 1


def test_fixture_picos_sinteticos_cumple_contrato(picos_sinteticos):
    assert _es_contrato(picos_sinteticos)
    assert picos_sinteticos[:, 1].min() >= 0 and picos_sinteticos[:, 1].max() <= 1024
