"""Pruebas unitarias de psi_lab.lab1.filtros."""
import numpy as np
import pytest
from scipy import signal 

from psi_lab.lab1.filtros import (filtrar, fir_pasaaltos, fir_pasabajos, fir_pasabanda, fir_rechazabanda, respuesta_frecuencia)

FS = 1000 #frecuencia de muestreo usada en todas las pruebas

def db(H):
    """Ganancia en decibeles"""
    return 20 * np.log10(np.abs(H) + 1e-300) #evita log(0)

#pruebas de pasabajos
def test_pasabajos_paso_y_rechazo():
    h = fir_pasabajos(100, FS, 101, "hamming")
    f, H = respuesta_frecuencia(h, FS)
    assert np.allclose(np.abs(H[f <= 70]), 1, atol=0.01) #banda de paso aprox 1
    assert db(H[f >= 140]).max() < -40 #banda de rechazo < -40 dB

def test_coeficientes_simetricos():
    for v in ("rect", "hann", "hamming"):
        h = fir_pasabajos(100, FS, 51, v)
        assert np.allclose(h, h[::-1]) 

def test_coincide_con_scipy_firwin():
    h = fir_pasabajos(100, FS, 51, "hamming")
    assert np.allclose(h, signal.firwin(51, 100, fs=FS, window="hamming"))

def test_respuesta_frecuencia_coincide_con_scipy_freqz():
    h = fir_pasabajos(100, FS, 51)
    f, H = respuesta_frecuencia(h, FS, n=512)
    _, H_ref = signal.freqz(h, worN=f, fs=FS)
    assert np.allclose(H, H_ref)

#filtros derivados y filtrar
def test_pasaaltos_es_inverso_del_pasabajos():
    hpb = fir_pasabajos(100, FS, 101)
    hpa = fir_pasaaltos(100, FS, 101)
    f, Hpb = respuesta_frecuencia(hpb, FS)
    _, Hpa = respuesta_frecuencia(hpa, FS)
    assert abs(Hpa[0]) < 1e-10 # elimina DC
    M = 50
    retardo = np.exp(-2j * np.pi * f * M / FS) #respuesta del delta centrado
    assert np.allclose(Hpa + Hpb, retardo)    


def test_pasabanda_y_rechazabanda():
    hbp = fir_pasabanda(100, 200, FS, 201)
    hbr = fir_rechazabanda(100, 200, FS, 201)
    f, Hbp = respuesta_frecuencia(hbp, FS)
    _, Hbr = respuesta_frecuencia(hbr, FS)
    centro = np.argmin(np.abs(f - 150))  # 150 Hz: en medio de la banda
    assert abs(abs(Hbp[centro]) - 1) < 0.01 and abs(Hbr[centro]) < 0.01
    assert abs(Hbp[0]) < 0.01 and abs(abs(Hbr[0]) - 1) < 0.01


def test_n_coef_par_no_permite_inversion_espectral():
    with pytest.raises(ValueError): #se espera un error
        fir_pasaaltos(100, FS, 50)


def test_filtrar_no_desplaza_un_pulso():
    x = np.zeros(400)
    x[200] = 1.0
    y = filtrar(x, fir_pasabajos(100, FS, 51))
    assert len(y) == len(x)
    assert np.argmax(y) == 200


def test_filtrar_deja_pasar_tono_bajo_y_quita_tono_alto():
    t = np.arange(2000) / FS
    bajo = np.sin(2 * np.pi * 20 * t) # 20 Hz: debe pasar
    alto = np.sin(2 * np.pi * 300 * t) # 300 Hz: debe eliminarse
    y = filtrar(bajo + alto, fir_pasabajos(100, FS, 101))
    centro = slice(200, -200)    #ignorar los bordes
    assert np.allclose(y[centro], bajo[centro], atol=0.02)