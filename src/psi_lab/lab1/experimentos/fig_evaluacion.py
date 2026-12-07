"""evaluacion del reconocedor de audio: exactitud y error en el segundo de inicio"""

import numpy as np

from scipy.ndimage import maximum_filter
from psi_lab.lab1.caso_audio import buscar, construir_base, espectrograma

FS = 11025 #frecuencia de muestreo despues de preprocesar
H = 512 #salto entre tramos del espectrograma

def agregar_ruido(x, snr_db, rng):
    """suma ruido blanco gaussiano a x con la SNR pedida (en dB)"""
    p_signal = np.mean(x**2) #potencia de la señal
    p_ruido = p_signal / 10 ** (snr_db / 10) #despeje de SNR = 10 log10(Ps/Pr)
    ruido = rng.standard_normal(len(x)) * np.sqrt(p_ruido) #sigma = raiz de la potencia
    return x + ruido

#temporal
def _constelacion_temp(S, vecindad=(31,11), umbral_db=10):
    """picos (tramo, bin) de S: maximos locales en una vecindad y sobre un umbral"""
    S_db = 20 * np.log10(S + 1e-12) #magnitud en dB
    es_maximo = S == maximum_filter(S, size=vecindad) #mayor o igual que todos sus vecinos
    sobre_umbral = S_db > np.median(S_db) + umbral_db #descarta el piso de ruido
    bins, tramos = np.nonzero(es_maximo & sobre_umbral) #posiciones que cumplen ambas
    return np.column_stack([tramos, bins]) #formato (tramo, bin) que usa buscar

def picos_de(x):
    """picos de la contelacion de una señal ya preprocesada (mono, 11025 Hz)"""
    _,_, S = espectrograma(x, FS, H=H)
    return _constelacion_temp(S)

def evaluar(canciones, tabla, duraciones=(2, 5, 10), snrs=(10, 0, -5),
            n_por_condicion=50, semilla=0):
    """prueba fragmentos con ruido para cada duracion y snr

    canciones es una lista de señales preprocesadas(mono, 11025Hz), en el mismo orden q la base
    retorna filas [duracion_s, snr_db, n, exactitud, err_mediana_s, err_max_s]
    """
    rng = np. random.default_rng(semilla) #semilla fija: resultados reproducibles
    filas = []
    for dur in duraciones:
        largo = int(dur * FS) #largo del fragmento en muestras
        for snr in snrs:
            aciertos = 0
            errores = [] #error en el seg de inicio, solo de los aciertos
            for _ in range(n_por_condicion):
                i = rng.integers(len(canciones)) #cancion al azar
                inicio = rng.integers(0, len(canciones[i]) - largo) #posicion al azar
                fragmento = agregar_ruido(canciones[i][inicio:inicio + largo], snr, rng)
                id_, inicio_s, _, _ = buscar(tabla, picos_de(fragmento), fs=FS, H=H)
                if id_ == i:
                    aciertos += 1
                    errores.append(abs(inicio_s - inicio / FS))
            filas.append([dur, snr, n_por_condicion, aciertos / n_por_condicion,
                        float(np.median(errores)) if errores else float("nan"),
                        float(np.max(errores)) if errores else float("nan")])
    return filas