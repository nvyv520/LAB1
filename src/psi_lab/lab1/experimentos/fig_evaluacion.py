"""evaluacion del reconocedor de audio: exactitud y error en el segundo de inicio"""

import numpy as np
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.ndimage import maximum_filter
from psi_lab.lab1.caso_audio import buscar, construir_base, espectrograma, preprocesar
from psi_lab.lab1.datos import cargar_audio, descargar_canciones

FS = 11025 #frecuencia de muestreo despues de preprocesar
H = 512 #salto entre tramos del espectrograma

FIG = Path("resultados/figuras")
TAB = Path("resultados/tablas")
DATOS = Path("datos") #carpeta donde se descargan las canciones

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

def guardar_tabla(filas):
    """guarda los resultados de evaluar en resultados/tablas/b6_evaluacion.csv"""
    with open(TAB / "b6_evaluacion.csv", "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["duracion_s", "snr_db", "n", "exactitud", "err_mediana_s", "err_max_s"])
        escritor.writerows(filas)

def fig_evaluacion(filas):
    """exactitud y error mediano de inicio vs SNR, una curva por duracion"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for dur in sorted(set(f[0] for f in filas)): #una curva por duracion
        sub = [f for f in filas if f[0] == dur]
        snr = [f[1] for f in sub]
        ax1.plot(snr, [100 * f[3] for f in sub], "o-", label=f"{dur} s")
        ax2.plot(snr, [1000 * f[4] for f in sub], "o-", label=f"{dur} s")
    ax2.axhline(1000 * H / FS, color="gray", linestyle="--", linewidth=1, label="salto H/fs") #resolucion temporal de espectrograma
    ax1.set_ylabel("exactitud [%]")
    ax1.set_ylim(0, 105)
    ax2.set_ylabel("error mediano de inicio [ms]")
    for ax in (ax1, ax2):
        ax.set_xlabel("SNR [dB]")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "b6_evaluacion.png", dpi=150)
    plt.close(fig)
    
def main():
    """carga las canciones, construye la base y evalua el reconocedor"""
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    n= int(os.environ.get("PSI_LAB_N", "30")) #cantidad de canciones
    sinteticas = os.environ.get("PSI_LAB_SINTETICAS", "0") == "1" #1: no descarga nada

    rutas = descargar_canciones(DATOS, n, sinteticas=sinteticas)
    canciones = [preprocesar(*cargar_audio(r)) for r in rutas]
    tabla = construir_base([picos_de(c) for c in canciones])

    filas = evaluar(canciones, tabla)
    guardar_tabla(filas)
    fig_evaluacion(filas)
    print(f"Evaluacion con {len(canciones)} canciones guardada en", FIG, "y", TAB)

if __name__ == "__main__":
    main()