"""Figuras y tablas de filtros FIR por ventana"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .filtros import filtrar, fir_pasabajos, respuesta_frecuencia

def medir_transicion_atenuacion(h, fs, fc, n=8192):
    """Mide ancho de transicion [Hz], atenuacion en la banda de rechazo [dB] de un pasabajos

    n = 8192 puntos: paso fs/(2n) = 0,06 Hz con fs = 1000, suficiente para medir
    la transicion mas angosta (~4,6 Hz) con error < 2 % y no perder la cima de los lobulos
    """
    f, H = respuesta_frecuencia(h, fs, n)
    A = np.abs(H) #magnitud |H(f)|

    #primer minimo de |H| sobre fc
    sobre = np.where(f > fc)[0] #indices de las f mayores que fc
    a = A[sobre]
    es_minimo = (a[1:-1] < a[:-2]) & (a[1:-1] <= a[2:]) #menor q su vecino izq y der
    inicio_rechazo = sobre[np.argmax(es_minimo) + 1] #el primero que cumple

    #delta = el lobulo mas alto de la banda de rechazo
    delta = A[inicio_rechazo:].max()
    atenuacion_db = -20 * np.log10(delta)

    #bordes de la transicion
    f_paso = f[(f < fc) & (A >= 1 - delta)].max() #ultima f que pasa bien
    f_rechazo = f[(f > fc) & (A <= delta)].min() #primera f que rechaza
    return f_rechazo - f_paso, atenuacion_db

def figura_tabla_pasabajos(carpeta, fc=100, fs=1000,
                           lista_n=(21, 51, 101, 201),
                           ventanas=("rect", "hann", "hamming")):

    """|H(f)| en dB por n_coef y ventana + tabla de transición y atenuación."""
    carpeta = Path(carpeta)
    (carpeta / "figuras").mkdir(parents=True, exist_ok=True)
    (carpeta / "tablas").mkdir(parents=True, exist_ok=True)

    fig, ejes = plt.subplots(1, len(ventanas), figsize=(13, 4), sharey=True)
    filas = []
    for eje, v in zip(ejes, ventanas): #un panel por ventana
        for n_coef in lista_n: #una curva por N
            h = fir_pasabajos(fc, fs, n_coef, v)
            f, H = respuesta_frecuencia(h, fs)
            eje.plot(f, 20 * np.log10(np.abs(H) + 1e-12), label=f"N = {n_coef}")
            ancho, aten = medir_transicion_atenuacion(h, fs, fc)
            filas.append([v, n_coef, float(round(ancho, 1)),
                          float(round(ancho * n_coef / fs, 2)), float(round(aten, 1))])
        eje.axvline(fc, color="gray", linestyle="--", linewidth=1)  #linea en fc
        eje.set_title(f"Ventana {v}")
        eje.set_xlabel("f [Hz]")
        eje.set_xlim(0, fs / 2)
        eje.set_ylim(-100, 5)
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel("|H(f)| [dB]")
    ejes[0].legend()
    fig.tight_layout()
    fig.savefig(carpeta / "figuras" / "t4_pasabajos_ncoef_ventana.png", dpi=150)
    plt.close(fig)

    with open(carpeta / "tablas" / "t4_pasabajos_ncoef_ventana.csv", "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["ventana", "n_coef", "transicion_Hz",
                           "transicion_x_N_sobre_fs", "atenuacion_dB"])
        escritor.writerows(filas)
    return filas

def figura_chirp(carpeta, fc=100, fs=1000, n_coef=101, duracion=2.0):
    """chirp de 0 a fs/2 filtrado con el pasabajos: muestra donde actua el filtro"""
    carpeta = Path(carpeta)
    (carpeta / "figuras").mkdir(parents=True, exist_ok=True)

    t = np.arange(int(duracion * fs)) / fs
    f_final = fs / 2 #chirp llega hasta nyquist
    x = np.cos(np.pi * f_final * t**2 / duracion) #fase = 2pi integral de f_inst dt
    y = filtrar(x, fir_pasabajos(fc, fs, n_coef, "hamming"))
    t_corte = fc * duracion / f_final  #instante en que el chirp cruza fc

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax1.plot(t, x, linewidth=0.6)
    ax1.set_title(f"Chirp de 0 a {f_final:.0f} Hz (entrada)")
    ax2.plot(t, y, linewidth=0.6, color="tab:red")
    ax2.set_title(f"Salida del pasabajos (fc = {fc} Hz, N = {n_coef}, Hamming)")
    for ax in (ax1, ax2):
        ax.axvline(t_corte, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel("amplitud")
        ax.grid(alpha=0.3)
    ax2.set_xlabel("t [s]")
    eje_f = ax1.secondary_xaxis("top", functions=(lambda tt: tt * f_final / duracion,
                                                  lambda ff: ff * duracion / f_final))
    eje_f.set_xlabel("frecuencia instantánea [Hz]")
    fig.tight_layout()
    fig.savefig(carpeta / "figuras" / "t4_chirp_filtrado.png", dpi=150)
    plt.close(fig)