"""Figuras y tabla de la constelacion de picos: picos sobre el espectrograma y barrido de vecindad y umbral"""

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from psi_lab.lab1 import config
from psi_lab.lab1.caso_audio import (buscar, constelacion, construir_base, espectrograma,
                                     preprocesar)
from psi_lab.lab1.datos import cargar_audio, descargar_canciones
from psi_lab.lab1.experimentos.fig_evaluacion import agregar_ruido


FIG = Path("resultados/figuras")
TAB = Path("resultados/tablas")
DATOS = Path("data")

VECINDADES = ((11, 5), (21, 11), (31, 15), (41, 21)) #(bins, tramos)
UMBRALES = (5, 10, 15, 20) #dB sobre la mediana


def cargar_canciones(n):
    """mismas canciones que la evaluacion, ya en mono y a config.FS

    PSI_LAB_SINTETICAS=1 usa canciones sinteticas y no descarga nada
    """
    sinteticas = os.environ.get("PSI_LAB_SINTETICAS", "0") == "1"
    rutas = descargar_canciones(DATOS, n, sinteticas=sinteticas)
    return [preprocesar(*cargar_audio(r)) for r in rutas]


def fig_constelacion(x, segundos=10):
    """picos de la constelacion dibujados sobre el espectrograma de los primeros segundos"""
    t, f, S = espectrograma(x[:int(segundos * config.FS)], config.FS)
    picos = constelacion(S)

    S_db = 20 * np.log10(S / S.max() + 1e-12) #relativo al maximo
    fig, ax = plt.subplots(figsize=(10, 4.5))
    malla = ax.pcolormesh(t, f, S_db, shading="auto", vmin=-80, vmax=0, cmap="Greys")
    ax.scatter(t[picos[:, 0]], f[picos[:, 1]], s=10, color="tab:red", label="picos")
    fig.colorbar(malla, ax=ax, label="magnitud [dB]")
    ax.set_title(f"Constelacion: {len(picos) / segundos:.0f} picos/s "
                 f"(vecindad {config.VECINDAD[0]} bins x {config.VECINDAD[1]} tramos, "
                 f"umbral {config.UMBRAL_DB:g} dB)")
    ax.set_xlabel("tiempo [s]")
    ax.set_ylabel("frecuencia [Hz]")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "b3_constelacion.png", dpi=150)
    plt.close(fig)


def barrido(canciones, duracion=2.0, snr_db=0.0, n_fragmentos=40, semilla=0):
    """exactitud, densidad de picos y tamaño de la base para cada vecindad y umbral

    los fragmentos y su ruido son los mismos para todas las combinaciones, asi
    las diferencias vienen solo de la constelacion
    retorna filas [bins, tramos, umbral_db, picos_por_s, hashes_en_base, exactitud]
    """
    rng = np.random.default_rng(semilla)
    largo = int(duracion * config.FS)

    # los espectrogramas no dependen de la vecindad ni del umbral: se calculan una vez
    S_canciones = [espectrograma(c, config.FS)[2] for c in canciones]
    segundos = sum(len(c) for c in canciones) / config.FS

    fragmentos = []
    for _ in range(n_fragmentos):
        i = rng.integers(len(canciones))
        inicio = rng.integers(0, len(canciones[i]) - largo)
        x = agregar_ruido(canciones[i][inicio:inicio + largo], snr_db, rng)
        fragmentos.append((i, espectrograma(x, config.FS)[2]))

    filas = []
    for vecindad in VECINDADES:
        for umbral in UMBRALES:
            picos = [constelacion(S, vecindad, umbral) for S in S_canciones]
            tabla = construir_base(picos)
            aciertos = 0
            for i, S in fragmentos:
                id_, _, _, _ = buscar(tabla, constelacion(S, vecindad, umbral))
                aciertos += id_ == i
            filas.append([vecindad[0], vecindad[1], umbral,
                          round(sum(len(p) for p in picos) / segundos, 1),
                          sum(len(v) for v in tabla.values()),
                          aciertos / n_fragmentos])
    return filas


def fig_barrido(filas, duracion=2.0, snr_db=0.0):
    """mapas de exactitud y de picos por segundo segun vecindad y umbral"""
    exactitud = np.array([f[5] for f in filas]).reshape(len(VECINDADES), len(UMBRALES))
    densidad = np.array([f[3] for f in filas]).reshape(len(VECINDADES), len(UMBRALES))
    etiquetas_v = [f"{b}x{t}" for b, t in VECINDADES]
    # recuadro en los valores de config.py, si estan dentro del barrido
    actual = None
    if tuple(config.VECINDAD) in VECINDADES and config.UMBRAL_DB in UMBRALES:
        actual = (VECINDADES.index(tuple(config.VECINDAD)), UMBRALES.index(config.UMBRAL_DB))

    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, datos, titulo, formato in (
            (ejes[0], 100 * exactitud, f"Exactitud [%] ({duracion:g} s, SNR {snr_db:g} dB)", "{:.0f}"),
            (ejes[1], densidad, "Picos por segundo", "{:.0f}")):
        imagen = ax.imshow(datos, cmap="viridis", aspect="auto")
        for (r, c), valor in np.ndenumerate(datos):
            ax.text(c, r, formato.format(valor), ha="center", va="center",
                    color="white" if valor < datos.max() * 0.6 else "black")
        if actual:
            ax.add_patch(plt.Rectangle((actual[1] - 0.5, actual[0] - 0.5), 1, 1,
                                       fill=False, edgecolor="tab:red", linewidth=2))
        ax.set_xticks(range(len(UMBRALES)), [f"{u} dB" for u in UMBRALES])
        ax.set_yticks(range(len(VECINDADES)), etiquetas_v)
        ax.set_xlabel("umbral sobre la mediana")
        ax.set_ylabel("vecindad (bins x tramos)")
        ax.set_title(titulo)
        fig.colorbar(imagen, ax=ax)
    fig.suptitle("Barrido de la constelacion (recuadro rojo: valores de config.py)")
    fig.tight_layout()
    fig.savefig(FIG / "b3_barrido_constelacion.png", dpi=150)
    plt.close(fig)

    with open(TAB / "b3_barrido_constelacion.csv", "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["vecindad_bins", "vecindad_tramos", "umbral_db",
                           "picos_por_s", "hashes_en_base", "exactitud"])
        escritor.writerows(filas)


def main():
    """crea las carpetas y genera las figuras y la tabla de la constelacion"""
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    n = int(os.environ.get("PSI_LAB_N", "30")) #cantidad de canciones
    canciones = cargar_canciones(n)
    fig_constelacion(canciones[0])
    filas = barrido(canciones)
    fig_barrido(filas)
    print(f"Figuras y tabla de la constelacion ({len(canciones)} canciones) guardadas en",
          FIG, "y", TAB)


if __name__ == "__main__":
    main()
