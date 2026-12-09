"""Figuras y tabla de la convolucion directa y por FFT"""

import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft


FIG = Path("resultados/figuras")
TAB = Path("resultados/tablas")


def fig_circular_vs_lineal(n_x=50, n_h=25):
    """convolucion lineal correcta vs la circular que sale si no se rellena con ceros"""
    n = np.arange(n_x)
    x = np.zeros(n_x)
    x[30:] = 1.0 #pulso al final, asi la salida sigue despues de n_x y la cola es grande
    h = np.exp(-np.arange(n_h) / 6) #respuesta que decae

    lineal = convolucion_directa(x, h) #largo n_x + n_h - 1
    circular = convolucion_fft(x, h, rellenar=False) #largo n_x
    cola = n_h - 1 #muestras que no caben en n_x y se dan la vuelta

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.stem(np.arange(len(lineal)), lineal, basefmt=" ")
    ax1.axvspan(n_x - 0.5, len(lineal) - 0.5, color="tab:orange", alpha=0.2,
                label=f"cola (n >= {n_x})")
    ax1.set_title(f"Lineal con relleno de ceros: largo {len(lineal)} = {n_x} + {n_h} - 1")
    ax1.legend()

    ax2.stem(n, circular, linefmt="tab:red", markerfmt="o", basefmt=" ", label="circular")
    ax2.plot(n, lineal[:n_x], "k.", markersize=5, label="lineal (primeras muestras)")
    ax2.axvspan(-0.5, cola - 0.5, color="tab:orange", alpha=0.2,
                label="aqui se suma la cola")
    ax2.set_title(f"Sin relleno: circular de largo {n_x}, la cola se suma al comienzo")
    ax2.set_xlabel("n [muestras]")
    ax2.legend()

    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "t3_circular_vs_lineal.png", dpi=150)
    plt.close(fig)


def _tiempo(funcion, x, h, reps):
    # el minimo de varias repeticiones es el menos afectado por otros procesos
    tiempos = []
    for _ in range(reps):
        inicio = time.perf_counter()
        funcion(x, h)
        tiempos.append(time.perf_counter() - inicio)
    return min(tiempos)


def _operaciones(n_x, n_h):
    """multiplicaciones reales de cada metodo

    directa: n_x * n_h
    fft: 3 FFT radix-2 de largo L (dos de ida y una de vuelta) con (L/2) log2(L)
    productos complejos cada una, mas L productos punto a punto; cada producto
    complejo son 4 multiplicaciones reales
    """
    L = 1 << (n_x + n_h - 2).bit_length()
    directa = n_x * n_h
    fft = 4 * (3 * (L // 2) * np.log2(L) + L)
    return directa, fft


def fig_tiempos(n_x=4096, largos=2 ** np.arange(2, 13), reps=3, semilla=0):
    """tiempo medido y operaciones de ambas convoluciones segun el largo del filtro"""
    rng = np.random.default_rng(semilla)
    x = rng.standard_normal(n_x)
    filas = []
    for n_h in largos:
        h = rng.standard_normal(n_h)
        t_dir = _tiempo(convolucion_directa, x, h, reps)
        t_fft = _tiempo(convolucion_fft, x, h, reps)
        op_dir, op_fft = _operaciones(n_x, int(n_h))
        filas.append([int(n_h), t_dir * 1e3, t_fft * 1e3, int(op_dir), int(op_fft)])

    m = np.array([f[0] for f in filas])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.loglog(m, [f[1] for f in filas], "o-", label="directa")
    ax1.loglog(m, [f[2] for f in filas], "s-", label="FFT propia")
    ax1.set_title(f"Tiempo medido (len(x) = {n_x})")
    ax1.set_ylabel("tiempo [ms]")

    ax2.loglog(m, [f[3] for f in filas], "o-", label="directa: N·M")
    ax2.loglog(m, [f[4] for f in filas], "s-", label="FFT: 4(3·(L/2)·log2 L + L)")
    # primer largo desde el que la FFT necesita menos multiplicaciones
    cruce = next((f[0] for f in filas if f[4] < f[3]), None)
    if cruce is not None:
        ax2.axvline(cruce, color="gray", linestyle="--", linewidth=1,
                    label=f"FFT conviene desde M = {cruce}")
    ax2.set_title("Multiplicaciones reales")
    ax2.set_ylabel("multiplicaciones")

    for ax in (ax1, ax2):
        ax.set_xlabel("largo del filtro M [muestras]")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "t3_tiempos_convolucion.png", dpi=150)
    plt.close(fig)

    with open(TAB / "t3_tiempos_convolucion.csv", "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["largo_filtro", "directa_ms", "fft_ms",
                           "mult_directa", "mult_fft"])
        escritor.writerows([[f[0], round(f[1], 3), round(f[2], 3), f[3], f[4]] for f in filas])
    return filas


def main():
    """crea las carpetas y genera las figuras y la tabla de la Tarea 3"""
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    fig_circular_vs_lineal()
    fig_tiempos()
    print("Figuras y tabla de la Tarea 3 guardadas en", FIG, "y", TAB)


if __name__ == "__main__":
    main()
