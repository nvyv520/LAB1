import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from psi_lab.lab1.dft import dft, espectro

FIG = Path("resultados/figuras")
FS = 1000

# genera un seno de duracion T, frecuencia f y amplitud A
def _tono(T, f, A=1.0):
    t = np.arange(int(round(T * FS))) / FS
    return A * np.sin(2 * np.pi * f * t)


# mide cuanto demora la dft propia vs la fft al crecer N
def fig_tiempos(reps=5):
    # potencias de 2
    Ns = 2 ** np.arange(4, 13)
    rng = np.random.default_rng(0)
    t_dft, t_np = [], []

    for N in Ns:
        x = rng.standard_normal(N)
        for f, lista in ((dft, t_dft), (np.fft.fft, t_np)):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                f(x)
                ts.append(time.perf_counter() - t0)
            # se usa la mediana para que no se afecte por mediciones raras
            lista.append(np.median(ts))

    p_dft = np.polyfit(np.log2(Ns), np.log2(t_dft), 1)[0] # pendiente
    p_np = np.polyfit(np.log2(Ns), np.log2(t_np), 1)[0]
    plt.figure()
    plt.loglog(Ns, t_dft, "o-", base=2, label=f"dft propia (pendiente {p_dft:.2f})")
    plt.loglog(Ns, t_np, "s-", base=2, label=f"np.fft.fft (pendiente {p_np:.2f})")
    plt.xlabel("N")
    plt.ylabel("tiempo [s]")
    plt.legend()
    plt.grid(True, which="both")
    plt.savefig(FIG / "t2_tiempos_dft.png", dpi=150)
    plt.close()


# para mostarr que dos tonos cercanos se separan con distinta duracion
def fig_resolucion():
    plt.figure()

    for T in (0.25, 0.5, 1, 2):
        f, a = espectro(_tono(T, 50) + _tono(T, 52), FS, ventana="rect")
        plt.plot(f, a, ".-", label=f"T = {T} s (Δf = {1/T:.2f} Hz)")
    
    plt.xlim(40, 62)
    plt.xlabel("f [Hz]")
    plt.ylabel("amplitud")
    plt.legend()
    plt.savefig(FIG / "t2_resolucion.png", dpi=150)
    plt.close()


# compara el espectro con y sin relleno de ceros
def fig_relleno():
    x = _tono(0.25, 50) + _tono(0.25, 52)
    N = len(x)
    plt.figure()
    f, a = espectro(x, FS, ventana="rect")
    plt.plot(f, a, "o", label=f"nfft = N = {N}")

    # el relleno agrega puntos pero no separa mejor los tonos
    f, a = espectro(x, FS, ventana="rect", nfft=8 * N)

    plt.plot(f, a, "-", label=f"nfft = 8N = {8 * N}")
    plt.xlim(30, 72)
    plt.xlabel("f [Hz]")
    plt.ylabel("amplitud")
    plt.legend()
    plt.savefig(FIG / "t2_relleno_ceros.png", dpi=150)
    plt.close()


# compara la fuga espectral de la ventana rectangular y la de hann
def fig_fuga():
    T = 0.487
    x = _tono(T, 50) + _tono(T, 80, 1e-3)
    plt.figure()

    for v in ("rect", "hann"):
        f, a = espectro(x, FS, ventana=v)
        # se pasa a dB para ver el tono debil de 80 Hz
        plt.plot(f, 20 * np.log10(a + 1e-12), label=v)

    plt.xlim(0, 150)
    plt.ylim(-120, 5)
    plt.xlabel("f [Hz]")
    plt.ylabel("amplitud [dB]")
    plt.legend()
    plt.savefig(FIG / "t2_fuga_ventanas.png", dpi=150)
    plt.close()


# crea la carpeta y genera todas las figuras
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_tiempos()
    fig_resolucion()
    fig_relleno()
    fig_fuga()
    print("Figuras de la Tarea 2 guardadas en", FIG)


if __name__ == "__main__":
    main()