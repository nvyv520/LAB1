"""Figuras y tabla de la Tarea 1 y demo B1 (I1).

Formato del contrato: ``def figura_x(dir_salida) -> Path``.

Sin ``np.fft`` ni ``scipy`` (solo se permiten en pruebas): el espectro sale de
``dft.espectro`` (I2) cuando existe; mientras no, se usa una DFT matricial
propia de NumPy (``_dft_lado``), que se puede borrar cuando llegue ``espectro``.
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..muestreo import frecuencia_alias, muestrear  # noqa: E402

FS_TABLA = 10.0
FRECUENCIAS_TABLA = (3, 7, 13, 23)


# ------------------------------------------------------------------ espectro
def _dft_lado(x, fs):
    """DFT directa de un lado (O(N²), solo para N pequeños). -> (freqs, amp)."""
    n = len(x)
    k = np.arange(n // 2 + 1)
    w = np.exp(-2j * np.pi * np.outer(k, np.arange(n)) / n)
    return k * fs / n, np.abs(w @ x)


def _espectro(x, fs, ventana="rect"):
    try:
        from ..dft import espectro
        return espectro(x, fs, ventana)
    except (ImportError, NotImplementedError):
        v = np.hanning(len(x)) if ventana == "hann" else 1.0
        return _dft_lado(x * v, fs)


def _pico(x, fs, ventana="rect"):
    f, a = _espectro(x, fs, ventana)
    return float(f[int(np.argmax(a))])


# --------------------------------------------------------------------- tabla
def tabla_alias(dir_salida) -> Path:
    """Tabla medida vs. predicha para 3, 7, 13, 23 Hz con fs = 10 Hz (CSV + MD)."""
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    filas = []
    for f in FRECUENCIAS_TABLA:
        _, x = muestrear(lambda t: np.sin(2 * np.pi * f * t), FS_TABLA, 10.0)
        pred = frecuencia_alias(f, FS_TABLA)
        med = _pico(x, FS_TABLA)
        filas.append((f, round(f / FS_TABLA), pred, med, abs(med - pred)))
    ruta = dir_salida / "tabla_tarea1_alias.csv"
    with open(ruta, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["f_Hz", "k_mas_cercano", "predicha_Hz", "medida_Hz", "error_Hz"])
        w.writerows(filas)
    md = ["| f (Hz) | predicha (Hz) | medida (Hz) | error (Hz) |", "|---|---|---|---|"]
    md += [f"| {f} | {p:.2f} | {m:.2f} | {e:.2f} |" for f, _, p, m, e in filas]
    ruta.with_suffix(".md").write_text("\n".join(md) + "\n")
    return ruta


# ------------------------------------------------------------------- figuras
def figura_muestras_identicas(dir_salida) -> Path:
    """3 Hz y 13 Hz dan muestras idénticas a fs = 10 Hz; 7 Hz, con signo invertido."""
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    dur = 1.0
    tc = np.linspace(0, dur, 2000)
    t, x3 = muestrear(lambda t: np.sin(2 * np.pi * 3 * t), FS_TABLA, dur)
    _, x7 = muestrear(lambda t: np.sin(2 * np.pi * 7 * t), FS_TABLA, dur)
    colores = {3: "#1f77b4", 13: "#d62728", 7: "#2ca02c"}
    fig, axs = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    for ax, frecs, muestras, nombre in ((axs[0], (3, 13), x3, "3 y 13 Hz"),
                                        (axs[1], (3, 7), x7, "7 Hz")):
        for f in frecs:
            ax.plot(tc, np.sin(2 * np.pi * f * tc), color=colores[f], lw=1,
                    alpha=0.7, label=f"sin(2π·{f}·t)")
        ax.stem(t, muestras, linefmt="k-", markerfmt="ko", basefmt=" ",
                label=f"muestras de {nombre} a 10 Hz")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_ylim(-1.15, 1.9)
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.set_ylabel("amplitud")
    axs[0].set_title("3 Hz y 13 Hz: mismas muestras (13 = 3 + fs)")
    axs[1].set_title("7 Hz: mismas muestras con signo invertido (7 = fs − 3)")
    axs[1].set_xlabel("t (s)")
    fig.tight_layout()
    ruta = dir_salida / "fig_tarea1_muestras_identicas.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def figura_espectros_alias(dir_salida) -> Path:
    """Espectro de 3, 7, 13 y 23 Hz muestreadas a 10 Hz: todos con pico en 3 Hz."""
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for ax, f in zip(axs, FRECUENCIAS_TABLA):
        _, x = muestrear(lambda t: np.sin(2 * np.pi * f * t), FS_TABLA, 10.0)
        fr, a = _espectro(x, FS_TABLA)
        ax.stem(fr, a / a.max(), basefmt=" ")
        ax.axvline(frecuencia_alias(f, FS_TABLA), color="r", ls="--",
                   label="frecuencia_alias")
        ax.set_title(f"f = {f} Hz")
        ax.set_xlabel("Hz")
    axs[0].set_ylabel("|X| normalizado")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    ruta = dir_salida / "fig_tarea1_espectros_alias.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def figura_demo_b1(dir_salida) -> Path:
    """Demo B1: tono de 8 kHz a 44,1 kHz diezmado a 11 025 Hz.

    Sin anti-aliasing aparece en 3 025 Hz (= |8000 − 11025|); con el pasabajos
    desaparece. El panel con filtro requiere ``filtros.fir_pasabajos`` (I4) y se
    omite con un aviso mientras no exista.
    """
    from ..caso_audio import remuestrear

    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    fs_in, fs_out, f0, n = 44100, 11025, 8000, 4096
    _, x = muestrear(lambda t: np.sin(2 * np.pi * f0 * t), fs_in, n / fs_in)

    paneles = [("Original (44 100 Hz)", x, fs_in),
               ("Diezmado ×4 SIN filtro", x[::4], fs_out)]
    try:
        paneles.append(("Filtro pasabajos + diezmado ×4", remuestrear(x, fs_in, fs_out), fs_out))
    except NotImplementedError:
        warnings.warn("figura_demo_b1: filtros.fir_pasabajos aún no existe; "
                      "se omite el panel con anti-aliasing")

    fig, axs = plt.subplots(1, len(paneles), figsize=(4.4 * len(paneles), 3.4))
    ref = None
    for ax, (titulo, y, fs) in zip(np.atleast_1d(axs), paneles):
        y = y[: 2048 if fs == fs_in else 512]
        f, a = _espectro(y, fs, "hann")
        a = a / len(y)  # normaliza por N: ventanas de largo distinto son comparables
        ref = ref or a.max()
        ax.plot(f, a / ref)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Hz")
        ax.set_ylim(0, 1.1)
    np.atleast_1d(axs)[0].set_ylabel("|X| (rel. al original)")
    np.atleast_1d(axs)[0].axvline(f0, color="r", ls="--", lw=0.8)
    np.atleast_1d(axs)[1].axvline(frecuencia_alias(f0, fs_out), color="r", ls="--", lw=0.8)
    np.atleast_1d(axs)[1].annotate(f"{frecuencia_alias(f0, fs_out):.0f} Hz (alias)",
                                   (frecuencia_alias(f0, fs_out), 1.0), xytext=(8, -4),
                                   textcoords="offset points", fontsize=8, color="r")
    fig.tight_layout()
    ruta = dir_salida / "fig_b1_demo_antialiasing.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


FIGURAS = (tabla_alias, figura_muestras_identicas, figura_espectros_alias, figura_demo_b1)
