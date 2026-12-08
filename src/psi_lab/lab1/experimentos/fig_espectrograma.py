"""Análisis espectral de una canción real (B2): justifica fs = 11 025 Hz."""
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample_poly

from psi_lab.lab1.datos import cargar_audio, descargar_canciones
from psi_lab.lab1.caso_audio import espectrograma

# fs a la que queremos bajar y carpeta de figuras
FS_OBJETIVO = 11025
CARPETA = Path("resultados/figuras")


# carga la cancion, calcula cuanta energia queda bajo 5512,5 Hz y guarda las figuras
def main():
    CARPETA.mkdir(parents=True, exist_ok=True)

    # Cargar y pasar a mono
    # la cancion se toma de datos.py (PSI_LAB_SINTETICAS=1 usa una sintetica)
    sinteticas = os.environ.get("PSI_LAB_SINTETICAS", "0") == "1"
    ruta = descargar_canciones("data", 1, sinteticas=sinteticas)[0]
    x, fs0 = cargar_audio(ruta)
    print("fs original:", fs0, "Hz | duración:", round(len(x) / fs0, 1), "s | forma:", x.shape)
    # si es estereo se promedian los dos canales
    if x.ndim == 2:
        x = x.mean(axis=1)

    # Espectro promedio de potencia a la fs original
    t, f, S = espectrograma(x, fs0)
    # potencia de cada bin promediada en todos los tramos
    P = (S ** 2).mean(axis=1)

    # Energía bajo la Nyquist de 11 025 Hz
    f_nyq = FS_OBJETIVO / 2
    # porcentaje de la potencia total que queda bajo la nyquist
    porcentaje = 100 * P[f <= f_nyq].sum() / P.sum()
    print(f"Energía bajo {f_nyq} Hz: {porcentaje:.2f} %")

    # Figura 1: espectro promedio en dB
    # se normaliza al maximo para que el pico quede en 0 dB
    P_db = 10 * np.log10(P / P.max() + 1e-12)
    plt.figure(figsize=(8, 4))
    plt.plot(f, P_db)
    plt.axvline(f_nyq, color="r", linestyle="--",
                label=f"{f_nyq} Hz ({porcentaje:.2f} % de la energía bajo esta línea)")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Potencia relativa [dB]")
    plt.title(f"Espectro promedio de la canción (fs = {fs0} Hz)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(CARPETA / "b2_espectro_promedio.png", dpi=150)
    plt.close()

    # Figura 2: espectrograma de 30 s a 11 025 Hz
    # se baja la señal a 11025 Hz y se toman los primeros 30 s
    x11 = resample_poly(x, FS_OBJETIVO, fs0)[: 30 * FS_OBJETIVO]
    t2, f2, S2 = espectrograma(x11, FS_OBJETIVO)
    # magnitud en dB relativa al maximo, se muestra solo hasta -80 dB
    S2_db = 20 * np.log10(S2 / S2.max() + 1e-12)
    plt.figure(figsize=(10, 4))
    plt.pcolormesh(t2, f2, S2_db, shading="auto", vmin=-80, vmax=0)
    plt.colorbar(label="Magnitud [dB]")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Frecuencia [Hz]")
    plt.title("Espectrograma (N = 2048, H = 512, Hann, fs = 11 025 Hz)")
    plt.tight_layout()
    plt.savefig(CARPETA / "b2_espectrograma_cancion.png", dpi=150)
    plt.close()

    print("Figuras guardadas en", CARPETA)


if __name__ == "__main__":
    main()