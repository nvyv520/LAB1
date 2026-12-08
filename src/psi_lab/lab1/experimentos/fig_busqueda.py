import os
import random
import matplotlib.pyplot as plt
import numpy as np
from psi_lab.lab1.caso_audio import desfases_por_cancion, indexar, picos_de_audio

FS = 11025
H = 512

# notas (en Hz), ya que todas las canciones usan las mismas, puede haber coincidencias aleatorias con canciones incorrectas
NOTAS = [262, 294, 330, 349, 392, 440, 494, 523, 587, 659, 698, 784, 880, 988]

# cancion sintetica con notas de 0.25 s usando dos tonos de NOTAS
def cancion_de_tonos(duracion, semilla):
    random.seed(semilla)
    t = np.arange(int(0.25 * FS)) / FS
    notas = []
    for i in range(int(duracion / 0.25)):
        f1 = random.choice(NOTAS)
        f2 = random.choice(NOTAS)
        nota = np.sin(2 * np.pi * f1 * t) + 0.7 * np.sin(2 * np.pi * f2 * t)
        notas.append(nota)
    return np.concatenate(notas)


# histograma de desfases en cancion correcta y en cancion incorrecta
def main():
    canciones = [cancion_de_tonos(20, 0), cancion_de_tonos(20, 1), cancion_de_tonos(20, 2)]
    base = indexar(canciones, FS)

    #fragmento de 5 s de la cancion 0 que parte a los 8 s
    fragmento = canciones[0][8 * FS:13 * FS]

    # ruido blanco a 0 dB
    random.seed(0)
    potencia = np.mean(fragmento ** 2)
    ruido = []
    for i in range(len(fragmento)):
        ruido.append(random.gauss(0, np.sqrt(potencia)))
    fragmento = fragmento + np.array(ruido)
    desfases = desfases_por_cancion(base, picos_de_audio(fragmento, FS))

    # desfases de tramos a segundos
    correcta = np.array(desfases.get(0, [])) * H / FS
    incorrecta = np.array(desfases.get(1, [])) * H / FS

    # un intervalo por tramo
    bordes = np.arange(-5, 20, H /FS)

    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    ejes[0].hist(correcta, bins=bordes, histtype="step", color="tab:blue")
    ejes[0].set_title("cancion correcta (inicio real: 8 s)")
    ejes[1].hist(incorrecta, bins=bordes, histtype="step", color="tab:gray")
    ejes[1].set_title("cancion incorrecta")
    ejes[0].set_ylabel("coincidencias")
    ejes[0].set_xlabel("t_cancion - t_fragmento (en segundos)")
    ejes[1].set_xlabel("t_cancion - t_fragmento (en segundos)")
    fig.tight_layout


    # guardar en resultados/figuras
    os.makedirs("resultados/figuras", exist_ok=True)
    fig.savefig("resultados/figuras/b5_histograma_desfases.png", dpi=150)
    print("Figura B5 guardada en resultados/figuras")


if __name__ == "__main__":
    main()