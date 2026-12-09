"""Prueba de integración del caso de audio: datos sintéticos -> proceso -> métricas."""

import random
import numpy as np
from psi_lab.lab1.caso_audio import (buscar, constelacion, construir_base, espectrograma, indexar, reconocer)

FS = 11025
H = 512

# cancion sinte´tica (notas de 0.25 s, cada una con dos tonos al azar)
def cancion_de_tonos(duracion, semilla):
    random.seed(semilla)
    muestras_nota = int(0.25 * FS)
    n_notas = int(duracion / 0.25)
    t = np.arange(muestras_nota) / FS
    notas = []

    for i in range(n_notas):
        f1 = random.uniform(300, 1500)
        f2 = random.uniform(300, 1500)
        nota = np.sin(2 * np.pi * f1 * t) + 0.7 * np.sin(2 * np.pi * f2 * t)
        notas.append(nota)

    return np.concatenate(notas)

# picos de una señal
def picos_de_señal(x):
    t, f, S = espectrograma(x, FS)
    return constelacion(S)


# base con tres canciones sinteticas de 20 s
def base_tres_canciones():
    canciones = [cancion_de_tonos(20, 0), cancion_de_tonos(20, 1), cancion_de_tonos(20, 2)]
    lista_picos = []
    for x in canciones:
        lista_picos.append(picos_de_señal(x))
    tabla = construir_base(lista_picos)
    return tabla, canciones


def test_reconoce_fragmento_desplazado():
    tabla, canciones = base_tres_canciones()
    #fragmento de 5 s de la cancion 1 que parte en el tramo 150 (aprox 7 s)
    desde = 150 * H
    hasta = desde + 5 * FS
    fragmento = canciones[1][desde:hasta]
    id_, inicio_s, votos, segundo = buscar(tabla, picos_de_señal(fragmento))

    # el error en el inicio debe ser menor que un tramo
    esperado_s = desde / FS
    error_s = abs(inicio_s - esperado_s)

    assert id_ == 1
    assert error_s < H / FS
    assert votos > segundo


def test_reconoce_fragmento_con_ruido():
    tabla, canciones = base_tres_canciones()

    # fragmento de 5 s de la cancion 2
    # 43210 son aprox 3.9 s, no cae al inicio de un tramo
    desde = 43210
    hasta = desde + 5 * FS
    fragmento = canciones[2][desde:hasta]

    # ruido blanco con la misma potencia que la señal
    rng = np.random.default_rng(0)
    potencia = np.mean(fragmento ** 2)
    ruido = rng.normal(0, np.sqrt(potencia), len(fragmento))

    id_, inicio_s, votos, segundo = buscar(tabla, picos_de_señal(fragmento + ruido))

    esperado_s = desde / FS
    error_s = abs(inicio_s - esperado_s)

    assert id_ == 2
    assert error_s < H / FS


def test_cancion_no_esta_en_la_base():
    tabla, _ = base_tres_canciones()
    #una cancion distinta
    otra = cancion_de_tonos(5, 99)
    _, _, votos, _ = buscar(tabla, picos_de_señal(otra))
    assert votos < 5


# reconocer

# mismos tonos pero distinta frec de muestreo
def cancion_de_tonos_fs(duracion, semilla, fs):
    random.seed(semilla)
    muestras_nota = int(0.25 * fs)
    n_notas = int(duracion/0.25)
    t = np.arange(muestras_nota) / fs
    notas = []
    for i in range(n_notas):
        f1 = random.uniform(300, 1500)
        f2 = random.uniform(300, 1500)
        nota = np.sin(2 * np.pi * f1 * t) + 0.7 * np.sin(2 * np.pi * f2 * t)
        notas.append(nota)
    return np.concatenate(notas)


def test_reconocer_desde_audio():
    # canciones a 22050 Hz para que reconocer baje a 11025 Hz
    fs = 22050
    canciones = [cancion_de_tonos_fs(20, 0, fs), cancion_de_tonos_fs(20, 1, fs), cancion_de_tonos_fs(20, 2, fs)]
    base = indexar(canciones, fs)
    desde = 8 * fs
    hasta = desde + 5 * fs
    fragmento = canciones[0][desde:hasta]

    id_cancion, segundo_inicio, puntaje = reconocer(fragmento, fs, base)
    error_s = abs(segundo_inicio - 8)
    assert id_cancion == 0
    assert error_s < H / FS
    assert puntaje > 10



# prueba de integracion
# nivel 1 (desde picos sinteticos hasta metricas)

# cancion falsa (un pico por tramo en un bin al azar)
def picos_falsos(n_tramos, semilla):
    random.seed(semilla)
    picos = []
    for t in range(n_tramos):
        f = random.randint(20, 900)
        picos.append([t, f])
    return picos


# fragmento con ruido 
def fragmento_ruidoso(picos, desde, largo, prob, n_falsos):
    frag = []
    for t, f in picos:
        if desde <= t < desde + largo and random.random() < prob:
            frag.append([t - desde, f])
    for i in range(n_falsos):
        frag.append([random.randint(0, largo - 1), random.randint(20, 900)])
    return frag
 
 
def test_nivel1_exactitud_y_error_desde_picos():
    # base con 5 canciones falsas de 600 tramos (aprox 28s)
    canciones = []
    for semilla in range(5):
        canciones.append(picos_falsos(600, semilla))
    tabla = construir_base(canciones)
    # 4 fragmentos de 110 tramos por cancion, con ruido
    random.seed(123)
    aciertos = 0
    total = 0
    errores = []
    for id_cancion in range(5):
        for desde in [0, 100, 250, 450]:
            frag = fragmento_ruidoso(canciones[id_cancion], desde, 110, 0.7, 30)
            id_, inicio_s, _, _ = buscar(tabla, frag)
            total += 1
            if id_ == id_cancion:
                aciertos += 1
                errores.append(abs(inicio_s - desde * H / FS))
    # metricas de exactitud y error 
    exactitud = aciertos / total
    error_medio = sum(errores) / len(errores)

    assert exactitud >= 0.95
    assert error_medio < H / FS
 