"""Caso aplicado · Opción B: reconocimiento por huella acústica ("mini-Shazam").

Flujo: preprocesamiento (mono, anti-aliasing, diezmado a 11025 Hz) ->
espectrograma (STFT) -> constelación de picos -> hashes de pares de picos ->
búsqueda por histograma de desfases -> evaluación.
"""

import numpy as np
from scipy.ndimage import maximum_filter

from . import filtros
from psi_lab.lab1.dft import ventana as _ventana

# ======================================================================
# §preprocesamiento
# ======================================================================

# Especificación PROVISORIA del anti-aliasing: la definitiva es de I4
# (tabla de la Tarea 4). Cuando llegue, solo cambian estas tres constantes.
ANTIALIASING_FC_REL = 0.9      # fc = ANTIALIASING_FC_REL * fs_out / 2
ANTIALIASING_N_COEF = 301      # impar
ANTIALIASING_VENTANA = "hamming"


def a_mono(x):
    """Convierte audio a mono.

    Parámetros
    ----------
    x : array_like, forma ``(n,)`` o ``(n, canales)``, float.

    Retorna
    -------
    np.ndarray float64 de forma ``(n,)``. Si ``x`` ya es mono se devuelve una
    copia; si es multicanal, el promedio de los canales (conserva el rango
    [-1, 1]).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x.copy()
    if x.ndim == 2:
        return x.mean(axis=1)
    raise ValueError(f"x debe ser 1D o 2D (n, canales); forma recibida {x.shape}")


def _filtro_antialiasing(fs_in, fs_out):
    return filtros.fir_pasabajos(
        ANTIALIASING_FC_REL * fs_out / 2, fs_in, ANTIALIASING_N_COEF,
        ANTIALIASING_VENTANA,
    )


def remuestrear(x, fs_in, fs_out=11025, h=None):
    """Reduce la frecuencia de muestreo de ``x`` de ``fs_in`` a ``fs_out``.

    Primero se filtra con un pasabajos (anti-aliasing) y luego se diezma;
    el orden importa: todo lo que supere fs_out/2 se pliega según
    ``frecuencia_alias``, así que debe eliminarse *antes* de descartar muestras.

    Parámetros
    ----------
    x : array 1D (mono), float.
    fs_in, fs_out : Hz. Requiere ``fs_out <= fs_in``.
    h : array 1D, opcional. Filtro FIR pasabajos, diseñado para ``fs_in``.
        Si es None se diseña con ``filtros.fir_pasabajos`` (I4).

    Retorna
    -------
    np.ndarray float64 mono a ``fs_out`` Hz, con ``ceil(len(x) * fs_out/fs_in)``
    muestras. Si ``fs_in/fs_out`` es entero, se diezma tomando cada M-ésima
    muestra; en otro caso se interpola linealmente la señal ya filtrada (queda
    como mejora posible usar un interpolador de mayor calidad).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("remuestrear espera audio mono (use a_mono antes)")
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError("fs_in y fs_out deben ser > 0")
    if fs_out > fs_in:
        raise ValueError("fs_out > fs_in: solo se admite reducir la frecuencia")
    if fs_out == fs_in:
        return x.copy()

    if h is None:
        h = _filtro_antialiasing(fs_in, fs_out)
    y = filtros.filtrar(x, np.asarray(h, dtype=np.float64))

    razon = fs_in / fs_out
    m = int(round(razon))
    if abs(razon - m) < 1e-9:
        return y[::m].copy()
    n_out = int(np.floor((len(y) - 1) / razon)) + 1
    pos = np.arange(n_out) * razon
    return np.interp(pos, np.arange(len(y)), y)


def preprocesar(x, fs, h=None, fs_out=11025):
    """Etapa 1 del pipeline: audio ``(x, fs)`` -> mono a ``fs_out`` Hz."""
    return remuestrear(a_mono(x), fs, fs_out, h)


# ======================================================================
# §espectrograma
# ======================================================================

# espectrograma (STFT) con el formato del contrato,
# divide la señal en tramos y calcula el espectro de cada uno
def espectrograma(x, fs, N=2048, H=512, ventana="hann"):
    """STFT por tramos

    x: señal mono (n,), fs: Hz, N: largo del tramo, H: salto entre tramos

    Retorna (t, f, S):
      t: (n_tramos,) centro de cada tramo en s
      f: (n_bins,) frecuencia de cada bin en Hz, n_bins = N // 2 + 1
      S: (n_bins, n_tramos) float64 >= 0, magnitud lineal
    """
    x = np.asarray(x, dtype=float)

    # si la señal es mas corta que un tramo se rellena con ceros
    if len(x) < N:
        x = np.concatenate([x, np.zeros(N - len(x))])

    # cuantos tramos completos caben avanzando de a H muestras
    n_tramos = 1 + (len(x) - N) // H
    w = _ventana(N, ventana)

    # una columna por tramo, solo frecuencias positivas
    S = np.empty((N // 2 + 1, n_tramos))
    for m in range(n_tramos):
        # se corta el tramo y se aplica la ventana
        tramo = x[m * H : m * H + N] * w
        S[:, m] = np.abs(np.fft.rfft(tramo))

    # centro de cada tramo en segundos y frecuencia de cada bin en hz
    t = (np.arange(n_tramos) * H + N / 2) / fs
    f = np.arange(N // 2 + 1) * fs / N
    return t, f, S


# constelacion
# valores iniciales: la vecindad y el umbral se ajustan con experimentos
VECINDAD = (21, 11)      # (bins, tramos) -> ~113 Hz x ~0.5 s con fs = 11025, N = 2048, H = 512
UMBRAL_DB = 10.0         # dB sobre la mediana del espectrograma


def constelacion(S, vecindad=VECINDAD, umbral=UMBRAL_DB):
    """Maximos locales del espectrograma por sobre un umbral

    S: (n_bins, n_tramos) float >= 0, magnitud lineal (salida de espectrograma)
    vecindad: (alto en bins, ancho en tramos) de la zona donde el pico debe ser maximo
    umbral: dB que el pico debe superar a la mediana de S

    Retorna picos: (n_picos, 2) int64, (tramo, bin), ordenados por tramo y luego por bin
    """
    S = np.asarray(S, dtype=float)
    if S.ndim != 2:
        raise ValueError("S debe tener forma (n_bins, n_tramos)")

    # en dB el umbral queda relativo al nivel tipico de la cancion,
    # asi no depende del volumen de la grabacion
    S_db = 20 * np.log10(S + 1e-12)
    piso = np.median(S_db)

    # un punto es pico si es el maximo de su vecindad y sobresale del piso
    vecino_max = maximum_filter(S_db, size=vecindad, mode="nearest")
    es_pico = (S_db == vecino_max) & (S_db > piso + umbral)

    bins, tramos = np.nonzero(es_pico)
    picos = np.column_stack([tramos, bins]).astype(np.int64)

    # mismo orden que espera huellas
    return picos[np.lexsort((picos[:, 1], picos[:, 0]))]


# huellas
# cada pico ancla se empareja con picos de una zona posterior
def huellas(picos, fan_out=10, dt_min=1, dt_max=63, df_max=150):
    """Hashes de pares de picos (Wang, 2003)

    picos: (n_picos, 2) int, (tramo, bin), salida de la constelacion
    fan_out: maximo de parejas por ancla
    dt_min, dt_max: zona objetivo en tramos (1 a 63 -> 46 ms a 2.9 s)
    df_max: distancia maxima en bins (150 -> +-807 Hz)

    Retorna una lista de (hash, t1):
        hash: tupla (f1, f2, t2 - t1), con f1 y f2 en bins y t2 - t1 en tramos
        t1: tramo del pico ancla
    """

    picos = np.asarray(picos, dtype=np.int64).reshape(-1, 2)

    # se ordenan por tramo y luego por bin
    picos = picos[np.lexsort((picos[:, 1], picos[:, 0]))]
    m, k = picos[:, 0], picos[:, 1]

    # para cada ancla, desde y hasta que pico cae en la zona objetivo (en tiempo)
    ini = np.searchsorted(m, m + dt_min, side = "left")
    fin = np.searchsorted(m, m + dt_max, side = "right")

    resultado = []
    for i in range(len(m)):
        # candidatos (en tiempo), se filtran por frecuencia y se toman los primeros
        j = np.arange(ini[i], fin[i])
        j = j[np.abs(k[j] - k[i]) <= df_max][:fan_out]

        # el hash solo usa la diferencia de tiempo
        t1, f1 = int(m[i]), int(k[i])
        for t2, f2 in zip(m[j].tolist(), k[j].tolist()):
            resultado.append(((f1, f2, t2 - t1), t1))
    return resultado


# base de huellas: cada hash se guarda junto a (id_cancion, t1) en un diccionario
def agregar_cancion(tabla, id_cancion, picos, **params):
    """ Agrega las huellas de una cancion a la base

    tabla: dict hash -> lista de (id_cancion, t1), se modifica en el lugar
    id_cancion: int, picos: (n_picos, 2) int, (tramo, bin) de la cancion
    params: fan_out, dt_min, dt_max, df_max

    Retorna la cantidad de hashes agregados
    """
    pares = huellas(picos, **params)
    for hash_, t1 in pares:
        tabla.setdefault(hash_, []).append((id_cancion, t1))
    return len(pares)


# arma la base a partir de la constelacion de cada cancion
def construir_base(lista_picos, **params):
    """ lista_picos: lista con los picos de cada cancion, el id es su posicion

    Retorna tabla: dict hash -> lista de (id_cancion, t1)
    """
    tabla = {}
    for id_cancion, picos in enumerate(lista_picos):
        agregar_cancion(tabla, id_cancion, picos, **params)
    return tabla


# busqueda: hashes del fragmento
def desfases_por_cancion(tabla, picos, **params):
    """ Busca en la base los hashes de un fragmento

    tabla: base de huellas, picos: (n_picos, 2) int, (tramo, bin) del fragmento

    Retorna dict id_cancion -> arreglo de desfases t_cancion - t_fragmento en tramos
    """
    desfases = {}
    for hash_, t_frag in huellas(picos, **params):
        for id_cancion, t_cancion in tabla.get(hash_, ()):
            desfases.setdefault(id_cancion, []).append(t_cancion - t_frag)
    return {id_: np.asarray(d, dtype=np.int64) for id_, d in desfases.items()}


def buscar(tabla, picos, fs=11025, H=512, **params):
    """ Identifica un fragmento y el segundo en que empieza

    tabla: base de huellas, picos: (n_picos, 2) int, (tramo, bin) del fragmento
    fs: Hz, H: salto entre tramos

    Retorna (id, inicio_s, votos, segundo):
        id: indice de la cancion coincidente (-1 si no hubo coincidencias)
        inicio_s: segundo de la cancion donde empieza el fragmento
        votos: coincidencias con el mismo desfase de la ganadora
        segundo: votos de la segunda mejor cancion (más parecida)
    """
    desfases = desfases_por_cancion(tabla, picos, **params)

    # si ningun hash coincide, no hay cancion
    if not desfases:
        return -1, float("nan"), 0, 0

    votos, mejor_desf = {}, {}
    for id_cancion, d in desfases.items():
        # histograma de desfases en la cancion
        base = d.min()
        hist = np.bincount(d - base, minlength=2)

        # el fragmento no parte justo en un tramo, asi que sus votos se reparten entre
        # dos desfases vecinos
        pares = hist + np.concatenate([hist[1:], [0]])
        i = int(np.argmax(pares))
        votos[id_cancion] = int(pares[i])

        # desfase estimado (promedio de los dos vecinos)
        n0, n1 = hist[i], (hist[i + 1] if i + 1 < len(hist) else 0)
        mejor_desf[id_cancion] = base + i + n1 / (n0 + n1)

    # gana la cancion con mas votos
    orden = sorted(votos, key=votos.get, reverse=True)
    ganador = orden[0]
    segundo = votos[orden[1]] if len(orden) > 1 else 0

    # desfase en tramos (a segundos)
    inicio = mejor_desf[ganador] * H / fs
    return ganador, float(inicio), votos[ganador], segundo



# reconocer

#picos de un audio: todo lo anterior a las huellas
def picos_de_audio(x, fs):
    """ Preprocesa el audio, calcula su espectrograma y saca la constelacion

    x: audio (n, ) o (n, canales), fs: Hz

    Retorna picos: (n_picos, 2) int, (tramo, bin)
    """
    # mono y a 11025 Hz
    y = preprocesar(x, fs)

    # espectrograma y maximos locales
    t, f, S = espectrograma(y, 11025)
    return constelacion(S)


# indexar
def indexar(canciones, fs):
    """ canciones: lista de audios, el id de cada cancion es su posicion
    fs: Hz de los audios

    Retorna tabla: dict hash -> lista de (id_cancion, t1)
    """
    lista_picos = []
    for x in canciones:
        lista_picos.append(picos_de_audio(x, fs))
    return construir_base(lista_picos)


# reconocer de que cancion es un fragmento y en que segundo empieza
def reconocer(fragmento, fs, base):
    """ fragmento: audio (n, ) o (n, canales), fs: Hz, base: tabla de indexar

    Retorna (id_cancion, segundo_inicio, puntaje):
        id_cancion: indice de la cancion reconocida (-1 si no hay coincidencias)
        segundo_inicio: segundo de la cancion donde empieza el fragmento
        puntaje: coincidencias con el mismo desfase
    """
    picos = picos_de_audio(fragmento, fs)
    id_cancion, inicio_s, votos, _ = buscar(base, picos)
    return id_cancion, inicio_s, votos