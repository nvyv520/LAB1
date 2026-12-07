import random

from psi_lab.lab1.caso_audio import (agregar_cancion, buscar, construir_base, desfases_por_cancion, huellas)

FS, H = 11025, 512

# ccancion falsa
def cancion_falsa(n_tramos, semilla):
    random.seed(semilla)
    picos = []
    for t in range(n_tramos):
        f = random.randint(20, 900)
        picos.append([t, f])
    return picos

# fragmento
def fragmento(picos, desde, hasta):
    frag = []
    for t, f in picos:
        if desde <= t < hasta:
            frag.append([t - desde, f])
    return frag
 
 # base con tres canciones falsas de 600 tramos
def base_tres_canciones():
    canciones = []
    for semilla in range(3):
        canciones.append(cancion_falsa(600, semilla))
    tabla = construir_base(canciones)
    return tabla, canciones


# huellas

def test_hash_es_f1_f2_dt():
    # un ancla (t1, f1) = (0, 100) y un pico (t2, f2) = (3, 120)
    picos = [[0, 100], [3, 120]]
    pares = huellas(picos)
    assert pares == [((100, 120, 3), 0)]

def test_ancla_hasta_F_picos():
    # el ancla tiene 4 picos, pero con F = 2 solo se usan los 2 primeros
    picos = [[0, 100], [1, 101], [2, 102], [3, 103], [4, 104]]
    pares = huellas(picos, fan_out=2)

    del_ancla = []
    for hash_, t1 in pares:
        if t1 == 0:
            del_ancla.append(hash_)

    assert del_ancla == [(100, 101, 1), (100, 102, 2)]

def test_solo_picos_de_la_zona_objetivo():
    # zona: de 1 a 10 tramos despues y a lo mas 50 bins de distancia
    ancla = [0, 100]
    mismo_tramo = [0, 120]
    muy_tarde = [20, 100]
    muy_lejos_en_f = [5, 300]
    picos = [ancla, mismo_tramo, muy_tarde, muy_lejos_en_f]

    pares = huellas(picos, dt_min=1, dt_max=10, df_max=50)
    assert pares == []

def test_sin_picos_no_hay_huellas():
    pares = huellas([])
    assert pares == []

# base

def test_base_guarda_id_y_t1():
    tabla = {}
    picos = [[0, 100], [3, 120]]
    agregar_cancion(tabla, 7, picos)

    # hash (f1, f2, t2 - t1) -> lista de (id_cancion, t1)
    assert tabla == {(100, 120, 3): [(7, 0)]}

def test_mismo_hash_en_dos_canciones():
    # dos canciones con el mismo par de picos, en tiempos ddistintos
    cancion0 = [[0, 100], [3, 120]]
    cancion1 = [[10, 100], [13, 120]]
    tabla = construir_base([cancion0, cancion1])

    assert tabla[(100, 120, 3)] == [(0, 0), (1, 10)]


#busqueda

def test_encuentra_cancion_y_segundo_de_inicio():
    tabla, canciones = base_tres_canciones()

    # fragmentos de la cancion 1 que parten en distintos tramos
    for desde in [0, 50, 200, 400]:
        frag = fragmento(canciones[1], desde, desde + 110)
        id_, inicio_s, votos, segundo = buscar(tabla, frag)

        assert id_ == 1
        assert abs(inicio_s - desde * H / FS) < H / FS
        assert votos > segundo


def test_histograma_de_desfases():
    tabla, canciones = base_tres_canciones()
    frag = fragmento(canciones[0], 120, 230)
    desfases = desfases_por_cancion(tabla, frag)

    # histograma de t_cancion - t_fragmento en la cancion 0
    histograma = {}
    for d in desfases[0]:
        if d in histograma:
            histograma[d] = histograma[d] + 1
        else:
            histograma[d] = 1
    # el desfase con mas coincidencias es 120
    mejor = max(histograma, key=histograma.get)
    assert mejor == 120


def test_encuentra_con_picos_perdidos():
    tabla, canciones = base_tres_canciones()
    frag = fragmento(canciones[2], 300, 410)

    # el ruido borra mas o menos la mitad de los picos
    random.seed(1)
    quedan = []
    for pico in frag:
        if random.random() < 0.5:
            quedan.append(pico)

    id_, inicio_s, votos, segundo = buscar(tabla, quedan)
    assert id_ == 2
    assert abs(inicio_s - 300 * H / FS) < H / FS


def test_sin_coincidencias():
    tabla = construir_base([cancion_falsa(100, 0)])
    id_, inicio_s, votos, segundo = buscar(tabla, [])

    assert id_ == -1
    assert votos == 0


