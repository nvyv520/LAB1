"""regenera todas las figuras y tablas del informe (servicio lab1 de compose.yaml)

para agregar un experimento nuevo: importarlo y sumarlo a la lista de main()
"""

import time
from pathlib import Path

from psi_lab.lab1.experimentos import (fig_constelacion, fig_convolucion, fig_dft,
                                        fig_espectrograma, fig_evaluacion, fig_filtros,
                                        fig_muestreo, fig_busqueda)

FIG = Path("resultados/figuras")
TAB = Path("resultados/tablas")


def _muestreo():
    """fig_muestreo no tiene main(): sus funciones reciben la carpeta de salida"""
    fig_muestreo.tabla_alias(TAB)
    fig_muestreo.figura_muestras_identicas(FIG)
    fig_muestreo.figura_espectros_alias(FIG)
    fig_muestreo.figura_demo_b1(FIG)


def main():
    """ejecuta cada experimento en orden y muestra cuanto tarda"""
    experimentos = [ #(nombre, funcion que lo genera)
        ("Tarea 1: muestreo", _muestreo),
        ("Tarea 2: DFT", fig_dft.main),
        ("Tarea 3: convolucion", fig_convolucion.main),
        ("Tarea 4: filtros FIR", fig_filtros.main),
        ("Caso B: analisis espectral", fig_espectrograma.main),
        ("Caso B: constelacion", fig_constelacion.main),
        ("Caso B: histograma de desfases", fig_busqueda.main),
        ("Caso B: evaluacion", fig_evaluacion.main),
    ]

    for nombre, funcion in experimentos:
        inicio = time.time()
        print(f"== {nombre}")
        funcion() #aqui recien se ejecuta
        print(f"   listo en {time.time() - inicio:.1f} s")
    print("Todas las figuras y tablas quedaron en", FIG, "y", TAB)


if __name__ == "__main__":
    main()