"""Figuras y tablas de filtros FIR por ventana"""

import numpy as np

from .filtros import fir_pasabajos, respuesta_frecuencia

def medir_transicion_atenuacion(h, fs, fc, n=8192):
    """Mide ancho de transicion [Hz], atenuacion en la banda de rechazo [dB] de un pasabajos
    
    n = 8192 puntos: paso fs/(2n) = 0,06 Hz con fs = 1000, suficiente para medir
    la transicion mas angosta (~4,6 Hz) con error < 2 % y no perder la cima de los lobulos
    """
    f, H = respuesta_frecuencia(h, fs, n)
    A = np.abs(H) #magnitud |H(f)|

    #primer minimo de |H| sobre fc
    sobre = np.where(f > fc)[0] #indices de las f mayores que fc
    a = A[sobre]
    es_minimo = (a[1:-1] < a[:-2]) & (a[1:-1] <= a[2:]) #menor q su vecino izq y der
    inicio_rechazo = sobre[np.argmax(es_minimo) + 1] #el primero que cumple

    #delta = el lobulo mas alto de la banda de rechazo
    delta = A[inicio_rechazo:].max()
    atenuacion_db = -20 * np.log10(delta)

    #bordes de la transicion
    f_paso = f[(f < fc) & (A >= 1 - delta)].max() #ultima f que pasa bien
    f_rechazo = f[(f > fc) & (A <= delta)].min() #primera f que rechaza
    return f_rechazo - f_paso, atenuacion_db