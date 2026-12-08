# config
# muestreo: todo el audio se lleva a esta frecuencia al preprocesar
FS = 11025

# espectrograma: largo del tramo, salto entre tramos y ventana
N = 2048
H = 512
VENTANA = "hann"

# Vecindad y umbral
VECINDAD = (21, 11)
UMBRAL_DB = 10.0

# cantidad de picos que se emparejan con cada ancla
F = 10

# zonas objetivo
DT_MIN = 1
DT_MAX = 63
DF_MAX = 150