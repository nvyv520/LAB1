"""evaluacion del reconocedor de audio: exactitud y error en el segundo de inicio"""

import numpy as np

def agregar_ruido(x, snr_db, rng):
    """suma ruido blanco gaussiano a x con la SNR pedida (en dB)"""
    p_signal = np.mean(x**2) #potencia de la señal
    p_ruido = p_signal / 10 ** (snr_db / 10) #despeje de SNR = 10 log10(Ps/Pr)
    ruido = rng.standard_normal(len(x)) * np.sqrt(p_ruido) #sigma = raiz de la potencia
    return x + ruido