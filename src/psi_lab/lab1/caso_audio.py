"""Caso aplicado · Opción B: reconocimiento por huella acústica ("mini-Shazam").

Flujo: preprocesamiento (mono, anti-aliasing, diezmado a 11025 Hz) ->
espectrograma (STFT) -> constelación de picos -> hashes de pares de picos ->
búsqueda por histograma de desfases -> evaluación.
"""
