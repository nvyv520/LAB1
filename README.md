# LAB-1-PSI

[![CI](https://github.com/nvyv520/LAB-1-PSI/actions/workflows/ci.yml/badge.svg)](https://github.com/nvyv520/LAB-1-PSI/actions/workflows/ci.yml)
Opción B: Audio: reconocimiento por huella acústica (“mini-Shazam”)

Reconoce un fragmento de un audio usando la constelación de picos del espectrograma y hashes de pares de picos.

## Instalación

Requiere Python 3.12. Las dependencias necesarias se instalan con: 

```bash
pip install -e ".[test]"
```

## Uso

Para correr las pruebas:

```bash
pytest
```

Para revisar el estilo del código:

```bash
ruff check .
```

Para generar las figuras de un experimento:

```bash
python -m psi_lab.lab1.experimentos.fig_dft
```

## Docker

Para correr todas las pruebas:

```bash
docker compose run --rm tests
```

Para generar todas las figuras y tablas del laboratorio (quedan en `resultados/`):

```bash
docker compose run --rm lab1
```

La evaluacion del caso B descarga canciones de FMA (~7,2 GB la primera vez, quedan en `data/`).
Para probar rapido sin descargar:

```bash
PSI_LAB_SINTETICAS=1 docker compose run --rm lab1   # canciones sinteticas
PSI_LAB_N=50 docker compose run --rm lab1           # cantidad de canciones (por defecto 30)
```
## Datos

`datos.py` prepara las canciones. `descargar_canciones(destino, n)` baja `fma_small` una sola vez a `data/_cache` y deja `n` clips de 44,1 kHz en `data/canciones`. La lista es fija: archivos ordenados por nombre y barajados con la semilla 13318, descartando los que no están a 44,1 kHz. Con `sinteticas=True` genera canciones sintéticas sin descargar. `cargar_audio(ruta)` lee WAV (biblioteca estándar) y MP3 (con `ffmpeg`, solo para decodificar) como float64 en [−1, 1].

## Preprocesamiento

Ubicado en `caso_audio.py`. `a_mono` promedia los canales. `remuestrear` filtra con un pasabajos FIR (fc = 0,9·fs_out/2 ≈ 4 961 Hz, 301 coeficientes, ventana Hamming) y diezma de 44 100 a 11 025 Hz (factor 4); sin el filtro, un tono de 8 kHz aparece en 3 025 Hz. `preprocesar` encadena ambos pasos. Los valores están en las constantes `ANTIALIASING_*` de `caso_audio.py`.

## Espectrograma

Ubicado en `caso_audio.py` divide la señal en tramos y aplica una ventana de Hann a cada uno, calculando su espectro con el uso de `np.fft.rfft`.

Usa N = 2048, H = 512 y fs = 11025 Hz

Cuenta con una resolucion en frecuencia de Δf = fs/N ≈ 5,4 Hz, lo cual es suficiente para separar notas cercanas. Cada tramo dura N/fs ≈ 186 ms y el paso entre cada uno es de H/fs ≈ 46 ms

## Constelación

Ubicada en `caso_audio.py`, toma como picos los máximos locales del espectrograma en una vecindad de 21 bins × 11 tramos (≈ 113 Hz × 0,5 s) que superan en 10 dB la mediana del espectrograma en dB. Como el umbral es relativo, el resultado no depende del volumen. Los valores están en `config.py`.

Se generan con `python -m psi_lab.lab1.experimentos.fig_constelacion`:
- `b3_constelacion.png`: picos sobre el espectrograma de los primeros 10 s de una canción
- `b3_barrido_constelacion.png` y `resultados/tablas/b3_barrido_constelacion.csv`: picos por segundo, tamaño de la base y exactitud (fragmentos de 2 s con SNR 0 dB) para 4 vecindades y 4 umbrales


## Huellas y búsqueda

Ubicadas en `caso_audio.py`. Cada pico ancla (t1, f1) se empareja con hasta F = 10 picos (t2, f2) de una zona objetivo de 1 a 63 tramos después (≈ 46 ms a 2,9 s) y a lo más 150 bins de distancia (≈ ±807 Hz). Cada par da el hash `(f1, f2, t2 - t1)`, que se guarda junto a `(id_cancion, t1)` en un diccionario. Para buscar un fragmento se arma, por canción, el histograma de desfases `t_cancion - t_fragmento`: gana la canción con más votos en un mismo desfase, y ese desfase da el segundo de inicio.

| Función | Retorna |
|---|---|
| `huellas(picos, fan_out, dt_min, dt_max, df_max)` | lista de `(hash, t1)`, con `hash = (f1, f2, t2 - t1)` |
| `agregar_cancion(tabla, id_cancion, picos)` | cantidad de hashes agregados a `tabla` |
| `construir_base(lista_picos)` | `tabla`: dict hash -> lista de `(id_cancion, t1)` |
| `desfases_por_cancion(tabla, picos)` | dict id_cancion -> desfases en tramos |
| `buscar(tabla, picos, fs, H)` | `(id, inicio_s, votos, segundo)`, con `id = -1` si no hay coincidencias |
| `picos_de_audio(x, fs)` | picos `(n, 2)` int `(tramo, bin)` del audio |
| `indexar(canciones, fs)` | `tabla` armada desde una lista de audios (el id es la posición) |
| `reconocer(fragmento, fs, base)` | `(id_cancion, segundo_inicio, puntaje)` |

Ejemplo:

```python
from psi_lab.lab1.caso_audio import indexar, reconocer

base = indexar(canciones, fs)
id_cancion, segundo_inicio, puntaje = reconocer(fragmento, fs, base)
```

Se genera con `python -m psi_lab.lab1.experimentos.fig_busqueda`:
- `b5_histograma_desfases.png`: histograma de desfases de la canción correcta vs. una incorrecta

## Parámetros

Los parámetros del caso B están en `src/psi_lab/lab1/config.py` y las funciones los usan como valores por defecto.

| Parámetro | Valor | Uso |
|---|---|---|
| `FS` | 11025 | frecuencia de muestreo después de preprocesar (Hz) |
| `N`, `H` | 2048, 512 | largo y salto de los tramos del espectrograma |
| `VENTANA` | `"hann"` | ventana de cada tramo |
| `VECINDAD` | (21, 11) | vecindad del máximo local (bins, tramos) |
| `UMBRAL_DB` | 10.0 | dB sobre la mediana del espectrograma |
| `F` | 10 | picos emparejados con cada ancla |
| `DT_MIN`, `DT_MAX` | 1, 63 | zona objetivo en tramos |
| `DF_MAX` | 150 | zona objetivo en bins |

## Tarea 1

Se generan con `python -m psi_lab.lab1.experimentos.fig_muestreo`:
- `tabla_tarea1_alias.csv` y `.md`: frecuencia medida con el espectro vs. predicha por `frecuencia_alias` para 3, 7, 13 y 23 Hz con fs = 10 Hz
- `fig_tarea1_muestras_identicas.png`: 3 y 13 Hz dan las mismas muestras; 7 Hz, con signo invertido
- `fig_tarea1_espectros_alias.png`: espectro de las cuatro frecuencias, todas con pico en 3 Hz
- `fig_b1_demo_antialiasing.png`: tono de 8 kHz diezmado sin y con filtro

## Tarea 2

Se generan 4 figuras en `resultados/figuras/`:
- `t2_tiempos_dft.png`: tiempo de la DFT propia vs `np.fft.fft` en log-log
- `t2_resolucion.png`: tonos de 50 y 52 Hz con distintas duraciones (Δf = 1/T)
- `t2_relleno_ceros.png`: relleno con ceros
- `t2_fuga_ventanas.png`: fuga espectral con ventana rectangular vs Hann

## Tarea 3

Se generan con `python -m psi_lab.lab1.experimentos.fig_convolucion`:
- `t3_circular_vs_lineal.png`: convolución lineal vs circular sin relleno con ceros (la cola de la lineal se suma al inicio de la circular)
- `t3_tiempos_convolucion.png` y `resultados/tablas/t3_tiempos_convolucion.csv`: tiempo y cantidad de multiplicaciones de la convolución directa vs vía FFT, según el largo del filtro

## Tarea 4

Se generan con `python -m psi_lab.lab1.experimentos.fig_filtros`:
- `t4_filtros_derivados.png`: pasaaltos, pasabanda y rechazabanda obtenidos desde el pasabajos
- `t4_pasabajos_ncoef_ventana.png` y `resultados/tablas/t4_pasabajos_ncoef_ventana.csv`: |H(f)| en dB para N = 21, 51, 101, 201 y ventanas rect, Hann y Hamming, con ancho de transición y atenuación
- `t4_chirp_filtrado.png`: chirp de 0 a 500 Hz filtrado con el pasabajos (fc = 100 Hz)

## Evaluacion del caso B

Se genera con `python -m psi_lab.lab1.experimentos.fig_evaluacion`: fragmentos de 2, 5 y 10 s en posiciones aleatorias con ruido blanco a SNR de 10, 0 y −5 dB (50 por condición, semilla fija). Reporta exactitud y error en el segundo de inicio en `b6_evaluacion.csv` y `b6_evaluacion.png`.

## Reproducir todo

`python -m psi_lab.lab1.reproducir` (o `docker compose run --rm lab1`) regenera todas las figuras y tablas en `resultados/`.

## Funciones 

| Archivo | Función | Entrada | Salida |
|---|---|---|---|
| `dft.py` | `ventana(N, tipo="rect")` | N: int; tipo: `"rect"`, `"hann"` o `"hamming"` | (N,) float |
| `dft.py` | `dft(x)` | x: (N,) real o complejo | X: (N,) complejo |
| `dft.py` | `idft(X)` | X: (N,) complejo | x: (N,) complejo |
| `dft.py` | `fft(x)` | x: (N,), radix-2 si N es potencia de 2 | X: (N,) complejo |
| `dft.py` | `espectro(x, fs, ventana="rect", nfft=None)` | x: (n,) real; fs en Hz; nfft ≥ n rellena con ceros | `(f, A)`: f en Hz (nfft//2+1,), A amplitud de un lado |
| `caso_audio.py` | `espectrograma(x, fs, N=2048, H=512, ventana="hann")` | x: (n,) mono; fs en Hz; N y H en muestras | `(t, f, S)`: t en s (n_tramos,), f en Hz (N//2+1,), S float64 ≥ 0 (n_bins, n_tramos), magnitud lineal |
| `convolucion.py` | `convolucion_directa(x, h)` | x: (N,), h: (M,), reales o complejos | y: (N+M−1,), convolución lineal por definición |
| `convolucion.py` | `convolucion_fft(x, h, rellenar=True)` | x: (N,), h: (M,); rellenar=False calcula la circular | y: (N+M−1,) lineal, o (max(N, M),) circular; real si las entradas son reales |
| `caso_audio.py` | `constelacion(S, vecindad=(21, 11), umbral=10.0)` | S: (n_bins, n_tramos) de `espectrograma`; vecindad en (bins, tramos); umbral en dB sobre la mediana | picos: (n_picos, 2) int64, columnas (tramo, bin), ordenados por tramo y luego bin |
| `filtros.py` | `fir_pasabajos(fc, fs, n_coef, ventana="hamming")` | fc, fs en Hz (0 < fc < fs/2); n_coef: int; ventana: `"rect"`, `"hann"` o `"hamming"` | h: (n_coef,) float, simétrico, suma 1 |
| `filtros.py` | `fir_pasaaltos(fc, fs, n_coef, ventana="hamming")` | igual que el pasabajos; n_coef **impar** | h: (n_coef,) float |
| `filtros.py` | `fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming")` | f1 < f2 en Hz; fs en Hz; n_coef: int | h: (n_coef,) float |
| `filtros.py` | `fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming")` | f1 < f2 en Hz; n_coef **impar** | h: (n_coef,) float |
| `filtros.py` | `respuesta_frecuencia(h, fs, n=4096)` | h: (M,) float; fs en Hz; n: int | `(f, H)`: f en Hz (n,) de 0 a fs/2; H (n,) complejo |
| `filtros.py` | `filtrar(x, h)` | x: (N,) float; h: (M,) float | y: (N,) float, retardo (M−1)/2 compensado |
| `muestreo.py` | `muestrear(fun, fs, duracion)` | fun: función vectorizada de t en s; fs en Hz; duracion en s | `(t, x)`: float64 (N,), N = round(duracion·fs) |
| `muestreo.py` | `frecuencia_alias(f, fs)` | f, fs en Hz (escalar o arreglo) | frecuencia aparente en [0, fs/2] |
| `caso_audio.py` | `a_mono(x)` | x: (n,) o (n, canales) | (n,) float64 |
| `caso_audio.py` | `remuestrear(x, fs_in, fs_out=11025, h=None)` | x: (n,) mono; fs en Hz; h: FIR pasabajos opcional | (≈ n·fs_out/fs_in,) float64 |
| `caso_audio.py` | `preprocesar(x, fs, h=None, fs_out=11025)` | x: (n,) o (n, canales) | mono a fs_out |
| `datos.py` | `cancion_sintetica(duracion, fs, semilla)` | duracion en s; fs en Hz; semilla: int | x: (n,) float64 en [−1, 1] |
| `datos.py` | `cargar_audio(ruta)` | ruta a WAV o MP3 | `(x, fs)`; x: (n,) o (n, canales) |
| `datos.py` | `descargar_canciones(destino, n, url=FMA_URL, sinteticas=False)` | carpeta; n: int | lista de rutas |
| `caso_audio.py` | `huellas(picos, fan_out=10, dt_min=1, dt_max=63, df_max=150)` | picos: (n_picos, 2) int (tramo, bin) de `constelacion`; zona objetivo en tramos y bins | lista de `(hash, t1)`, hash = `(f1, f2, t2 − t1)` en bins y tramos |
| `caso_audio.py` | `agregar_cancion(tabla, id_cancion, picos)` | tabla: dict; id_cancion: int; picos de la canción | int: hashes agregados; modifica `tabla` |
| `caso_audio.py` | `construir_base(lista_picos)` | lista con los picos de cada canción (el id es la posición) | tabla: dict hash → lista de `(id_cancion, t1)` |
| `caso_audio.py` | `desfases_por_cancion(tabla, picos)` | tabla de `construir_base`; picos del fragmento | dict id_cancion → (k,) int64, desfases t_canción − t_fragmento en tramos |
| `caso_audio.py` | `buscar(tabla, picos, fs=11025, H=512)` | tabla; picos del fragmento; fs en Hz; H en muestras | `(id, inicio_s, votos, segundo)`: id = −1 si no hay coincidencias; inicio en s |
| `caso_audio.py` | `picos_de_audio(x, fs)` | x: (n,) o (n, canales); fs en Hz | picos: (n_picos, 2) int (tramo, bin) |
| `caso_audio.py` | `indexar(canciones, fs)` | lista de audios; fs en Hz | tabla: dict hash → lista de `(id_cancion, t1)` |
| `caso_audio.py` | `reconocer(fragmento, fs, base)` | fragmento: (n,) o (n, canales); fs en Hz; base de `indexar` | `(id_cancion, segundo_inicio, puntaje)` |
