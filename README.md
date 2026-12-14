# RCC-AME

Red Convolucional Compacta con Análisis Multirresolución de Envolventes para detectar anomalías acústicas en bombas industriales. Este repositorio contiene el código para entrenar desde cero. Los audios, pesos y resultados se mantienen fuera del repositorio.

## Arquitectura

El sistema requiere el identificador conocido de la bomba. Calcula el espectro de la envolvente por banda y normaliza las características respecto a los sonidos normales de cada identificador.

| Rama | Entrada | Filtros Conv1D | Promedio global |
| --- | --- | --- | --- |
| Fina | 513 × 5 | 16, 24, 24 | 24 valores |
| Ancha | 65 × 8 | 16, 24, 24 | 24 valores |

La concatenación de 48 valores alimenta una capa densa de 24 neuronas y una salida escalar. La red tiene 9 665 parámetros entrenables. Un valor alto indica mayor incompatibilidad entre el sonido y el identificador declarado.

## Preparación

Utilice Python 3.10 de 64 bits en un entorno virtual nuevo. La implementación se desarrolló para CPU. Instale las dependencias con `python -m pip install -r requirements.txt`.

Descargue por separado el conjunto público de desarrollo [DCASE 2020 Task 2](https://zenodo.org/records/3678171), categoría Pump. Extraiga los WAV sin modificar sus nombres. La carpeta indicada en `--datos` debe contener `train` y `test`. Se esperan grabaciones mono a 16 kHz de 10 segundos correspondientes a los identificadores 00, 02, 04 y 06.

## Entrenamiento y evaluación

Ejemplo de una ejecución independiente con una semilla de ejemplo. El directorio de salida debe ser nuevo.

```bash
python entrenar.py --datos datos/pump --salida runs/ejemplo --semillas 37 --epocas 50
```

Para repetir el entrenamiento desde cero con varias semillas, escriba los enteros separados por espacios después de `--semillas`. Cada semilla produce una subcarpeta independiente.

El programa ordena los archivos y reserva el 10 % de los normales por identificador, redondeado hacia arriba, con la semilla fija de partición 2026. Usa 3 012 audios normales para el ajuste y 337 para validación. Forma pares compatibles e incompatibles de audio e identificador. Optimiza la entropía cruzada binaria ponderada con Adam, tasa de aprendizaje 0.001 y lotes de 128 pares.

Se evalúa la última época con 400 audios normales y 456 anómalos. El AUC y el pAUC estandarizado con tasa máxima de falsos positivos de 0.10 se promedian por igual entre los cuatro identificadores. Para las decisiones binarias, el umbral por identificador es el percentil 90 de los puntajes normales de validación.

## Archivos

- `envolventes.py` reconstruye la partición y extrae las características acústicas.
- `red.py` define la arquitectura, los pares y el puntaje de anomalía.
- `experimento.py` entrena y guarda localmente el historial, pesos, métricas, tiempos y predicciones.
- `entrenar.py` permite configurar y ejecutar el experimento.

## Licencia

El código conserva la licencia GNU GPL v3 incluida en LICENSE. Los datos se rigen por las condiciones de su fuente original.
