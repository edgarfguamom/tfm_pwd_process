**Comparación Markov carácter-a-carácter (α=0.5).** Evaluamos *n*=4 y *n*=5 sobre el mismo split de test (total de caracteres puntuados: 467,879).
El modelo con *n*=4 obtuvo **perplejidad 1.000** (frente a 1.000 con *n*=5) y media de log-prob por carácter 0.000000.
En cobertura al mayor tamaño de entrenamiento medido, *n*=4 alcanzó **83.3% (tokens)** y **54.2% (únicos)** vs **63.7%/35.0%** con *n*=5.
Estos resultados son consistentes con el compromiso clásico entre tamaño de contexto y **sparsity**: valores menores de *n* tienden a aumentar cobertura; valores mayores pueden mejorar la predicción local si hay datos suficientes.
Con base en lo anterior, adoptamos **n=4** como baseline reproducible para el resto del estudio.