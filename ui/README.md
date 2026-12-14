# UI para probar el recomendador

App web local (Streamlit) para escribir una consulta, ver el top de jugadores y
una explicación de qué entendió el parser y por qué rankeó así.

## Correr

Desde la raíz del proyecto:

```powershell
uv run --group ui streamlit run ui/app.py
```

Se abre en http://localhost:8501. Para cortarla: `Ctrl+C` en la terminal.

Si `uv` todavía no instaló el grupo `ui`, el primer `uv run --group ui …` lo hace solo.

## Qué muestra

**Pestaña "Buscar por descripción"**

1. **Qué entendí**: filtros (posición, liga, minutos, edad) y, por cada criterio,
   de qué parte del texto salió, si fue por palabra clave o por embeddings
   (con la similitud), por qué es alto o bajo (negación) y si tiene peso ×2.
   También lo que no entendió y los pedidos que no se pueden medir.
2. **Cómo rankeé**: tamaño del pool, contra quién se calcula el percentil y la
   fórmula del score.
3. **Top N**: tabla con el score, el valor y el percentil de cada criterio, más
   una explicación desplegable por jugador (puntos fuertes y débiles).

**Pestaña "Jugadores parecidos"**: similitud coseno sobre 27 features de estilo.

**Barra lateral**: parser (hybrid/keyword/embedding), media geométrica o
aritmética, percentil contra todo el pool o contra su mismo rol, minutos mínimos
y cantidad de resultados. Arranca con los valores de `config/settings.yaml`.

## Archivos

- `app.py`: la interfaz. Solo llama al código de `src/scouting`, no recalcula nada.
- `explain.py`: traduce el `QueryIntent` y el ranking a texto en castellano.

Si cambiás `config/feature_catalog.yaml`, reiniciá la app (el catálogo y el
parser quedan cacheados).
