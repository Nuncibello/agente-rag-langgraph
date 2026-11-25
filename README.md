# agente-rag-langgraph

Agente de soporte hecho con **LangGraph**, **RAG sobre pgvector** y **derivación a una persona**, en **TypeScript**.
Responde preguntas usando solo los documentos del negocio, cita la fuente y, si no encuentra contexto suficiente, deriva en vez de inventar.

Es un proyecto chico de práctica: lleva a LangGraph y pgvector los mismos patrones que uso en producción
en un agente de ventas por WhatsApp (clasificación de intención, respuestas basadas en datos reales y derivación a humano).

## El grafo

```
START → clasificar ─┬─ pide un humano ───────────────────→ derivar → END
                    └─ pregunta → recuperar ─┬─ sin contexto útil → derivar → END
                                             └─ con contexto → responder → END
```

- **Estado tipado** con `Annotation`: pregunta, intención, fragmentos, respuesta, fuentes e historial.
- **Aristas condicionales**: el camino depende de la intención y de si la recuperación supera un umbral de similitud.
- **Memoria multi-turno** con un checkpointer: cada conversación (`thread_id`) conserva su historial, separado de las demás.
- **Sin alucinar por diseño**: si ningún fragmento supera el umbral, el modelo ni siquiera se llama para responder.

## RAG con pgvector

- Los documentos se parten por párrafos, se vectorizan y se guardan en PostgreSQL con la extensión `vector`.
- Búsqueda por distancia coseno (`<=>`) con índice **HNSW**.
- **Separación por tenant** en la consulta: un negocio nunca recupera fragmentos de otro.

## Pruebas y evaluación

```bash
npm install
npm test
```

Las pruebas corren contra **pgvector real** (PGlite, PostgreSQL embebido) sin levantar servicios ni usar claves de API:
el modelo de lenguaje y los embeddings se reemplazan por dobles deterministas a través de las interfaces de `src/ports.ts`.

Qué verifican:

- **Evaluación de recuperación**: 8 preguntas con su documento esperado; la prueba falla si el acierto baja del 85%.
- Respuesta con contexto y cita de la fuente.
- Derivación cuando no hay contexto, sin llamar al modelo.
- Derivación directa si la persona pide un humano, sin buscar.
- Aislamiento entre tenants.
- Memoria entre turnos y separación entre conversaciones.

**Límite de estas pruebas:** cubren el grafo, la base y la lógica de decisión. No cubren la calidad de las respuestas
de un modelo real ni la integración con Gemini (`src/providers.ts`), que necesita una clave de API para ejecutarse.
El umbral de similitud depende del modelo de embeddings y hay que calibrarlo con datos reales.

## Uso con Gemini y PostgreSQL

```bash
docker compose up -d          # PostgreSQL 16 con pgvector
cp .env.example .env          # completar GOOGLE_API_KEY
export $(cat .env | xargs)
npm run ingest -- docs/*.md
npm run ask -- "¿Desde qué monto el envío es gratis?"
```

Los nombres de los modelos se configuran en `.env`; conviene revisar los vigentes en la documentación de Gemini.

## Estructura

| Archivo | Qué hace |
| --- | --- |
| `src/graph.ts` | El grafo de LangGraph: nodos, aristas condicionales y memoria |
| `src/store.ts` | Esquema, fragmentación, ingesta y búsqueda con pgvector |
| `src/ports.ts` | Interfaces del modelo, los embeddings y la base |
| `src/providers.ts` | Implementación con Gemini (salida estructurada con zod) |
| `test/agent.test.ts` | Pruebas de integración y evaluación de recuperación |

## Qué le agregaría para producción

- Checkpointer persistente en PostgreSQL en lugar de memoria.
- Evaluación de respuestas con un conjunto de preguntas reales y un modelo como juez.
- Trazas por nodo (latencia, tokens y costo) y streaming de la respuesta.
