import { Annotation, END, MemorySaver, START, StateGraph } from "@langchain/langgraph";
import type { Chunk, Db, Embedder, Intent, Llm } from "./ports.js";
import { search } from "./store.js";

export const HANDOFF_MESSAGE =
  "No tengo información suficiente para responder eso con certeza. Te derivo con una persona del equipo.";

const AgentState = Annotation.Root({
  tenantId: Annotation<string>(),
  question: Annotation<string>(),
  intent: Annotation<Intent | undefined>(),
  chunks: Annotation<Chunk[]>({ reducer: (_prev, next) => next, default: () => [] }),
  answer: Annotation<string | undefined>(),
  sources: Annotation<string[]>({ reducer: (_prev, next) => next, default: () => [] }),
  needsHuman: Annotation<boolean>({ reducer: (_prev, next) => next, default: () => false }),
  // Memoria de la conversación: se acumula entre turnos gracias al checkpointer.
  history: Annotation<string[]>({ reducer: (prev, next) => prev.concat(next), default: () => [] }),
});

export type AgentStateType = typeof AgentState.State;

export interface AgentDeps {
  db: Db;
  embedder: Embedder;
  llm: Llm;
  /** Similitud mínima para considerar que un fragmento responde la pregunta. */
  minSimilarity?: number;
}

/**
 * Grafo del agente:
 *
 *   START → clasificar ─┬─ "hablar_con_humano" ──────────────→ derivar → END
 *                       └─ "pregunta" → recuperar ─┬─ sin contexto útil → derivar → END
 *                                                  └─ con contexto → responder → END
 *
 * El agente no inventa: si la recuperación no supera el umbral, deriva a una persona.
 */
export function buildAgent({ db, embedder, llm, minSimilarity = 0.35 }: AgentDeps) {
  const graph = new StateGraph(AgentState)
    .addNode("clasificar", async (s) => ({
      intent: await llm.classify(s.question, s.history),
      // Limpia el resultado del turno anterior; la memoria queda en `history`.
      answer: undefined,
      sources: [],
      chunks: [],
      needsHuman: false,
    }))
    .addNode("recuperar", async (s) => {
      const found = await search(db, embedder, { tenantId: s.tenantId, query: s.question });
      return { chunks: found.filter((c) => c.similarity >= minSimilarity) };
    })
    .addNode("responder", async (s) => {
      const answer = await llm.answer(s.question, s.chunks, s.history);
      return {
        answer,
        sources: [...new Set(s.chunks.map((c) => c.source))],
        history: [`usuario: ${s.question}`, `agente: ${answer}`],
      };
    })
    .addNode("derivar", async (s) => ({
      answer: HANDOFF_MESSAGE,
      needsHuman: true,
      history: [`usuario: ${s.question}`, "agente: [derivado a una persona]"],
    }))
    .addEdge(START, "clasificar")
    .addConditionalEdges("clasificar", (s) => (s.intent === "hablar_con_humano" ? "derivar" : "recuperar"), [
      "derivar",
      "recuperar",
    ])
    .addConditionalEdges("recuperar", (s) => (s.chunks.length > 0 ? "responder" : "derivar"), [
      "responder",
      "derivar",
    ])
    .addEdge("responder", END)
    .addEdge("derivar", END);

  return graph.compile({ checkpointer: new MemorySaver() });
}

/** Ejecuta un turno. `threadId` identifica la conversación y habilita la memoria multi-turno. */
export async function ask(
  agent: ReturnType<typeof buildAgent>,
  input: { tenantId: string; threadId: string; question: string },
) {
  const state = await agent.invoke(
    { tenantId: input.tenantId, question: input.question },
    { configurable: { thread_id: input.threadId } },
  );
  return {
    answer: state.answer ?? HANDOFF_MESSAGE,
    sources: state.sources,
    needsHuman: state.needsHuman,
    history: state.history,
  };
}
