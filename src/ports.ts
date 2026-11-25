// Interfaces que aíslan al grafo de los proveedores concretos.
// En producción se implementan con Gemini y PostgreSQL; en las pruebas, con dobles deterministas.

export interface Embedder {
  readonly dimensions: number;
  embed(texts: string[]): Promise<number[][]>;
}

export type Intent = "pregunta" | "hablar_con_humano";

export interface Llm {
  /** Clasifica la intención del mensaje con salida estructurada. */
  classify(question: string, history: string[]): Promise<Intent>;
  /** Redacta la respuesta usando solo los fragmentos recuperados. */
  answer(question: string, context: Chunk[], history: string[]): Promise<string>;
}

export interface Chunk {
  id: number;
  source: string;
  content: string;
  /** Similitud coseno con la pregunta, entre 0 y 1. */
  similarity: number;
}

/** Subconjunto común de `pg.Pool` y PGlite: permite usar pgvector real en las pruebas sin levantar un servidor. */
export interface Db {
  query<T = any>(sql: string, params?: unknown[]): Promise<{ rows: T[] }>;
}
