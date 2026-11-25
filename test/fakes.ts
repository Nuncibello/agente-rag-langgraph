import type { Chunk, Embedder, Intent, Llm } from "../src/ports.js";

const STOPWORDS = new Set(
  "a al con cual cuanto cuantos de del donde el en es la las lo los me mi para por puedo que se si son su tengo tiene tienen un una y como hay hasta".split(" "),
);

const normalize = (text: string) =>
  text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    // Recorte simple de plurales para que "envíos" y "envío" coincidan.
    .map((w) => (w.length > 4 ? w.replace(/(es|s)$/, "") : w))
    .filter((w) => w.length > 2 && !STOPWORDS.has(w));

/**
 * Embeddings deterministas por bolsa de palabras con hashing.
 * No entienden sinónimos, pero alcanzan para probar el pipeline completo
 * (ingesta → pgvector → búsqueda por coseno) sin depender de una API externa.
 */
export class FakeEmbedder implements Embedder {
  readonly dimensions = 1024;
  calls = 0;
  async embed(texts: string[]): Promise<number[][]> {
    this.calls++;
    return texts.map((text) => {
      const v = new Array<number>(this.dimensions).fill(0);
      for (const word of normalize(text)) {
        let h = 2166136261;
        for (let i = 0; i < word.length; i++) h = Math.imul(h ^ word.charCodeAt(i), 16777619);
        v[Math.abs(h) % this.dimensions] += 1;
      }
      const norm = Math.hypot(...v) || 1;
      return v.map((x) => x / norm);
    });
  }
}

/** Modelo de lenguaje de prueba: reglas fijas y registro de lo que recibió. */
export class FakeLlm implements Llm {
  answerCalls: { question: string; context: Chunk[]; history: string[] }[] = [];
  async classify(question: string): Promise<Intent> {
    return /humano|persona|asesor|reclamo/i.test(question) ? "hablar_con_humano" : "pregunta";
  }
  async answer(question: string, context: Chunk[], history: string[]): Promise<string> {
    this.answerCalls.push({ question, context, history: [...history] });
    return `${context[0].content} [${context[0].source}]`;
  }
}
