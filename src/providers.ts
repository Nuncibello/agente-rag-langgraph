import { ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { z } from "zod";
import type { Chunk, Embedder, Intent, Llm } from "./ports.js";

/** Embeddings de Gemini. El modelo y sus dimensiones se configuran por variables de entorno. */
export class GeminiEmbedder implements Embedder {
  readonly dimensions = Number(process.env.EMBEDDING_DIMENSIONS ?? 768);
  private client = new GoogleGenerativeAIEmbeddings({
    model: process.env.EMBEDDING_MODEL ?? "text-embedding-004",
  });
  embed(texts: string[]): Promise<number[][]> {
    return this.client.embedDocuments(texts);
  }
}

const intentSchema = z.object({
  intent: z
    .enum(["pregunta", "hablar_con_humano"])
    .describe("hablar_con_humano si la persona pide explícitamente un humano o está reclamando"),
});

export class GeminiLlm implements Llm {
  private model = new ChatGoogleGenerativeAI({
    model: process.env.GEMINI_MODEL ?? "gemini-2.5-flash",
    temperature: 0,
  });

  async classify(question: string, history: string[]): Promise<Intent> {
    // Salida estructurada: el modelo devuelve un objeto validado, no texto libre.
    const structured = this.model.withStructuredOutput(intentSchema);
    const result = await structured.invoke(
      `Historial:\n${history.slice(-6).join("\n") || "(vacío)"}\n\nMensaje: ${question}\n\nClasificá la intención.`,
    );
    return result.intent;
  }

  async answer(question: string, context: Chunk[], history: string[]): Promise<string> {
    const sources = context.map((c) => `[${c.source}]\n${c.content}`).join("\n\n---\n\n");
    const response = await this.model.invoke([
      [
        "system",
        "Respondé en español usando SOLO los fragmentos provistos. Si no alcanzan, decilo. Citá la fuente entre corchetes.",
      ],
      ["human", `Fragmentos:\n${sources}\n\nHistorial:\n${history.slice(-6).join("\n")}\n\nPregunta: ${question}`],
    ]);
    return typeof response.content === "string" ? response.content : JSON.stringify(response.content);
  }
}
