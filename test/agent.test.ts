import { readFile } from "node:fs/promises";
import { PGlite } from "@electric-sql/pglite";
import { vector } from "@electric-sql/pglite-pgvector";
import { beforeAll, describe, expect, it } from "vitest";
import { ask, buildAgent, HANDOFF_MESSAGE } from "../src/graph.js";
import { chunkText, ingest, migrate, search } from "../src/store.js";
import { FakeEmbedder, FakeLlm } from "./fakes.js";

const TENANT = "tienda-demo";
const MIN_SIMILARITY = 0.3; // Calibrado para el embedder de prueba.

let db: PGlite;
let embedder: FakeEmbedder;

beforeAll(async () => {
  db = new PGlite({ extensions: { vector } });
  embedder = new FakeEmbedder();
  await migrate(db, embedder.dimensions);
  for (const file of ["envios.md", "devoluciones.md", "garantia.md"]) {
    const text = await readFile(new URL(`../docs/${file}`, import.meta.url), "utf8");
    // Fragmentos chicos (un párrafo cada uno) para que la evaluación de recuperación sea exigente.
    await ingest(db, embedder, { tenantId: TENANT, source: file, text, maxChars: 200 });
  }
  await ingest(db, embedder, { tenantId: "otra-tienda", source: "secreto.md", text: "El envío gratis es desde 10 pesos." });
});

const newAgent = () => {
  const llm = new FakeLlm();
  return { llm, agent: buildAgent({ db, embedder, llm, minSimilarity: MIN_SIMILARITY }) };
};

describe("fragmentación", () => {
  it("agrupa párrafos sin superar el tamaño máximo", () => {
    const chunks = chunkText("uno uno\n\ndos dos\n\ntres tres", 12);
    expect(chunks).toEqual(["uno uno", "dos dos", "tres tres"]);
  });
});

describe("recuperación con pgvector", () => {
  const cases: [string, string][] = [
    ["¿Cuánto demora el envío a domicilio?", "envios.md"],
    ["¿Desde qué monto el envío es gratis?", "envios.md"],
    ["¿Puedo retirar el pedido en el depósito?", "envios.md"],
    ["¿Cuántos días tengo para devolver un producto?", "devoluciones.md"],
    ["¿Cuándo se acredita el reintegro del dinero?", "devoluciones.md"],
    ["¿Cuántos meses de garantía tienen los productos electrónicos?", "garantia.md"],
    ["¿La garantía cubre golpes o daños por líquidos?", "garantia.md"],
    ["¿Qué necesito para hacer un reclamo de garantía?", "garantia.md"],
  ];

  it("evaluación: el primer resultado viene del documento esperado", async () => {
    let hits = 0;
    for (const [query, expected] of cases) {
      const [top] = await search(db, embedder, { tenantId: TENANT, query, k: 1 });
      if (top?.source === expected) hits++;
    }
    // Umbral de calidad de la recuperación: si un cambio lo baja, la prueba falla.
    expect(hits / cases.length).toBeGreaterThanOrEqual(0.85);
  });

  it("no devuelve fragmentos de otro tenant", async () => {
    const results = await search(db, embedder, { tenantId: TENANT, query: "envío gratis", k: 10 });
    expect(results.every((r) => r.source !== "secreto.md")).toBe(true);
  });
});

describe("agente", () => {
  it("responde con el contexto recuperado y cita la fuente", async () => {
    const { agent } = newAgent();
    const res = await ask(agent, { tenantId: TENANT, threadId: "t1", question: "¿Desde qué monto el envío es gratis?" });
    expect(res.needsHuman).toBe(false);
    expect(res.sources).toContain("envios.md");
    expect(res.answer).toContain("80.000");
  });

  it("deriva a una persona cuando no hay contexto suficiente, sin llamar al modelo para responder", async () => {
    const { agent, llm } = newAgent();
    const res = await ask(agent, { tenantId: TENANT, threadId: "t2", question: "¿Quién ganó el mundial de fútbol?" });
    expect(res.needsHuman).toBe(true);
    expect(res.answer).toBe(HANDOFF_MESSAGE);
    expect(llm.answerCalls).toHaveLength(0);
  });

  it("deriva directo si la persona pide un humano, sin buscar", async () => {
    const { agent } = newAgent();
    const before = embedder.calls;
    const res = await ask(agent, { tenantId: TENANT, threadId: "t3", question: "Quiero hablar con una persona" });
    expect(res.needsHuman).toBe(true);
    expect(embedder.calls).toBe(before);
  });

  it("un tenant sin documentos sobre el tema no recibe datos de otro", async () => {
    const { agent } = newAgent();
    const res = await ask(agent, { tenantId: "tienda-vacia", threadId: "t4", question: "¿Desde qué monto el envío es gratis?" });
    expect(res.needsHuman).toBe(true);
  });

  it("mantiene memoria entre turnos de la misma conversación y la separa entre conversaciones", async () => {
    const { agent, llm } = newAgent();
    await ask(agent, { tenantId: TENANT, threadId: "conv-a", question: "¿Cuánto demora el envío a domicilio?" });
    const second = await ask(agent, { tenantId: TENANT, threadId: "conv-a", question: "¿Cuántos meses de garantía tienen los productos electrónicos?" });

    expect(second.history).toHaveLength(4);
    expect(llm.answerCalls[1].history[0]).toContain("demora el envío");
    expect(second.sources).toEqual(["garantia.md"]); // no arrastra las fuentes del turno anterior

    const other = await ask(agent, { tenantId: TENANT, threadId: "conv-b", question: "¿Cuántos días tengo para devolver un producto?" });
    expect(other.history).toHaveLength(2);
  });
});
