import { readFile } from "node:fs/promises";
import { basename } from "node:path";
import pg from "pg";
import { ask, buildAgent } from "./graph.js";
import { GeminiEmbedder, GeminiLlm } from "./providers.js";
import { ingest, migrate } from "./store.js";

const [command, ...args] = process.argv.slice(2);
const tenantId = process.env.TENANT_ID ?? "demo";
const db = new pg.Pool({ connectionString: process.env.DATABASE_URL });
const embedder = new GeminiEmbedder();

await migrate(db, embedder.dimensions);

if (command === "ingest") {
  for (const file of args) {
    const n = await ingest(db, embedder, { tenantId, source: basename(file), text: await readFile(file, "utf8") });
    console.log(`${file}: ${n} fragmentos`);
  }
} else if (command === "ask") {
  const agent = buildAgent({ db, embedder, llm: new GeminiLlm() });
  const result = await ask(agent, { tenantId, threadId: "cli", question: args.join(" ") });
  console.log(result.answer);
  if (result.sources.length) console.log(`\nFuentes: ${result.sources.join(", ")}`);
  if (result.needsHuman) console.log("\n[derivado a una persona]");
} else {
  console.log("Uso: npm run ingest -- <archivos.md>  |  npm run ask -- <pregunta>");
}
await db.end();
