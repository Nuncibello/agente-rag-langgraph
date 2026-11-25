import type { Chunk, Db, Embedder } from "./ports.js";

const toVector = (v: number[]) => `[${v.join(",")}]`;

export async function migrate(db: Db, dimensions: number): Promise<void> {
  await db.query("CREATE EXTENSION IF NOT EXISTS vector");
  await db.query(`
    CREATE TABLE IF NOT EXISTS chunks (
      id        BIGSERIAL PRIMARY KEY,
      tenant_id TEXT NOT NULL,
      source    TEXT NOT NULL,
      content   TEXT NOT NULL,
      embedding vector(${dimensions}) NOT NULL
    )`);
  // HNSW con distancia coseno: búsqueda aproximada rápida sin reentrenar al insertar.
  await db.query(
    "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)",
  );
  await db.query("CREATE INDEX IF NOT EXISTS chunks_tenant_idx ON chunks (tenant_id)");
}

/** Parte un documento en fragmentos por párrafos, sin cortar oraciones a la mitad. */
export function chunkText(text: string, maxChars = 600): string[] {
  const paragraphs = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const chunks: string[] = [];
  let current = "";
  for (const p of paragraphs) {
    if (current && current.length + p.length + 2 > maxChars) {
      chunks.push(current);
      current = p;
    } else {
      current = current ? `${current}\n\n${p}` : p;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

export async function ingest(
  db: Db,
  embedder: Embedder,
  doc: { tenantId: string; source: string; text: string; maxChars?: number },
): Promise<number> {
  const pieces = chunkText(doc.text, doc.maxChars);
  if (pieces.length === 0) return 0;
  const vectors = await embedder.embed(pieces);
  for (let i = 0; i < pieces.length; i++) {
    await db.query(
      "INSERT INTO chunks (tenant_id, source, content, embedding) VALUES ($1, $2, $3, $4::vector)",
      [doc.tenantId, doc.source, pieces[i], toVector(vectors[i])],
    );
  }
  return pieces.length;
}

/** Búsqueda semántica dentro de un tenant. `<=>` es la distancia coseno de pgvector. */
export async function search(
  db: Db,
  embedder: Embedder,
  params: { tenantId: string; query: string; k?: number },
): Promise<Chunk[]> {
  const [vector] = await embedder.embed([params.query]);
  const { rows } = await db.query<{ id: string; source: string; content: string; similarity: number }>(
    `SELECT id, source, content, 1 - (embedding <=> $1::vector) AS similarity
       FROM chunks
      WHERE tenant_id = $2
      ORDER BY embedding <=> $1::vector
      LIMIT $3`,
    [toVector(vector), params.tenantId, params.k ?? 4],
  );
  return rows.map((r) => ({ ...r, id: Number(r.id), similarity: Number(r.similarity) }));
}
