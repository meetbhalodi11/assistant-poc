/**
 * Reads a knowledge pack (.chpack) produced by pipeline/build_pack.py.
 *
 * Layout: "CHPACK01" | uint32 LE header length | header JSON | file data.
 * The header lists each file's offset (from the start of the file data) and
 * length. Files: chunks.json, vectors.f32 (little-endian float32), embedder.gguf.
 */

const MAGIC = 'CHPACK01';

export interface PackChunk {
  id: string;
  doc: string;
  source: string;
  section: string;
  path: string[];
  page: number;
  text: string;
}

export interface PackManifest {
  name: string;
  createdAt: string;
  chunkCount: number;
  sources: { file: string; title: string; sections: number }[];
  embedding: {
    file: string;
    dim: number;
    pooling: string;
    normalized: boolean;
    maxTokens: number;
    queryPrefix: string;
    probe: { text: string; vector: number[] };
  };
}

export interface KnowledgePack {
  manifest: PackManifest;
  chunks: PackChunk[];
  /** chunkCount × dim, row-major, L2-normalized */
  vectors: Float32Array;
  embedder: Blob;
}

interface PackHeader {
  format: number;
  manifest: PackManifest;
  files: { name: string; offset: number; length: number }[];
}

export async function readPack(file: Blob): Promise<KnowledgePack> {
  const head = new DataView(await file.slice(0, 12).arrayBuffer());
  const magic = String.fromCharCode(...new Uint8Array(head.buffer, 0, 8));
  if (magic !== MAGIC) {
    throw new Error('This is not a knowledge pack (.chpack) file.');
  }
  const headerLength = head.getUint32(8, true);
  const header: PackHeader = JSON.parse(await file.slice(12, 12 + headerLength).text());
  if (header.format !== 1) {
    throw new Error(`Unsupported pack format ${header.format}.`);
  }
  const base = 12 + headerLength;
  const part = (name: string): Blob => {
    const entry = header.files.find((f) => f.name === name);
    if (!entry) throw new Error(`The pack is missing ${name}.`);
    return file.slice(base + entry.offset, base + entry.offset + entry.length);
  };

  const chunks: PackChunk[] = JSON.parse(await part('chunks.json').text());
  const vectors = new Float32Array(await part('vectors.f32').arrayBuffer());
  const { dim } = header.manifest.embedding;
  if (vectors.length !== chunks.length * dim) {
    throw new Error('The pack is damaged: vector count does not match the pieces.');
  }
  return { manifest: header.manifest, chunks, vectors, embedder: part('embedder.gguf') };
}
