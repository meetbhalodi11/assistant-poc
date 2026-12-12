/**
 * Reads the metadata header of a GGUF file without loading the model, so the
 * app can refuse a file that cannot chat (e.g. the bge search model, which
 * only produces vectors and fails with "does not support logits computation").
 *
 * GGUF v2/v3 header: "GGUF" | u32 version | u64 tensor count | u64 key count |
 * key/value pairs. Only the key/value section is read.
 */

export interface GgufInfo {
  architecture: string;
  name?: string;
  /** true for embedding (search) models: they declare a pooling type. */
  isEmbedding: boolean;
  hasChatTemplate: boolean;
}

const EMBEDDING_ARCHITECTURES = new Set([
  'bert',
  'nomic-bert',
  'nomic-bert-moe',
  'jina-bert-v2',
  'jina-bert-v3',
  'modern-bert',
  'neo-bert',
  't5encoder',
]);

// Byte sizes of fixed-size GGUF value types; 8 = string, 9 = array.
const FIXED_SIZE: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

class NeedMoreBytes extends Error {}

class Reader {
  private pos = 0;
  private readonly view: DataView;
  private readonly decoder = new TextDecoder();
  constructor(private readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }
  private need(n: number): void {
    if (this.pos + n > this.bytes.byteLength) throw new NeedMoreBytes();
  }
  u32(): number {
    this.need(4);
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  u64(): number {
    this.need(8);
    const v = this.view.getBigUint64(this.pos, true);
    this.pos += 8;
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('GGUF value too large');
    return Number(v);
  }
  skip(n: number): void {
    this.need(n);
    this.pos += n;
  }
  string(): string {
    const len = this.u64();
    this.need(len);
    const s = this.decoder.decode(this.bytes.subarray(this.pos, this.pos + len));
    this.pos += len;
    return s;
  }
  value(type: number): string | undefined {
    if (type === 8) return this.string();
    if (type === 9) {
      const elemType = this.u32();
      const count = this.u64();
      if (elemType === 8 || elemType === 9) {
        for (let i = 0; i < count; i++) this.value(elemType);
      } else {
        this.skip(count * this.fixed(elemType));
      }
      return undefined;
    }
    this.skip(this.fixed(type));
    return undefined;
  }
  private fixed(type: number): number {
    const size = FIXED_SIZE[type];
    if (size === undefined) throw new Error(`Unknown GGUF value type ${type}`);
    return size;
  }
}

function parse(bytes: Uint8Array): GgufInfo {
  const r = new Reader(bytes);
  if (new TextDecoder().decode(bytes.subarray(0, 4)) !== 'GGUF') {
    throw new Error('This file is not a GGUF model.');
  }
  r.skip(4);
  const version = r.u32();
  if (version < 2) throw new Error(`GGUF version ${version} is too old.`);
  r.u64(); // tensor count
  const keyCount = r.u64();
  const strings = new Map<string, string>();
  const keys = new Set<string>();
  for (let i = 0; i < keyCount; i++) {
    const key = r.string();
    const type = r.u32();
    const value = r.value(type);
    keys.add(key);
    if (value !== undefined && (key === 'general.architecture' || key === 'general.name')) {
      strings.set(key, value);
    }
  }
  const architecture = strings.get('general.architecture') ?? 'unknown';
  return {
    architecture,
    name: strings.get('general.name'),
    isEmbedding: EMBEDDING_ARCHITECTURES.has(architecture) || keys.has(`${architecture}.pooling_type`),
    hasChatTemplate: keys.has('tokenizer.chat_template'),
  };
}

export async function readGgufInfo(file: Blob): Promise<GgufInfo> {
  // The key/value section holds the tokenizer (a few MB); read more if needed.
  for (let size = 16 << 20; ; size *= 4) {
    const bytes = new Uint8Array(await file.slice(0, size).arrayBuffer());
    try {
      return parse(bytes);
    } catch (err) {
      if (!(err instanceof NeedMoreBytes)) throw err;
      if (size >= file.size) throw new Error('The GGUF header is incomplete; the file may be damaged.');
    }
  }
}

/** Returns why this file cannot be the chat model, or null if it can. */
export function chatModelProblem(fileName: string, info: GgufInfo): string | null {
  if (info.isEmbedding) {
    return (
      `"${fileName}" is a search (embedding) model (${info.architecture}), not a chat model. ` +
      'Add the chat model instead, e.g. Qwen3-0.6B-Q4_0.gguf. The search model is already inside the .chpack.'
    );
  }
  if (!info.hasChatTemplate) {
    return `"${fileName}" has no chat template, so it cannot be used for chat. Use a chat (instruct) model such as Qwen3-0.6B-Q4_0.gguf.`;
  }
  return null;
}
