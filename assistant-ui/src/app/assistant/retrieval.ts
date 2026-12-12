/**
 * Hybrid search over the pack: keyword (BM25) + meaning (vector cosine),
 * merged with reciprocal rank fusion. pipeline/query_pack.py implements the
 * same steps with the same constants, so you can check results from Python.
 */
import type { PackChunk } from './pack-reader';

const STOPWORDS = new Set(
  (
    'a an and are as at be by can do does for from how i if in into is it its me my of on or ' +
    'the this that to was what when where which who why will with you your'
  ).split(' '),
);
const RRF_K = 60;
const CANDIDATES = 20;

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 1 && !STOPWORDS.has(t));
}

export interface SearchHit {
  chunk: PackChunk;
  cosine: number;
  keyword: boolean;
}

export interface SearchResult {
  hits: SearchHit[];
  bestCosine: number;
}

export class HybridIndex {
  private readonly tf: Map<string, number>[];
  private readonly docLen: number[];
  private readonly df = new Map<string, number>();
  private readonly avgLen: number;

  constructor(
    private readonly chunks: PackChunk[],
    private readonly vectors: Float32Array,
    private readonly dim: number,
    private readonly k1 = 1.2,
    private readonly b = 0.75,
  ) {
    this.tf = chunks.map((c) => {
      const counts = new Map<string, number>();
      for (const t of tokenize(`${c.section}\n${c.text}`)) counts.set(t, (counts.get(t) ?? 0) + 1);
      return counts;
    });
    this.docLen = this.tf.map((m) => [...m.values()].reduce((a, n) => a + n, 0));
    this.avgLen = this.docLen.reduce((a, n) => a + n, 0) / Math.max(1, chunks.length);
    for (const m of this.tf) for (const t of m.keys()) this.df.set(t, (this.df.get(t) ?? 0) + 1);
  }

  get size(): number {
    return this.chunks.length;
  }

  vectorOf(i: number): Float32Array {
    return this.vectors.subarray(i * this.dim, (i + 1) * this.dim);
  }

  search(question: string, queryVector: Float32Array, topK: number): SearchResult {
    const n = this.chunks.length;
    const terms = [...new Set(tokenize(question))];
    const kwScores = new Array<number>(n).fill(0);
    const cos = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      const counts = this.tf[i];
      let s = 0;
      for (const t of terms) {
        const tf = counts.get(t);
        if (!tf) continue;
        const df = this.df.get(t)!;
        const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
        s += (idf * tf * (this.k1 + 1)) / (tf + this.k1 * (1 - this.b + (this.b * this.docLen[i]) / this.avgLen));
      }
      kwScores[i] = s;
      const v = this.vectorOf(i);
      let dot = 0;
      for (let d = 0; d < this.dim; d++) dot += v[d] * queryVector[d];
      cos[i] = dot;
    }
    const rank = (scores: number[], positiveOnly: boolean) =>
      scores
        .map((s, i) => [s, i] as const)
        .filter(([s]) => !positiveOnly || s > 0)
        .sort((a, b) => b[0] - a[0])
        .slice(0, CANDIDATES)
        .map(([, i]) => i);
    const kw = rank(kwScores, true);
    const vec = rank(cos, false);
    const fused = new Map<number, number>();
    for (const list of [kw, vec]) {
      list.forEach((i, r) => fused.set(i, (fused.get(i) ?? 0) + 1 / (RRF_K + r + 1)));
    }
    const kwTop = new Set(kw.slice(0, topK));
    const hits = [...fused.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, topK)
      .map(([i]) => ({ chunk: this.chunks[i], cosine: cos[i], keyword: kwTop.has(i) }));
    return { hits, bestCosine: Math.max(...cos) };
  }
}

export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}
