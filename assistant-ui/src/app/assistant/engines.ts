/**
 * Thin wrappers around wllama (llama.cpp compiled to WebAssembly).
 *
 * wllama is imported lazily, so the projector UI's initial bundle does not
 * grow until someone opens the assistant. Each engine runs in its own worker.
 */
import type { ChatCompletionChunk, Wllama } from '@wllama/wllama';
import { IndexedDbStorageBackend } from './file-store';

type WllamaModule = typeof import('@wllama/wllama');
let wllamaModule: Promise<WllamaModule> | undefined;

async function createWllama(): Promise<Wllama> {
  wllamaModule ??= import('@wllama/wllama');
  const { Wllama, CacheManager } = await wllamaModule;
  const wasmUrl = new URL('wllama/wllama.wasm', document.baseURI).href;
  return new Wllama(
    { default: wasmUrl },
    {
      // Required on plain http://<ip>; see IndexedDbStorageBackend.
      cacheManager: new CacheManager([new IndexedDbStorageBackend() as never]),
      suppressNativeLog: true,
    },
  );
}

export interface ChatMessageIn {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface Sampling {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
}

export interface GenerationStats {
  promptTokens: number;
  promptPerSecond: number;
  answerTokens: number;
  answerPerSecond: number;
}

export class ChatEngine {
  private wllama?: Wllama;

  async load(model: Blob, nCtx: number): Promise<void> {
    await this.dispose();
    const w = await createWllama();
    await w.loadModel([model], { n_ctx: nCtx, jinja: true });
    this.wllama = w;
  }

  get multithread(): boolean {
    return this.wllama?.isMultithread() ?? false;
  }

  /** Streams the answer; calls onText with each new piece of text. */
  async generate(
    messages: ChatMessageIn[],
    opts: {
      maxTokens: number;
      sampling: Sampling;
      templateKwargs: Record<string, unknown>;
      signal: AbortSignal;
      onText: (piece: string) => void;
    },
  ): Promise<GenerationStats | undefined> {
    if (!this.wllama) throw new Error('The chat model is not loaded.');
    const stream = await this.wllama.createChatCompletion({
      messages,
      stream: true,
      max_tokens: opts.maxTokens,
      ...opts.sampling,
      chat_template_kwargs: opts.templateKwargs,
      abortSignal: opts.signal,
    });
    let stats: GenerationStats | undefined;
    for await (const chunk of stream as AsyncIterable<ChatCompletionChunk & { timings?: any }>) {
      const piece: string = chunk.choices?.[0]?.delta?.content ?? '';
      if (piece) opts.onText(piece);
      const t = chunk.timings;
      if (t) {
        stats = {
          promptTokens: t.prompt_n,
          promptPerSecond: t.prompt_per_second,
          answerTokens: t.predicted_n,
          answerPerSecond: t.predicted_per_second,
        };
      }
    }
    return stats;
  }

  async dispose(): Promise<void> {
    const w = this.wllama;
    this.wllama = undefined;
    if (w) await w.exit();
  }
}

export class EmbedEngine {
  private wllama?: Wllama;

  /** pooling comes from the pack manifest, so it always matches the pack builder. */
  async load(model: Blob, maxTokens: number, pooling: 'cls' | 'mean' | 'last'): Promise<void> {
    await this.dispose();
    const w = await createWllama();
    // Same settings as the pack builder: same pooling, whole input in one batch.
    await w.loadModel([model], {
      embeddings: true,
      pooling_type: pooling,
      n_ctx: maxTokens,
      n_batch: maxTokens,
      n_ubatch: maxTokens,
    });
    this.wllama = w;
  }

  /** Returns an L2-normalized vector. */
  async embed(text: string): Promise<Float32Array> {
    if (!this.wllama) throw new Error('The embedding model is not loaded.');
    const res = await this.wllama.createEmbedding({ input: text });
    const v = Float32Array.from(res.data[0].embedding as number[]);
    let n = 0;
    for (const x of v) n += x * x;
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < v.length; i++) v[i] /= n;
    return v;
  }

  async dispose(): Promise<void> {
    const w = this.wllama;
    this.wllama = undefined;
    if (w) await w.exit();
  }
}
