import { Injectable, computed, signal } from '@angular/core';
import { ChatEngine, EmbedEngine } from './engines';
import { fileStore, StoredFile } from './file-store';
import { chatModelProblem, readGgufInfo } from './gguf-info';
import { KnowledgePack, PackManifest, readPack } from './pack-reader';
import { NOT_FOUND, PastTurn, buildMessages, citedNumbers } from './prompt';
import { HybridIndex, cosineSimilarity } from './retrieval';

/** Tunable settings. Change these after measuring with your test questions. */
export const ASSISTANT_CONFIG = {
  /** Tokens the chat model can see at once (instructions + excerpts + history + answer). */
  nCtx: 4096,
  /** Longest answer, in tokens. */
  maxTokens: 512,
  /** Excerpts sent with each question (fewer = faster, since the model reads them all). */
  topK: 3,
  /** Each excerpt is cut to this many characters. */
  maxExcerptChars: 1800,
  /**
   * Earlier question/answer pairs sent with each question. 0 = every question
   * stands alone. With 2, Qwen3-0.6B answered "How do I upgrade the projector
   * software?" by repeating the previous answer (time-server steps) word for
   * word, although the right section was retrieved. Search only uses the
   * current question anyway, so history did little for follow-ups.
   */
  historyTurns: 0,
  /**
   * If no piece is at least this similar to the question, answer "not found"
   * without asking the model. Measured on the CineLife+ 2K guide: in-scope
   * questions scored 0.66 or more, unrelated ones 0.57 or less.
   */
  minCosine: 0.62,
  /**
   * Qwen3's card suggests temperature 0.7 for non-thinking mode; 0.3 copied
   * procedures more faithfully in our tests on the CineLife+ 2K guide.
   */
  sampling: { temperature: 0.3, top_p: 0.8, top_k: 20, min_p: 0 },
  /** When the answer cites nothing, list only pieces this close to the best match. */
  uncitedSourceMargin: 0.08,
  /** Qwen3: skip the long "thinking" step. Other models ignore this flag. */
  templateKwargs: { enable_thinking: false },
};

export type AssistantStatus = 'idle' | 'needs-files' | 'loading' | 'ready' | 'error';

export interface Source {
  n: number;
  section: string;
  page: number;
  text: string;
}

export interface UiMessage {
  id: number;
  role: 'user' | 'assistant';
  text: string;
  pending?: boolean;
  sources?: Source[];
  stats?: string;
}

const THINK_BLOCK = /<think>[\s\S]*?(<\/think>\s*|$)/g;

@Injectable({ providedIn: 'root' })
export class AssistantService {
  readonly status = signal<AssistantStatus>('idle');
  readonly statusText = signal('');
  /** Last problem to show the user (bad file, failed load…); cleared on success. */
  readonly notice = signal('');
  readonly model = signal<StoredFile | null>(null);
  readonly packFile = signal<StoredFile | null>(null);
  readonly manifest = signal<PackManifest | null>(null);
  readonly messages = signal<UiMessage[]>([]);
  readonly busy = signal(false);
  readonly probeSimilarity = signal<number | null>(null);
  readonly multithread = signal(false);
  readonly environment = {
    secureContext: typeof window !== 'undefined' && window.isSecureContext,
    webgpu: typeof navigator !== 'undefined' && 'gpu' in navigator,
  };
  readonly ready = computed(() => this.status() === 'ready');

  private readonly chat = new ChatEngine();
  private readonly embedder = new EmbedEngine();
  private index?: HybridIndex;
  private pack?: KnowledgePack;
  private history: PastTurn[] = [];
  private abort?: AbortController;
  private nextId = 1;
  private restoreStarted = false;

  /** Called when the chat panel opens; loads previously dropped files once. */
  async open(): Promise<void> {
    if (this.restoreStarted) return;
    this.restoreStarted = true;
    this.setStatus('loading', 'Looking for saved files…');
    try {
      const [model, pack] = await Promise.all([fileStore.get('model'), fileStore.get('pack')]);
      this.model.set(model ?? null);
      this.packFile.set(pack ?? null);
      await this.startIfComplete();
    } catch (err) {
      this.fail(err);
    }
  }

  dismissNotice(): void {
    this.notice.set('');
  }

  /** Handles dropped or picked files: .gguf = chat model, .chpack = knowledge pack. */
  async addFiles(files: File[]): Promise<void> {
    console.debug('[assistant] addFiles', this.status(), files.map((f) => `${f.name} (${f.size})`));
    if (this.status() === 'loading') {
      this.notice.set('Still loading. Add the files again when it finishes.');
      return;
    }
    const ggufs = files.filter((f) => f.name.toLowerCase().endsWith('.gguf'));
    const packs = files.filter((f) => f.name.toLowerCase().endsWith('.chpack'));
    const other = files.filter((f) => !ggufs.includes(f) && !packs.includes(f));
    if (other.length || packs.length > 1 || !files.length) {
      this.notice.set(
        'Add one chat model (.gguf) and/or one knowledge pack (.chpack).' +
          (other.length ? ` Not recognised: ${other.map((f) => f.name).join(', ')}` : ''),
      );
      return;
    }
    try {
      this.setStatus('loading', 'Checking files…');
      // Read each .gguf header; ignore search models when a chat model is also present.
      const checked = await Promise.all(
        ggufs.map(async (file) => ({ file, problem: chatModelProblem(file.name, await readGgufInfo(file)) })),
      );
      const chatModels = checked.filter((c) => !c.problem);
      if (ggufs.length && !chatModels.length) {
        throw new Error(checked[0].problem!);
      }
      if (chatModels.length > 1) {
        throw new Error(`Add only one chat model; got ${chatModels.map((c) => c.file.name).join(', ')}.`);
      }
      this.setStatus('loading', 'Saving files in this browser…');
      if (packs[0]) {
        await readPack(packs[0]); // validate before storing
        this.packFile.set(await fileStore.put('pack', packs[0]));
      }
      if (chatModels[0]) this.model.set(await fileStore.put('model', chatModels[0].file));
      await this.startIfComplete();
    } catch (err) {
      this.fail(err);
    }
  }

  async ask(question: string): Promise<void> {
    question = question.trim();
    if (!question || this.busy() || !this.index) return;
    this.busy.set(true);
    this.push({ role: 'user', text: question });
    const reply = this.push({ role: 'assistant', text: '', pending: true });
    this.abort = new AbortController();
    const t0 = performance.now();
    try {
      const prefix = this.pack!.manifest.embedding.queryPrefix;
      const queryVector = await this.embedder.embed(prefix + question);
      const result = this.index.search(question, queryVector, ASSISTANT_CONFIG.topK);
      if (result.bestCosine < ASSISTANT_CONFIG.minCosine) {
        this.update(reply, {
          text: NOT_FOUND,
          pending: false,
          stats: `No section was close enough (best match ${result.bestCosine.toFixed(2)}).`,
        });
        this.history.push({ question, answer: NOT_FOUND });
        return;
      }
      const messages = buildMessages(
        question,
        result.hits,
        // slice(-0) would return everything, so 0 needs its own case.
        ASSISTANT_CONFIG.historyTurns > 0 ? this.history.slice(-ASSISTANT_CONFIG.historyTurns) : [],
        ASSISTANT_CONFIG.maxExcerptChars,
      );
      let raw = '';
      let firstWordAt = 0;
      const stats = await this.chat.generate(messages, {
        maxTokens: ASSISTANT_CONFIG.maxTokens,
        sampling: ASSISTANT_CONFIG.sampling,
        templateKwargs: ASSISTANT_CONFIG.templateKwargs,
        signal: this.abort.signal,
        onText: (piece) => {
          raw += piece;
          const shown = raw.replace(THINK_BLOCK, '').trimStart();
          if (shown && !firstWordAt) firstWordAt = performance.now();
          this.update(reply, { text: shown });
        },
      });
      const answer = raw.replace(THINK_BLOCK, '').trim();
      const notFound = answer.startsWith(NOT_FOUND.slice(0, 20));
      const cited = citedNumbers(answer, result.hits.length);
      const best = Math.max(...result.hits.map((h) => h.cosine));
      const uncited = result.hits
        .map((h, i) => ({ h, n: i + 1 }))
        .filter(({ h }) => h.cosine >= best - ASSISTANT_CONFIG.uncitedSourceMargin)
        .map(({ n }) => n);
      const shownHits = notFound ? [] : cited.length ? cited : uncited;
      this.update(reply, {
        text: answer || NOT_FOUND,
        pending: false,
        sources: shownHits.map((n) => {
          const { chunk } = result.hits[n - 1];
          return { n, section: chunk.section, page: chunk.page, text: chunk.text };
        }),
        stats: formatStats(t0, firstWordAt, stats),
      });
      this.history.push({ question, answer: answer.replace(/\s*\[\d+(?:\s*,\s*\d+)*\]/g, '') });
    } catch (err) {
      const aborted = this.abort?.signal.aborted;
      const current = this.messages().find((m) => m.id === reply)?.text ?? '';
      this.update(reply, {
        text: aborted ? `${current} [stopped]`.trim() : `Something went wrong: ${messageOf(err)}`,
        pending: false,
      });
    } finally {
      this.abort = undefined;
      this.busy.set(false);
    }
  }

  stop(): void {
    this.abort?.abort();
  }

  clearConversation(): void {
    if (this.busy()) return;
    this.messages.set([]);
    this.history = [];
  }

  /** Removes the saved files from this browser and unloads the models. */
  async forgetFiles(): Promise<void> {
    this.stop();
    await Promise.all([this.chat.dispose(), this.embedder.dispose()]);
    await fileStore.clear();
    this.index = undefined;
    this.pack = undefined;
    this.model.set(null);
    this.packFile.set(null);
    this.manifest.set(null);
    this.probeSimilarity.set(null);
    this.clearConversation();
    this.notice.set('');
    this.setStatus('needs-files', '');
  }

  private async startIfComplete(): Promise<void> {
    const model = this.model();
    const packFile = this.packFile();
    if (model) {
      // Also checks a model saved by an older version of this app.
      const problem = chatModelProblem(model.name, await readGgufInfo(model.blob));
      if (problem) {
        await fileStore.delete('model');
        this.model.set(null);
        this.notice.set(problem);
        this.setStatus('needs-files', '');
        return;
      }
    }
    if (!model || !packFile) {
      this.setStatus('needs-files', '');
      return;
    }
    const t0 = performance.now();
    this.notice.set('');
    this.index = undefined;
    this.pack = undefined;
    this.setStatus('loading', 'Reading the knowledge pack…');
    const pack = await readPack(packFile.blob);
    const { embedding } = pack.manifest;

    this.setStatus('loading', 'Starting the search model…');
    await this.embedder.load(pack.embedder, embedding.maxTokens, embedding.pooling as 'cls' | 'mean' | 'last');
    // The pack stores a test vector made at build time; the browser must reproduce it.
    const probe = await this.embedder.embed(embedding.probe.text);
    const similarity = cosineSimilarity(probe, embedding.probe.vector);
    this.probeSimilarity.set(similarity);
    if (similarity < 0.98) {
      throw new Error(
        `The search model in this browser does not match the pack (similarity ${similarity.toFixed(3)}). Rebuild the pack.`,
      );
    }

    this.setStatus('loading', `Starting the chat model (${formatSize(model.size)})…`);
    await this.chat.load(model.blob, ASSISTANT_CONFIG.nCtx);
    this.multithread.set(this.chat.multithread);

    this.pack = pack;
    this.index = new HybridIndex(pack.chunks, pack.vectors, embedding.dim);
    this.manifest.set(pack.manifest);
    this.setStatus('ready', `Ready in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  }

  private push(m: Omit<UiMessage, 'id'>): number {
    const id = this.nextId++;
    this.messages.update((list) => [...list, { ...m, id }]);
    return id;
  }

  private update(id: number, patch: Partial<UiMessage>): void {
    this.messages.update((list) => list.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  }

  private setStatus(status: AssistantStatus, text: string): void {
    this.status.set(status);
    this.statusText.set(text);
  }

  private fail(err: unknown): void {
    console.error(err);
    this.notice.set(messageOf(err));
    const next: AssistantStatus = this.index ? 'ready' : this.model() && this.packFile() ? 'error' : 'needs-files';
    this.setStatus(next, '');
  }
}

function messageOf(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function formatSize(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

function formatStats(
  t0: number,
  firstWordAt: number,
  stats?: { promptTokens: number; promptPerSecond: number; answerTokens: number; answerPerSecond: number },
): string {
  const parts: string[] = [];
  if (firstWordAt) parts.push(`first word ${((firstWordAt - t0) / 1000).toFixed(1)} s`);
  if (stats) {
    parts.push(`read ${stats.promptTokens} tokens at ${stats.promptPerSecond.toFixed(0)}/s`);
    parts.push(`wrote ${stats.answerTokens} at ${stats.answerPerSecond.toFixed(1)}/s`);
  }
  return parts.join(' · ');
}
