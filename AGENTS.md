# Notes for AI coding agents

Read `README.md` first; it is the full reference. This file lists the facts
and invariants that are easy to break.

## What this is

An in-browser RAG chatbot for Christie projector manuals:
- A Python pipeline (`pipeline/`) turns PDFs into a `.chpack` knowledge pack.
- An Angular 20 app (`assistant-ui/`) runs a chat model and a search model in
  the browser with wllama 4.0.0 (llama.cpp in WebAssembly), searches the pack,
  and answers with citations.
- No server and no model training.

## Commands

| Task | Command (from repo root unless noted) |
|---|---|
| Install app deps | `cd assistant-ui && npm install` |
| Run app | `cd assistant-ui && npm start` → http://localhost:4200 |
| Build app | `cd assistant-ui && npm run build` |
| Python env | `python3 -m venv pipeline/.venv && pipeline/.venv/bin/pip install -r pipeline/requirements.txt` |
| Rebuild pack | `pipeline/rebuild_pack.sh "Pack name"` → `dist/knowledge.chpack` + `dist/knowledge_preview.md` |
| Split only, no embedding | `python pipeline/build_pack.py --pdf sources/*.pdf --out dist/knowledge.chpack --no-embed` |
| Query a pack | `python pipeline/query_pack.py dist/knowledge.chpack "question"` |
| End-to-end test | `cd assistant-ui && npm run build && cd .. && python tests/e2e/run_e2e.py` (needs `playwright` + `python -m playwright install chromium`) |

Node `^20.19 || ^22.12 || >=24`. Python 3.9+. `llama-cpp-python` needs a C
compiler.

## Invariants: do not break these

1. **Pack vectors and the search model belong together.** Vectors in a
   `.chpack` only match the embedding model that made them. That model is
   stored inside the pack (`embedder.gguf`), and its pooling and query prefix
   are in the manifest. Changing the search model or its settings means
   rebuilding every pack. The browser checks this with the manifest's `probe`
   vector and requires similarity ≥ 0.98.
2. **Query prefix.** Queries get
   `Represent this sentence for searching relevant passages: `; pieces get
   none. This comes from the bge-small-en-v1.5 model card. It is defined once
   in `build_pack.py` (`QUERY_PREFIX`) and read from the manifest everywhere
   else.
3. **Retrieval is duplicated** in `pipeline/query_pack.py` and
   `assistant-ui/src/app/assistant/retrieval.ts`: tokenizer, stop words, BM25
   k1=1.2 b=0.75, RRF k=60, 20 candidates per list. Keep them identical, so
   the Python tool predicts browser results.
4. **Plain-HTTP support.** The app must work on `http://<ip>`, an insecure
   origin with no `navigator.storage`, no `crypto.subtle`, no WebGPU and no
   SharedArrayBuffer.
   - Do not switch to wllama's `loadModelFromUrl()` or its default cache.
   - Keep `loadModel([blob])`, IndexedDB storage (`file-store.ts`), and the
     custom `cacheManager` in `engines.ts`.
   - Test changes with `run_e2e.py --host <LAN IP>`.
5. **Chat model check.** `gguf-info.ts` refuses embedding models (by
   architecture or a `<arch>.pooling_type` key) and GGUFs without
   `tokenizer.chat_template`. Keep this check, because users mix up the two
   `.gguf` files.
6. **Pack format** is documented in README section 11. If you change it, bump
   `PACK_FORMAT` in `build_pack.py` and the format check in `pack-reader.ts`
   together.
7. **Large files** (`*.gguf`, `*.chpack`, `*.pdf`) are tracked with Git LFS
   (`.gitattributes`). Do not commit them as regular blobs.
8. **`historyTurns` stays 0** unless you re-test. With 2, Qwen3-0.6B
   answered a new question by repeating the previous answer word for word.
   `slice(-0)` returns the whole array, so the call site handles 0 explicitly.
9. **Lazy-loaded wllama.** wllama is imported dynamically in `engines.ts`; do
   not import it eagerly. Its wasm is copied by the `assets` entry in
   `assistant-ui/angular.json`.

## Where things are

- App state and settings: `assistant-ui/src/app/assistant/assistant.service.ts`
  (`ASSISTANT_CONFIG`).
- Prompt: `assistant-ui/src/app/assistant/prompt.ts`.
- PDF splitting rules: top of `pipeline/build_pack.py` (`HEADER_FRACTION`,
  `FOOTER_FRACTION`, `SKIP_TITLES`, `MIN_BODY_WORDS`). Sections come from PDF
  bookmarks; PDFs without bookmarks are rejected by design.

## Verifying a change

1. `cd assistant-ui && npm run build` must succeed with no errors.
2. After pipeline changes, run `rebuild_pack.sh` and check the piece count and
   `knowledge_preview.md`. Then try `query_pack.py` on a few known questions,
   e.g. "How do I change the projector hostname?" →
   `Operating the projector > Changing the projector hostname`.
3. `python tests/e2e/run_e2e.py` must print `All checks passed.`
4. Check answers against the manual text: the expandable sources under each
   answer show it. Do not claim accuracy without a test set.
