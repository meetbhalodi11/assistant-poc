# Projector assistant (in-browser RAG chatbot) — POC

A chat assistant that runs entirely inside the user's browser and answers
questions from Christie PDF manuals. It uses **retrieval-augmented generation
(RAG)**: for each question it finds the most relevant manual sections and gives
them to a small language model, which answers from that text only and cites it.
Nothing is sent to any server, and no model training is involved.

Two files make it work, and a user drops both into the web UI once:

| File | What it is | Size | Changes when |
|---|---|---|---|
| `models/Qwen3-0.6B-Q4_0.gguf` | Chat model (writes answers) | 429 MB | You decide to switch models |
| `dist/knowledge.chpack` | Knowledge pack: manual text cut into pieces + one vector per piece + the search model | 37 MB | The PDFs change |

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Requirements](#2-requirements)
3. [Quick start](#3-quick-start)
4. [How it works](#4-how-it-works)
5. [The knowledge pack pipeline (chunks and embeddings)](#5-the-knowledge-pack-pipeline-chunks-and-embeddings)
6. [When PDFs change or new PDFs arrive](#6-when-pdfs-change-or-new-pdfs-arrive)
7. [The Angular app](#7-the-angular-app)
8. [Settings you can tune](#8-settings-you-can-tune)
9. [Testing](#9-testing)
10. [Deploying](#10-deploying)
11. [Pack file format (.chpack)](#11-pack-file-format-chpack)
12. [Troubleshooting](#12-troubleshooting)
13. [Known limits](#13-known-limits)
14. [Committing this repo (Git LFS)](#14-committing-this-repo-git-lfs)
15. [Licences](#15-licences)

---

## 1. Repository layout

```
.
├── README.md               this file
├── AGENTS.md               short rules for AI coding agents working on this repo
├── .gitattributes          Git LFS rules for *.gguf, *.chpack, *.pdf
├── models/
│   ├── Qwen3-0.6B-Q4_0.gguf          chat model
│   ├── bge-small-en-v1.5-q8_0.gguf   search (embedding) model, used to build packs
│   └── MODELS.md                     sources, licences, checksums, how to swap
├── sources/                PDF manuals the pack is built from
│   └── 020-103949-03-Christie-LIT-MAN-USR-CineLifePlus2K.pdf
├── pipeline/               Python: PDFs -> knowledge pack
│   ├── build_pack.py       extract, chunk, embed, write .chpack
│   ├── rebuild_pack.sh     one command: every PDF in sources/ -> dist/knowledge.chpack
│   ├── query_pack.py       search a pack from the terminal (same search as the browser)
│   └── requirements.txt
├── dist/                   build output that is committed and distributed
│   ├── knowledge.chpack
│   └── knowledge_preview.md   every piece in readable form, for review
├── assistant-ui/           Angular 20 app (chat button + panel, drag and drop, runs the models)
└── tests/e2e/run_e2e.py    end-to-end test in headless Chromium
```

---

## 2. Requirements

| For | Needs | Notes |
|---|---|---|
| Angular app | Node.js `^20.19.0`, `^22.12.0` or `>=24.0.0`, with npm | Versions required by Angular 20 (`@angular/core` engines field). Check with `node -v`. |
| Pack pipeline | Python 3.9+ | Full build tested on Python 3.13; PDF extraction also tested on 3.10. |
| Pack pipeline | A C/C++ compiler | `llama-cpp-python` compiles llama.cpp during `pip install`. On macOS: `xcode-select --install`. |
| End-to-end test | `playwright` Python package + Chromium | `pip install playwright && python -m playwright install chromium` |
| Committing | Git + Git LFS | See [section 14](#14-committing-this-repo-git-lfs). |
| Users | Desktop Chrome, enough RAM for a 429 MB model | Only Chrome is tested; Edge, Firefox and Safari are untested. |

Pinned libraries: `@wllama/wllama` **4.0.0** (llama.cpp compiled to
WebAssembly), Angular **20.3**. Tested Python packages: `llama-cpp-python`
0.3.38, `pymupdf`, `numpy`.

---

## 3. Quick start

### Run the app

```bash
cd assistant-ui
npm install
npm start          # http://localhost:4200
```

1. Click the round chat button in the bottom-right corner.
2. Drop `models/Qwen3-0.6B-Q4_0.gguf` and `dist/knowledge.chpack` onto the
   panel, or use **Choose files…**. You can drop both at once.
3. Wait for "Starting the search model…" and then "Starting the chat model (429 MB)…".
   The question box appears when both are loaded.
4. Ask, e.g. "How do I change the projector hostname?". Each answer lists its
   sources, and each source expands to show the exact manual text.

The browser keeps both files (IndexedDB), so later visits load them
automatically. The ⋯ menu shows what is loaded, replaces files, clears the
conversation, or removes the saved files.

> **Do not drop `bge-small-en-v1.5-q8_0.gguf` as the chat model.** It is the
> search model and is already inside the `.chpack`. The app detects it and
> refuses it with a message.

### Build the pack

```bash
cd pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./rebuild_pack.sh "CineLife+ 2K User Guide"   # -> ../dist/knowledge.chpack
```

---

## 4. How it works

```
Once per release (your machine)               Every question (user's browser)
────────────────────────────────              ───────────────────────────────
sources/*.pdf                                 question
   │  build_pack.py                              │ search model -> query vector
   ▼                                             ▼
pieces of text (by PDF bookmark)              keyword search (BM25) ─┐
   │  search model (bge-small)                vector search (cosine) ─┴─ merged (RRF), best 3
   ▼                                             │  if best cosine < 0.62 -> "not found"
vectors (384 numbers per piece)                  ▼
   │                                          prompt = rules + 3 pieces + question
   ▼                                             │  chat model (Qwen3-0.6B)
dist/knowledge.chpack ──── user drops it ──►     ▼
                                              answer + [1] citations + expandable sources
```

- **Retrieval, not training.** The chat model is used unmodified. It never
  sees the PDFs; it only sees the 3 pieces pasted into each prompt. Updating
  knowledge means rebuilding the pack, not retraining.
- **Two searches, merged.** Keyword search (BM25) catches exact terms and
  codes. Vector search catches meaning: the manual says "software" where users
  say "firmware". Rankings are merged with reciprocal rank fusion (k = 60).
- **Answer only from the excerpts.** The system prompt tells the model to use
  only the pieces, give procedures as numbered steps, cite `[n]`, and reply
  "I couldn't find that in the documentation." when the pieces don't answer.
- **Off-topic questions skip the model.** If no piece is at least 0.62
  similar to the question, the app answers "not found" immediately.
- **Built-in consistency check.** Each pack stores a test vector made at
  build time. On load, the browser recomputes it and refuses the pack if the
  similarity is below 0.98, so a mismatched search model can't silently break
  retrieval.

---

## 5. The knowledge pack pipeline (chunks and embeddings)

`pipeline/build_pack.py` turns PDFs into one `.chpack` file.

### Step by step

1. **Split at bookmarks.** Each PDF's bookmark outline (the table of contents
   in a PDF viewer's sidebar) decides the sections. Each bookmark's exact
   position on the page is used, so a piece never mixes two sections. **A PDF
   without bookmarks is refused.**
2. **Clean the text.**
   - Running headers and footers are dropped: the top 8.5% and bottom 9% of
     each page (`HEADER_FRACTION`, `FOOTER_FRACTION`).
   - Tables become `cell | cell | cell` rows.
   - Sections titled "Content" or "Contents" (the PDF's own table of
     contents) are skipped.
3. **Chunk.**
   - A section becomes one piece if it fits within **350 tokens**
     (`--max-tokens`, measured with the search model's own tokenizer).
   - Longer sections are split between paragraphs; a paragraph that is too
     long on its own is split between sentences. A short previous paragraph
     is repeated at the start of the next piece for context.
   - Sections and pieces with fewer than 8 words are dropped (`MIN_BODY_WORDS`).
   - Every piece is prefixed with its section path, e.g.
     `Operating the projector > Changing the projector hostname`.
4. **Embed.**
   - Each piece (path + text) is turned into a vector by
     `bge-small-en-v1.5-q8_0.gguf` through `llama-cpp-python`.
   - Settings: CLS pooling, L2-normalised, 384 dimensions, 512-token input
     limit.
   - Queries get the prefix
     `Represent this sentence for searching relevant passages: `, as the
     bge-small-en-v1.5 model card specifies. Pieces get no prefix.
   - The browser runs the same GGUF through the same llama.cpp engine
     (wllama), so its vectors match the pack's.
5. **Write the pack.** The output is `dist/knowledge.chpack`, containing:
   - the manifest
   - `chunks.json`
   - `vectors.f32`
   - `embedder.gguf`

   It also writes `dist/knowledge_preview.md`, every piece in readable form.

### Commands

```bash
# One command for the normal case (all PDFs in sources/):
pipeline/rebuild_pack.sh "Pack name shown in the chat panel"

# Full control:
python pipeline/build_pack.py \
  --pdf sources/*.pdf \
  --embedder models/bge-small-en-v1.5-q8_0.gguf \
  --name "CineLife+ 2K User Guide" \
  --max-tokens 350 \
  --out dist/knowledge.chpack

# Only split and preview (fast; no embedding model needed):
python pipeline/build_pack.py --pdf sources/*.pdf --out dist/knowledge.chpack --no-embed

# Search a pack from the terminal (same algorithm as the browser):
python pipeline/query_pack.py dist/knowledge.chpack "How do I update the firmware?"
```

`query_pack.py` prints the top 5 sections. `K` means keyword search found the
piece, `V` means vector search did.

The build is deterministic. Rebuilding the same PDFs gives identical pieces
and vectors; only the timestamp in the manifest changes.

---

## 6. When PDFs change or new PDFs arrive

The chat model never changes for this. Only the pack is rebuilt.

1. **Put the PDFs in `sources/`.** Replace a changed manual with its new
   version, or add a new manual next to the others. Remove PDFs that no longer
   apply. Every PDF in `sources/` goes into one pack.
2. **Check the PDFs have bookmarks.** Open each one in a PDF viewer and look
   for the outline in the sidebar. A PDF without bookmarks makes the builder
   stop with an error naming the file.
3. **Rebuild:**
   ```bash
   source pipeline/.venv/bin/activate
   pipeline/rebuild_pack.sh "Name for the pack"
   ```
4. **Review `dist/knowledge_preview.md`.** Skim the new sections. Look for
   text in the wrong section, missing table rows, or leftover page headers.
5. **Spot-check search** with `pipeline/query_pack.py` on a few questions
   about the new material.
6. **Test in the app:**
   - Drop the new `dist/knowledge.chpack` (⋯ → **Replace files…**).
   - Ask your test questions.
   - Optionally run `tests/e2e/run_e2e.py`.
7. **Commit and distribute** `dist/knowledge.chpack` together with
   `dist/knowledge_preview.md` and the changed PDFs.
   - For distribution, a versioned copy name helps, e.g.
     `knowledge-cinelife2k-2026-12-12.chpack`. The app accepts any file name
     ending in `.chpack`.
   - Users only need the new pack; they keep their chat model.

What must stay in sync:
- The pack embeds the search model and records its settings, so packs are
  self-contained. You never need to ship `bge-small-en-v1.5-q8_0.gguf`
  separately.
- If you change the **search model** or its settings, rebuild every pack.
  See `models/MODELS.md`.
- Retrieval constants (stop words, BM25 parameters, RRF k = 60) are duplicated
  in `pipeline/query_pack.py` and `assistant-ui/src/app/assistant/retrieval.ts`.
  Change both together.

---

## 7. The Angular app

| File (`assistant-ui/src/app/…`) | Job |
|---|---|
| `app.ts`, `app.html` | Demo host page standing in for the projector web UI |
| `assistant/chat-widget.ts/.html/.css` | Chat button, panel, drag and drop, file picker, settings menu, sources |
| `assistant/assistant.service.ts` | State (signals), loading, asking, settings (`ASSISTANT_CONFIG`) |
| `assistant/gguf-info.ts` | Reads a GGUF header; refuses search models and models without a chat template |
| `assistant/pack-reader.ts` | Reads `.chpack` files |
| `assistant/file-store.ts` | Saves dropped files in IndexedDB; minimal storage backend required by wllama |
| `assistant/engines.ts` | wllama wrappers: `ChatEngine` (streaming chat), `EmbedEngine` (vectors) |
| `assistant/retrieval.ts` | Hybrid search (BM25 + cosine, RRF) |
| `assistant/prompt.ts` | System prompt, message building, citation parsing |

Behaviour worth knowing:
- **wllama is loaded lazily**, the first time the chat opens, so the host
  page's initial bundle does not grow. Its wasm file is copied to
  `wllama/wllama.wasm` by the `assets` entry in `angular.json`.
- **Plain HTTP.** Projectors serve the web UI over `http://<ip>`, which browsers
  treat as an insecure origin. On such pages Chrome hides WebGPU, multi-threaded
  WebAssembly, `navigator.storage` and `crypto.subtle`. wllama 4.0.0's own
  cache and downloader need the last two, so this app:
  - loads models from the dropped files with `loadModel([blob])`;
  - keeps the files in IndexedDB, which works on plain HTTP;
  - gives wllama a small IndexedDB storage backend only so its constructor
    succeeds.
- **Each projector address is a separate origin** for the browser, so users
  add the files once per projector.
- **`ng serve` adds COOP/COEP headers** (`angular.json` → serve → headers), so
  `localhost` gets multi-threading. localhost also gets WebGPU when the browser
  supports it. A plain-HTTP projector address gets neither, so it is slower.
- **Debug logging.** Drops and file handling log `[assistant] …` lines at
  debug level. Enable "Verbose" in Chrome DevTools to see them.

Scripts (in `assistant-ui/`):

| Command | Does |
|---|---|
| `npm start` | Dev server at http://localhost:4200 with live reload |
| `npx ng serve --host 0.0.0.0` | Same, reachable at `http://<your LAN IP>:4200`; opening that address gives projector-like plain-HTTP behaviour |
| `npm run build` | Production build into `assistant-ui/dist/assistant-ui/browser/` |
| `npx ng build --base-href /assistant/` | Production build for serving under `/assistant/` |

There are no unit tests (`npm test` has nothing to run); use the end-to-end
test.

---

## 8. Settings you can tune

In `ASSISTANT_CONFIG` (`assistant-ui/src/app/assistant/assistant.service.ts`):

| Setting | Default | Meaning |
|---|---|---|
| `nCtx` | 4096 | Tokens the chat model can see at once |
| `maxTokens` | 512 | Longest answer |
| `topK` | 3 | Pieces sent with each question. Fewer means faster, since the model must read them all |
| `maxExcerptChars` | 1800 | Each piece is cut to this length in the prompt |
| `historyTurns` | 0 | Earlier question/answer pairs sent with each question. Keep at 0: with 2, the model once repeated the previous answer word for word instead of answering the new question. Search uses only the current question, so history did little for follow-ups anyway |
| `minCosine` | 0.62 | Below this best similarity the answer is "not found" without running the model. In our tests, in-scope questions scored 0.66 or more and unrelated ones 0.57 or less (e.g. 0.93 for the hostname question, 0.43 for "What is the capital of France?"). Re-tune with your own test set |
| `sampling` | temperature 0.3, top_p 0.8, top_k 20, min_p 0 | Qwen3's card suggests 0.7 for non-thinking mode; 0.3 copied procedures more faithfully in our tests |
| `templateKwargs` | `{ enable_thinking: false }` | Turns off Qwen3's slow "thinking" step |
| `uncitedSourceMargin` | 0.08 | If an answer cites nothing, list only pieces this close to the best match |

The system prompt is in `assistant/prompt.ts`. In the pipeline, `--max-tokens`
sets the piece size; `HEADER_FRACTION`, `FOOTER_FRACTION`, `SKIP_TITLES` and
`MIN_BODY_WORDS` are at the top of `build_pack.py`.

---

## 9. Testing

### End-to-end (real Chromium, real models)

```bash
cd assistant-ui && npm run build && cd ..
pip install playwright && python -m playwright install chromium   # once
python tests/e2e/run_e2e.py                      # localhost (secure origin)
python tests/e2e/run_e2e.py --host <your LAN IP>  # plain HTTP, like a projector
python tests/e2e/run_e2e.py --question "How do I add a time server?"   # add your own questions (repeatable)
```

It checks:
1. A wrong file type gets a notice.
2. The search model alone is refused as a chat model.
3. All three files dropped together load, with Qwen as the chat model and a
   search check of at least 0.98.
4. Two manual questions are answered with sources, and an unrelated question
   gets "not found".
5. After a reload, the files are restored from browser storage.

Exit code 0 means everything passed. It prints each answer and its timings.
It checks that an answer has sources, **not that it is correct**: compare the
printed answers with the manual yourself.
Last result on plain HTTP: all checks passed, including 4 extra `--question`s.

### What has been verified (CineLife+ 2K User Guide, 12 Dec 2026)

Answers below were compared line by line with the manual text. They come from
one run in headless Chrome on plain HTTP, with the settings in this repo.

**Search** (`query_pack.py`). For all 7 manual questions, the right section was
among the 3 pieces sent to the model:
- "How do I update the firmware?" found "Upgrading the projector software" at
  rank 3; the manual says "software", not "firmware".
- "What is the capital of France?" scored 0.43, below the 0.62 cut-off.

**Answers:**

| Question | Result |
|---|---|
| How do I change the projector hostname? | Correct, all 4 steps |
| What does a flashing yellow LED mean? | Correct |
| How do I change the session timeout? | Correct, all 4 steps and all 6 options |
| How do I add a time server? | Correct, all 7 steps |
| How do I import a backup file? | 5 of 6 steps. Dropped step 6 ("select Overwrite" if the file exists); step 2 lost its condition "If using the touch panel control" |
| How do I upgrade the projector software? | Shortened. Dropped step 5 ("select + New Upgrade File" when the package is on your computer); merged steps 7–8 and lost "In the right pane, navigate to the upgrade file"; shortened step 2's two upload methods |
| What is the capital of France? | Declined without running the model |

Timing on the 2-core test machine (one CPU thread): first word after
10–25 s; the files restored from browser storage in 4 s after a reload.

These are spot checks, not an accuracy measurement. Measure with a test set
of real questions before drawing conclusions.

---

## 10. Deploying

The app is static files. Build it and serve `assistant-ui/dist/assistant-ui/browser/`
from any web server, including the projector's `/srv/http`:

```bash
cd assistant-ui
npx ng build --base-href /assistant/     # if served under /assistant/
```

- Serve `.wasm` as `application/wasm`. With any other type, wllama logs a
  warning and loads it a slower way.
- No special headers are required. COOP/COEP headers would enable
  multi-threading, but only on HTTPS or localhost.
- The model files are not part of the build. Users get
  `Qwen3-0.6B-Q4_0.gguf` and the `.chpack` through your chosen channel (e.g. a
  website download) and drop them into the panel.
- Do not run the model on the projector's own touch-panel browser: it has
  limited RAM.

---

## 11. Pack file format (.chpack)

```
bytes 0-7     ASCII "CHPACK01"
bytes 8-11    uint32 little-endian: header length N
bytes 12..    N bytes of UTF-8 JSON header
then          file data, concatenated
```

Header JSON:

```json
{
  "format": 1,
  "manifest": {
    "name": "CineLife+ 2K User Guide",
    "createdAt": "2026-12-12T11:28:46+00:00",
    "sources": [{ "file": "...pdf", "title": "...", "sha256": "...", "sections": 171 }],
    "chunkCount": 184,
    "embedding": {
      "file": "bge-small-en-v1.5-q8_0.gguf", "sha256": "...", "dim": 384,
      "pooling": "cls", "normalized": true, "maxTokens": 512,
      "queryPrefix": "Represent this sentence for searching relevant passages: ",
      "probe": { "text": "Represent this sentence ... turn on the projector?", "vector": [384 numbers] }
    },
    "builder": { "script": "build_pack.py", "maxTokens": 350 }
  },
  "files": [
    { "name": "chunks.json",   "offset": 0,      "length": ..., "sha256": "..." },
    { "name": "vectors.f32",   "offset": ...,    "length": ..., "sha256": "..." },
    { "name": "embedder.gguf", "offset": ...,    "length": ..., "sha256": "..." }
  ]
}
```

- **Offsets** are relative to the start of the file data (byte `12 + N`).
- **`chunks.json`** is an array of pieces:
  `{id, doc, source, section, path[], page, text}`.
- **`vectors.f32`** holds `chunkCount × dim` little-endian float32 values,
  row i belonging to piece i, L2-normalised.
- **Hashes:** the browser does not verify the sha256 values, because
  `crypto.subtle` is missing on plain HTTP. It relies on the probe check.
- **Readers:** `pack-reader.ts` (browser) and `read_pack()` in `query_pack.py`
  (Python).

---

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "…is a search (embedding) model (bert), not a chat model" | The bge file was dropped as the chat model. Drop `Qwen3-0.6B-Q4_0.gguf`. |
| "the current context does not support logits computation" | Same cause, from an older version of the app. Replace the chat model with Qwen. |
| Panel still shows the drop area after adding one file | Both files are needed; the checklist shows which is missing. |
| "Still loading. Add the files again when it finishes." | A drop arrived while files were loading; drop again after loading. |
| "The search model in this browser does not match the pack" | The probe check failed (< 0.98). Rebuild the pack with this repo's pipeline and search model. |
| `npm install` / `npm start` fails with "no package.json" | Run them inside `assistant-ui/`, not the repo root. |
| Answers slow to start | On plain HTTP the model runs on one CPU thread. Fewer pieces (`topK`) and shorter pieces (`--max-tokens`) help; HTTPS or localhost enables GPU and threads. |
| `pip install llama-cpp-python` fails | Install a compiler (macOS: `xcode-select --install`) and retry. |
| Builder: "the PDF has no bookmark outline" | Get a version of the PDF with bookmarks; the builder relies on them for sections. |
| A drop seems to do nothing | Enable "Verbose" in Chrome DevTools and look for `[assistant] drop` / `addFiles` lines; reload and drop again. |

---

## 13. Known limits

- **Long procedures.** A 0.6B model sometimes drops or merges steps in long
  procedures (see the software-upgrade and backup-import results above). Every
  answer links to the exact manual text under "sources".
- **Speed.** On plain HTTP the model runs on the CPU, single-threaded. Measure
  on your users' laptops; the timings appear under each answer.
- **Not measured.** Accuracy is not yet measured on a real test set, and the
  `minCosine` cut-off was set from a small set of test questions.
- **No follow-up questions.** Each question is answered on its own
  (`historyTurns: 0`). Users should ask complete questions.
- **Images.** Text only: pictures and diagrams in the PDFs are not read.
- **English only.** The search model and the prompt are English-only.
- **Browsers.** Tested in Chrome only.

---

## 14. Committing this repo (Git LFS)

The models, pack and PDFs are large, so they are stored with
[Git LFS](https://git-lfs.com). The rules are already in `.gitattributes`.
GitHub, for example, rejects regular files over 100 MB, and the chat model is
429 MB.

```bash
# once per machine (macOS with Homebrew; otherwise see git-lfs.com)
brew install git-lfs
git lfs install

# in the repo root
git init
git add .
git lfs ls-files        # must list the .gguf, .chpack and .pdf files
git commit -m "Projector assistant POC: in-browser RAG chatbot"
```

If `git lfs ls-files` lists nothing, LFS was not active when you ran
`git add`. Run `git rm --cached -r . && git add .` after `git lfs install`.
Check that your Git server has LFS enabled and enough LFS storage.

---

## 15. Licences

| Component | Licence |
|---|---|
| Qwen3-0.6B (chat model) | Apache-2.0 |
| bge-small-en-v1.5 (search model) | MIT |
| wllama | MIT |
| Angular | MIT |
| CineLife+ 2K User Guide | Christie Digital Systems document |

See `models/MODELS.md` for the model sources and checksums.
