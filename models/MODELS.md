# Models

| File | Used for | Size | Source | Licence |
|---|---|---|---|---|
| `Qwen3-0.6B-Q4_0.gguf` | Chat model: writes the answers. Users drop it into the web UI. | 429 MB | https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF (file `Qwen3-0.6B-Q4_0.gguf`) | Apache-2.0 |
| `bge-small-en-v1.5-q8_0.gguf` | Search (embedding) model: turns text into 384-number vectors. Used by the pack builder, and copied inside every `.chpack`. Users never drop it separately. | 37 MB | https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf (file `bge-small-en-v1.5-q8_0.gguf`), converted from https://huggingface.co/BAAI/bge-small-en-v1.5 | MIT |

SHA-256 checksums of the copies in this folder:

```
da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4  Qwen3-0.6B-Q4_0.gguf
ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514  bge-small-en-v1.5-q8_0.gguf
```

Check with `shasum -a 256 models/*.gguf` (macOS) or `sha256sum models/*.gguf` (Linux).

Both files are stored with Git LFS (see `.gitattributes`). If you redistribute
the chat model outside the company, Apache-2.0 requires including a copy of
its licence.

## Replacing a model

- **Chat model:** any instruct/chat GGUF with a chat template that llama.cpp
  (wllama 4.0.0) supports, sized for laptops. No pack rebuild is needed. The
  app refuses embedding models and GGUFs without a chat template. Settings
  such as the Qwen3 "thinking" switch live in `ASSISTANT_CONFIG` in
  `assistant-ui/src/app/assistant/assistant.service.ts`.
- **Search model:** changing it means rebuilding every `.chpack`, because the
  vectors in a pack only match the model that made them. Set the query prefix
  and pooling the new model's card specifies in `pipeline/build_pack.py`
  (`QUERY_PREFIX`, `LLAMA_POOLING_TYPE_*`, manifest `pooling`) and in
  `pipeline/query_pack.py`. The browser reads both from the pack manifest.
