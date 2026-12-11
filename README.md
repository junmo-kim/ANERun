# ANERun (`anerun`)

[![CI](https://github.com/junmo-kim/ANERun/actions/workflows/ci.yml/badge.svg)](https://github.com/junmo-kim/ANERun/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Platform: macOS 15+ · Apple Silicon](https://img.shields.io/badge/platform-macOS%2015%2B%20%C2%B7%20Apple%20Silicon-lightgrey)

ANERun runs embedding and decision models locally on the Apple Neural Engine, from one Swift executable, `anerun`.

- **Embeddings** turn text, images and videos into vectors for search and retrieval. Four models, macOS 15 and later, served as an OpenAI-compatible `/v1/embeddings` API, over MCP or from the command line.
- **Decisions** answer structured questions about a situation (pick an option, say yes or no, rate on a scale) with the probability of every answer. Seven models, macOS 27, served as `/v1/decisions` or from the command line.

The models run on the Neural Engine and the CPU, never the GPU, and nothing leaves the Mac. Each model is a pinned package that `anerun` downloads, compiles for your Neural Engine and checks before it serves.

## Install

With Homebrew:

```sh
brew install junmo-kim/tap/anerun
```

or download the release binary for Apple silicon from [Releases](https://github.com/junmo-kim/ANERun/releases):

```sh
V=v0.3.7
curl -fLO "https://github.com/junmo-kim/ANERun/releases/download/$V/anerun-$V-macos-arm64.tar.gz"
tar -xzf "anerun-$V-macos-arm64.tar.gz"
mkdir -p "$HOME/.local/bin"
install -m 755 anerun "$HOME/.local/bin/anerun"
export PATH="$HOME/.local/bin:$PATH"
anerun --version
```

or build it from this checkout with Xcode 16 or newer (Xcode 27 to include decision models):

```sh
swift build -c release
mkdir -p "$HOME/.local/bin"
install -m 755 .build/release/anerun "$HOME/.local/bin/anerun"
export PATH="$HOME/.local/bin:$PATH"
anerun --version
```

The release binary is ad-hoc signed. A tarball downloaded with a browser carries a quarantine attribute; clear it with `xattr -d com.apple.quarantine anerun` (Homebrew and curl do not set it).

Decision models need more: macOS 27, and Xcode 27 with the Metal Toolchain, which compile the packages on your Mac. Each package checks its answers when it installs; the base M4 and the M5 Ultra are verified, and other Apple silicon is accepted when the check passes ([details](#decision-models)). A binary built with an older Xcode lacks Core AI: it serves embeddings, and decision commands fail with `coreai_unavailable`.

## Quick start

Embeddings. Install the model once; it downloads, compiles and warms in a few minutes:

```sh
anerun models install --model embeddinggemma-2
anerun serve --model embeddinggemma-2              # http://127.0.0.1:18180; GET /health returns 200 when ready
```

Then, in a second terminal:

```sh
curl -s http://127.0.0.1:18180/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"How do I reset my router?","input_type":"query"}'
```

Decisions, on a supported Mac:

```sh
anerun models install --model valen-0.8b
anerun serve --model valen-0.8b --port 8391        # loads the model on the first request
```

```sh
curl -s http://127.0.0.1:8391/v1/decisions -H 'Content-Type: application/json' \
  -d '{"state":"The buyer wants their money back.","questions":[{"name":"action","kind":"choice","instructions":"Select the requested action.","candidates":[{"key":"refund","description":"Return the payment."},{"key":"replace","description":"Send another item."}]}]}'
```

```text
{"model": "valen-0.8b",
 "answers": {"action": {"type": "choice", "choice": "refund", "confidence": 0.902,
                        "probabilities": {"refund": 0.951, "replace": 0.050}}},
 "usage": {"input_tokens": 59, "output_tokens": 0, "prompt_tokens_per_second": ...}, ...}
```

Each answer names the chosen candidate and gives the probability of every candidate; the [API reference](docs/HTTP-API.md#decisions) lists all fields. `anerun playground --model ID` tries either kind of model in a local browser page.

## Embedding models

| Model ID | Inputs | Maximum context | Output |
|---|---|---:|---|
| [embeddinggemma-2](https://huggingface.co/junmo-k/embeddinggemma-2-ane) | Text and images | 8,192 tokens | 768 normalized values, or normalized prefixes of 512, 256 or 128 |
| [pplx-embed-v1-0.6b](https://huggingface.co/junmo-k/pplx-embed-v1-0.6b-ane) | Text | 32,768 tokens | 1,024 signed int8 values, with prefixes of 1–1,024 |
| [qwen3-embedding-0.6b](https://huggingface.co/junmo-k/qwen3-embedding-0.6b-ane) | Text | 32,768 tokens including EOS | Normalized float vector, 32–1,024 dimensions (default 1,024) |
| [mistral-multimodal-embed](https://huggingface.co/junmo-k/mistral-multimodal-embed-ane) | Text, images and videos (16 frames) in one space | 131,072 tokens including `<s>` and `</s>` | 1,024 normalized float values |

Each server process serves one model. Select it with `--model ID` or point to a verified local package with `--model-dir DIR`. Keep each index and its queries on the same model and dimensions. The default context is 2,048 tokens; set `--max-tokens` (or `ANERUN_MAX_TOKENS`) before installing for a longer one, and use the same value when serving.

### Choosing for your memory budget

There are two separate costs: **running the model** on your Mac and **storing its vectors** in your search index. All four models ran on a 16 GB M4 Mac mini. The measurements below cover different workloads, so they establish neither a minimum RAM requirement nor a ranking of total memory use.

| Model | When to choose it | Measured M4 process memory | Raw storage per vector at full width |
|---|---|---|---:|
| EmbeddingGemma 2 | Search text and images in the same index. Text context tops out at 8,192 tokens. | 140–270 MB **idle**, with the default 2,048-token cap | 3 KiB (768 × float32) |
| PPLX | Index text up to 32K tokens and keep all 1,024 coordinates in a store that supports signed int8. | **2.24 GiB peak footprint** across loading and inference in the 32K suite | 1 KiB (1,024 × int8) |
| Qwen3 | Search text up to 32K tokens with an instruction on the query. Choose 32–1,024 float dimensions to fit your index. | **81 MiB sampled peak footprint** with a 64-token cap and short text, **1.98 GiB** in the 32K run | 4 KiB (1,024 × float32), or 128 B at 32 dimensions |
| Mistral-Multimodal-Embed | Search texts, photos and short videos in one index, or text up to 131K tokens. | 173–226 MiB after load and warm-up with the default 2,048-token cap (**404 MiB peak** with images and videos), 1.1–1.2 GiB at an 8,192-token cap | 4 KiB (1,024 × float32) |

**Leave room for ANE buffers.** Process footprint misses the memory macOS wires for the Neural Engine: several GB while a model starts or runs long inputs (system-wide 8.69 GiB in a PPLX 32K run on the M4; 5.25 GB during the EmbeddingGemma 2 startup self-test on the M5 Ultra), and little or none when idle. [Memory measurements](docs/PERFORMANCE.md#memory)

**On a memory-constrained Mac**, start with the default 2,048-token cap and raise it when a single input needs more context. For a large index, compare storage at the dimensions you intend to use. The byte counts above assume packed numeric storage and exclude index overhead. ANERun sends PPLX coordinates as JSON numbers or Float32 base64, so the index must store them as int8 to realize the 1 KiB figure.

## Decision models

| Model ID | Input | Context | Download | Verified hardware | Model license |
|---|---|---:|---:|---|---|
| [valen-0.8b](https://huggingface.co/junmo-k/valen-0.8b-ane) | Text, structured state, optional image | 4,096 tokens | 1.91 GB | M4 Mac mini (h16g), M5 Ultra Mac Studio (h17d) | Apache-2.0 |
| [valen-2b](https://huggingface.co/junmo-k/valen-2b-ane) | Text, structured state, optional image | 4,096 tokens | 5.09 GB | M4 Mac mini (h16g), M5 Ultra Mac Studio (h17d) | Apache-2.0 |
| [valen-4b](https://huggingface.co/junmo-k/valen-4b-ane) | Text, structured state, optional image | 4,096 tokens | 9.09 GB | M4 Mac mini (h16g), M5 Ultra Mac Studio (h17d) | Apache-2.0 |
| [elephant-1](https://huggingface.co/junmo-k/elephant-1-ane) | Text, structured state, optional image | 1,024 tokens | 18.84 GB | M5 Ultra Mac Studio (h17d) | MIT; Qwen base terms included |
| [glide-0.8b](https://huggingface.co/junmo-k/glide-0.8b-ane) | Text and structured state | 4,096 tokens | 1.51 GB | M4 Mac mini (h16g), M5 Ultra Mac Studio (h17d) | Fastino Community License |
| [glide-2b](https://huggingface.co/junmo-k/glide-2b-ane) | Text and structured state | 4,096 tokens | 3.77 GB | M4 Mac mini (h16g), M5 Ultra Mac Studio (h17d) | Fastino Community License |
| [glide-9b](https://huggingface.co/junmo-k/glide-9b-ane) | Text and structured state | 4,096 tokens | 15.88 GB | M5 Ultra Mac Studio (h17d) | Fastino Community License |

Allow disk space beyond the download for the compiled assets and the Core AI cache.

A decision package is compiled for your Neural Engine when it installs, and then answers a few test requests that together run every compiled function, including a long input and, for Valen, an image. Their probabilities are compared with the original model run in FP32 on the CPU and with the answers on the verified architectures: `h16g` is the base M4 and `h17d` the M5 Ultra, which give identical answers. The result is `matches_verified` when the answers are the same as on those Macs, and `within_reference` when they differ from them but every answer matches the original and no probability differs from it by more than 0.01. Anything else stops the install with `selftest_failed`, and the previous revision stays active. `anerun models verify --model ID` runs the same check again.

Other Apple silicon (M4 Pro and M4 Max, the M5, M5 Pro and M5 Max, M1 to M3) has not been tried yet. When you install a decision model on one, `anerun` prints a link to a prefilled [chip report](https://github.com/junmo-kim/ANERun/issues/new?template=chip-report.yml); opening it sends nothing until you submit it, and a report lets us list the chip. GLiDE-9B and Elephant-1 are not yet verified on `h16g`: their packages (15.9 GB and 18.8 GB) need an M4 with 32 GB, and the test Mac has 16 GB. Embedding models use Core ML and are not tied to an architecture; they were measured on the M4, M5 Max and M5 Ultra.

Each Valen and GLiDE package was compared with its original checkpoint run in FP32 on the CPU through the publisher's code: 44 short English and Korean inputs (choice and yes/no questions), 8 inputs of 622–3,105 tokens and, for Valen, one 256 × 256 image. Both Macs gave the same differences. The table gives warm median latency on the M4 Mac mini and the M5 Ultra Mac Studio, and the largest difference in a candidate probability over the text inputs.

| Model | Short inputs (M4 / M5 Ultra) | Long inputs | Image | Answers matching | Largest difference |
|---|---:|---:|---:|---:|---:|
| Valen-0.8B | 62 / 42 ms | 0.66 / 0.46 s | 114 / 85 ms | 52/52 | 0.0059 |
| Valen-2B | 164 / 109 ms | 1.88 / 1.30 s | 330 / 235 ms | 51/52¹ | 0.0046 |
| Valen-4B | 446 / 280 ms | 7.1 / 3.3 s | 1.04 / 0.70 s | 52/52 | 0.0048 |
| GLiDE-0.8B | 119 / 99 ms | 1.41 / 1.13 s | | 52/52 | 0.0053 |
| GLiDE-2B | 155 / 109 ms | 1.74 / 1.24 s | | 52/52 | 0.0036 |
| GLiDE-9B | – / 521 ms | – / 6.3 s | | 52/52 | 0.0024 |

¹ The other answer is a near tie in the original model. GLiDE-9B runs only on the M5 Ultra.

Elephant-1 was measured separately on the M5 Ultra on six inputs (English, Korean, JSON, an image and two order lists): it gave the original model's answer on all of them, with candidate probabilities within 0.0008 of the original in FP32.

The model cards describe task quality. The benchmark details have [per-size GLiDE measurements](docs/PERFORMANCE.md#glide-on-apple-m4-and-m5-ultra) and [earlier Valen-4B traces from v0.3.1](docs/PERFORMANCE.md#valen-4b-on-apple-m4).

**Built with Fastino GLiDE.** See the linked model cards for licensing and comparisons with the original checkpoints. The Fastino Community License requires a separate agreement with Fastino for production commercial use by organizations above its annual revenue threshold.

A decision server loads its model on the first request and keeps it loaded; `--idle-timeout SECONDS` releases its accelerator memory after that many idle seconds, at the cost of loading again on the next request.

## Usage

### Command line

```sh
anerun embed --model qwen3-embedding-0.6b --prompt query "How do I reset my router?"
anerun embed --model pplx-embed-v1-0.6b "Hold the reset button for ten seconds."
anerun embed --model embeddinggemma-2 --image photo.jpg --dimensions 256
anerun similarity --model qwen3-embedding-0.6b "reset the router" "hold the reset button"
anerun decide --stdin --model valen-2b < request.json   # the JSON body of POST /v1/decisions
```

`embed` (including JSONL input) and `similarity` truncate text to the model's configured context limit by default. Use `--no-truncate` to reject overlong text with `context_length_exceeded` (exit 65). An embedding row carries `"truncated": true` only when its text was clipped. A similarity result includes `truncated_indices` when clipping occurs, with `0` for the first operand and `1` for the second. `tokenize` shows the full token sequence. Commands print YAML; add `--format json` for JSON.

One-off commands load the model each time: `embed` and `similarity` load and self-test the functions their input needs, and `decide` loads the whole decision model. For regular use keep `anerun serve` running, or `anerun mcp` for an embedding model.

### Images and videos with Mistral-Multimodal-Embed

[Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) puts texts, images and short videos into one 1,024-dimensional space, so a text query can rank photos and clips. The installer downloads about 2.4 GB and compiles the packages on your Mac (335 s on an M4). To build the package yourself, see [`tools/convert`](tools/convert/README.md#mistral-multimodal-embed-1b-text) and add `--from DIR`.

```sh
anerun models install --model mistral-multimodal-embed
anerun embed --model mistral-multimodal-embed "a dog catching a frisbee on the beach"
anerun embed --model mistral-multimodal-embed --image photo.jpg
anerun embed --model mistral-multimodal-embed --video clip.mp4
anerun similarity --model mistral-multimodal-embed "a dog on the beach" --video-b clip.mp4
```

Over HTTP, images use the same items as EmbeddingGemma 2 and a video is one `video_url` item with a data URL:

```sh
printf '{"input":[{"content":[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,%s"}}]}]}' "$(base64 -i clip.mp4)" |
  curl -s http://127.0.0.1:18180/v1/embeddings -H 'Content-Type: application/json' --data-binary @-
curl -s -X QUERY 'http://127.0.0.1:18180/embed_video?format=json' -H 'Content-Type: video/mp4' --data-binary @clip.mp4
```

Images, video decoding limits and the known differences from the publisher's preprocessing are described in [Embedding models in detail](docs/EMBEDDINGS.md#mistral-multimodal-embed).

### HTTP API

An embedding server answers:

| Endpoint | |
|---|---|
| `POST /v1/embeddings` | OpenAI-compatible. `input`: string, list of strings, or (EmbeddingGemma 2 and Mistral-Multimodal-Embed) a list of llama-server image items `{"content": [{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}]}`, or (Mistral-Multimodal-Embed) a list of video items `{"content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}]}`, one video per item, data URLs only (texts, images and videos are not mixed in one request) |
| `GET /v1/models` | OpenAI's model object (`id`, `object`, `created`, `owned_by`) plus limits such as `max_context_length`, `max_image_tokens` and `dimensions`, and `image_preprocessing` for EmbeddingGemma 2 and Mistral-Multimodal-Embed; Mistral-Multimodal-Embed also adds `video` (served or not), `video_frames` (16), `max_videos` and `max_video_bytes` |
| `GET /health` | `200` ready: `{"status": "ok"}`, or `{"status": "degraded", "not_served": [...], "max_context_length", "max_image_tokens"}` when loaded functions failed the self-test (or `"selftest": "skipped"` under `--selftest skip`); `503` while loading (the first start compiles for the Neural Engine) or after a load failure |
| `POST /tokenize` | llama-server's: `{"content": "..."}` → `{"tokens": [ids]}` |
| `POST /detokenize` | llama-server's: `{"tokens": [ids]}` → `{"content": "..."}` |
| `POST /mcp` | MCP JSON-RPC, one message per request |
| `QUERY /{tool}` | `embed_text` (UTF-8 body), `embed_image` (image body), `embed_video` (video body), `similarity` (JSON body); YAML by default, `?format=json` |

A decision server answers:

| Endpoint | |
|---|---|
| `POST /v1/decisions` | `state`, `questions` and an optional base64 `image` in, one answer per question out |
| `GET /v1/models` | `{"object": "list", "data": [{"object": "model", "id": ...}]}` |
| `GET /health` | always `200` with `{"status": "ok", "loaded": true\|false}`; the model loads on the first decision |

The [API reference](docs/HTTP-API.md) gives the request and response fields, token counting, errors and HTTP limits.

### MCP

```json
{ "mcpServers": { "anerun": { "command": "anerun", "args": ["mcp", "--model", "embeddinggemma-2"] } } }
```

`anerun mcp` serves embedding models; it rejects a decision model. Tools include `embed_text` and `similarity` for every embedding model, `embed_image` for EmbeddingGemma 2 and Mistral-Multimodal-Embed, and `embed_video` (`data` base64, `videos`, or a local `path` over stdio) for Mistral-Multimodal-Embed, whose `similarity` also takes `a_video` / `b_video` (base64) or `a_video_path` / `b_video_path` (stdio). The text tools expose the context limit in `_meta["aneembed/max_context_length"]` in `tools/list`. They truncate overlong text by default and report clipping with the same fields as the CLI. Pass `"truncate": false` in the tool arguments to reject overlong text.

### Playground

`anerun playground --model ID` serves a local page: rank documents by similarity to a query with an embedding model (EmbeddingGemma 2 and Mistral-Multimodal-Embed also take images), or try decision requests with a decision model (Valen and Elephant-1 also take an image). It listens on loopback, opens your browser (`--no-open` to skip) and exits after five idle minutes or when you click Stop.

### Serve embeddings and decisions together

Start one server per model, using separate terminals and ports. For example, after installing both packages:

```sh
# Terminal 1: POST /v1/embeddings on port 18180
anerun serve --model embeddinggemma-2 --port 18180
```

```sh
# Terminal 2: POST /v1/decisions on port 8391
anerun serve --model elephant-1 --port 8391 --idle-timeout 0
```

Overlapping requests to the two servers returned the same results as separate requests ([measurement](docs/PERFORMANCE.md#embeddings-and-decisions-on-one-mac-m5-ultra)). With [llama-swap's matrix router](https://github.com/mostlygeek/llama-swap/blob/v273/docs/kb/guides/routing/groups-and-matrix.md), the set `"embeddinggemma-2 & (elephant-1 | glide-9b)"` allows the embedding server to stay loaded while the decision model changes.

## Running as a service

Choose your installed model ID for the argument after `--model`. Set the first `ProgramArguments` entry to the absolute path printed by `command -v anerun` on your Mac.

```xml
<!-- ~/Library/LaunchAgents/com.github.junmo-kim.anerun.plist -->
<plist version="1.0"><dict>
  <key>Label</key><string>com.github.junmo-kim.anerun</string>
  <key>ProgramArguments</key><array><string>/opt/homebrew/bin/anerun</string><string>serve</string><string>--model</string><string>embeddinggemma-2</string></array>
  <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>/tmp/anerun.log</string>
</dict></plist>
```

There is no authentication or TLS. To serve other machines, keep `--host 127.0.0.1` and put a reverse proxy in front.

## Managing models

`anerun models install --model ID` downloads a pinned package, verifies its files, compiles it on your Mac and warms it. Add `--from DIR` for a locally converted package, or give both `--repo OWNER/NAME` and `--revision` with a full 40-character commit SHA to override the source. `anerun models verify --model ID` checks the files and compiled state of an installed model (and runs a decision model's self-test), and `anerun doctor --model ID` reports whether an embedding model is ready to serve.

Installs for the same model share a lock. Each model has its own active revision, and the installer switches it atomically after verification and warmup. `anerun models path --model ID` shows the selected package. `anerun models warm --model ID` prepares it after a change to the package path, macOS build, executable or context limit. An embedding server also warms and self-tests before it reports ready.

Installs keep earlier revisions, and every decision model you load leaves a device specialization in `~/Library/Application Support/coreai-cache`, which macOS does not clear. `anerun models prune` lists revisions that no `current` pointer names, cached specializations that no remaining revision uses, and caches left from earlier macOS builds; add `--apply` to remove them. Pass `--keep DIR` for decision bundles you run with `--model-dir` outside the data directory. Specializations changed within the last day are kept, because another data directory may be installing. An install replaces a stale specialization of a function whose package bytes changed, so a new revision can reuse a function name from an earlier one.

## Configuration

Every option has a flag and an environment variable. Precedence is flag, then `ANERUN_*`, then the corresponding legacy `ANEEMBED_*`, then the default. Empty environment values are ignored. `anerun serve --print-config` shows each value and where it came from.

| Flag | Environment | Default | |
|---|---|---|---|
| `--model` | `ANERUN_MODEL` | required unless `--model-dir` is set | model ID |
| `--model-dir` | `ANERUN_MODEL_DIR` | required unless `--model` is set | local model package directory |
| `--data-dir` | `ANERUN_DATA_DIR` | `~/Library/Application Support/ANEEmbed` | installed models and state |
| `--host` | `ANERUN_HOST` | `127.0.0.1` | anything else exposes an unauthenticated API |
| `--port` | `ANERUN_PORT` | `18180` | |
| `--idle-timeout` | `ANERUN_IDLE_TIMEOUT` | `0` | decision server: seconds idle before it unloads the model, `0` keeps it loaded. Playground: seconds idle before it exits (default 300, `0` never) |
| `--max-tokens` | `ANERUN_MAX_TOKENS` | `2048` | embedding models: 8192 maximum for EmbeddingGemma 2, 32768 for PPLX and Qwen3, and 131072 for Mistral-Multimodal-Embed |
| `--model-name` | `ANERUN_MODEL_NAME` | selected model ID | response alias |
| `--max-body` | `ANERUN_MAX_BODY` | `72` (MiB) | 8 image data URLs of up to 8 MiB plus JSON; also what all connections together may buffer of bodies over 1 MiB ([memory](docs/PERFORMANCE.md#memory)) |
| `--max-connections` | `ANERUN_MAX_CONNECTIONS` | `64` | open HTTP connections; more are answered `503 too_many_connections` (`Retry-After: 1`) and closed |
| `--max-inputs` / `--max-images` | `ANERUN_MAX_INPUTS` / `ANERUN_MAX_IMAGES` | `2048` / `8` | embedding models: inputs and images per request (`--max-images` also counts video items) |
| `--max-video` | `ANERUN_MAX_VIDEO` | `48` (MiB) | one video's size (Mistral-Multimodal-Embed). Base64 in JSON adds a third, so keep `--max-body` above 4/3 of it; `serve` logs a note when it is not |
| `--query-concurrency` / `--image-concurrency` / `--long-concurrency` | `ANERUN_*_CONCURRENCY` | `8` / `2` / `2` | embedding models: separate lanes so long documents and images cannot hold short queries back; `--long-concurrency` also bounds concurrent `/tokenize` and `/detokenize` requests |
| `--runtime` | `ANERUN_RUNTIME` | `coreml` | embedding models: `fake` runs without a model, for testing integrations |
| `--selftest` | `ANERUN_SELFTEST` | `require` | embedding models: `skip` serves every function without the [self-test](docs/EMBEDDINGS.md#self-test): **unsafe**, a miscompiled function returns wrong vectors without an error |

## Best practices

- **Use matching vectors for search.** Index documents and embed queries with the same model, dimensions and runtime. Set `input_type` to `document` or `query` to apply the model-specific formatting described in the [API reference](docs/HTTP-API.md#embeddings).
- **EmbeddingGemma 2 image backfills: one client, 4–8 images per request.** The Neural Engine runs one call at a time, so more clients add 3–5 % throughput on an M4 while short queries sent meanwhile wait about 2.5 times longer ([measurement](docs/PERFORMANCE.md#apple-m4-16-gb-anerun-and-the-gpu-runtimes)). Downscaling very large photos on the client speeds up decoding, at the cost of pixels that differ slightly from the official preprocessing.
- **Long documents: chunk them, or raise `--max-tokens`.** The default 2048 keeps start time and memory low. Chunk long documents to embed content beyond the configured context limit. In the EmbeddingGemma 2 benchmark, chunks of about 512 tokens are best; an 8192-token text is processed at about a third of that rate ([details](docs/PERFORMANCE.md#anerun-across-machines)).

## Performance and accuracy

Warm embedding latency on a 16 GB M4:

| Model on M4 (16 GB) | Short text | Long text |
|---|---:|---:|
| EmbeddingGemma 2 | 5.1 ms at 32 tokens (warm median, in process) | 1.46 s at 8,192 tokens (warm median) |
| PPLX | 16.5 ms at 32 tokens (HTTP p50, short requests alone) | 165.79–184.06 s at 32,768 tokens (warm inference, three inputs) |
| Qwen3 | 15.1–20.3 ms at 3–32 tokens (HTTP) | 172.96 s at 32,768 tokens (one HTTP request) |
| Mistral-Multimodal-Embed | 19 ms at 9 tokens (warm median, in process); an image 40–218 ms and a 16-frame video 0.80–0.87 s, decoding included | 5.1 s at 8,192 tokens, 44.5 s at 32,768 and 558 s at 131,072 tokens (one call each) |

Cosine similarity to the original model's vectors on matching inputs:

| Model | Reference and inputs | Observed cosine |
|---|---|---:|
| EmbeddingGemma 2 | Original FP32, 14 long texts of 4,097–8,192 tokens on M4 | 0.999993 minimum |
| PPLX | Original FP32 with the publisher's int8 output quantizer, 22 inputs on M4 | 0.998850 minimum |
| Qwen3 | Original FP32, six short inputs on M4 and one 32,768-token input | 0.999802 minimum on short inputs, 0.999897 at full context |
| Mistral-Multimodal-Embed | Original FP32, 30 single inputs of 7–131,072 tokens and a batch of 32 300-token texts on M4 | 0.9999914 minimum (the batch), 0.9999943 for single texts, 0.9999993 at 131,072 tokens |
| Mistral-Multimodal-Embed images and videos | Original FP32 with the publisher's transform and OpenCV video reader, 20 images and 7 videos on M4 | 0.99991 minimum for images, 0.9973 for videos end to end (0.99993 on identical frames) |

Decision model accuracy is in the [decision model table](#decision-models). The [benchmark details](docs/PERFORMANCE.md) give input sets, timing boundaries and memory measurements, and [Embedding models in detail](docs/EMBEDDINGS.md) compares EmbeddingGemma 2 with llama.cpp, MLX and PyTorch.

## How it works

Each model ships as a portable source package: Core ML for embeddings, Core AI graphs for decisions. `anerun` compiles the package on your Mac for its Neural Engine and warms it at its installed path; a new executable, package path or macOS build can trigger compilation again. The Neural Engine runs fixed-shape graphs, so each model has one function per input size and packs short inputs together. Its compiler can return wrong numbers without an error, so every embedding function is checked against golden outputs when it loads, and a decision package's answers are checked against reference answers when it installs. [Embedding models in detail](docs/EMBEDDINGS.md) describes the graphs, the self-test and known pitfalls; the [DecisionRuntime package](Packages/DecisionRuntime/README.md) covers decision packages.

## Build and test

```bash
swift build -c release
CI=true swift test                           # unit, golden and fake-runtime contract tests
Tests/Integration/release-binary-launch-smoke.sh .build/release/anerun
swift run -c release jpeg-fuzz --iterations 200000 Tests/Fixtures/images   # JPEG decoder mutation fuzzing
ANEEMBED_TEST_MODEL_DIR=/path/to/model swift test --filter ModelTests   # real model, needs the ANE
anerun bench --model embeddinggemma-2 --image photo.jpg --buckets --breakdown
```

The test binary is another executable, so the first `ModelTests` run compiles the model for the Neural Engine again (minutes).

[`tools/convert`](tools/convert/README.md) builds the packages from pinned model revisions. Its reproducibility checks cover weights, normalized programs and self-test data.

## Documentation

- [HTTP API reference](docs/HTTP-API.md): request and response fields, errors and HTTP limits
- [Embedding models in detail](docs/EMBEDDINGS.md): graphs, image inputs, the self-test and known pitfalls
- [Performance and memory](docs/PERFORMANCE.md): benchmark inputs, timings and memory measurements
- [DecisionRuntime](Packages/DecisionRuntime/README.md): decision packages and their runtime
- [Converter](tools/convert/README.md): building model packages from the original checkpoints
- [Agent skill](skills/anerun/SKILL.md): how a coding agent embeds with `anerun`
- [Changelog](CHANGELOG.md)

## License

MIT for this code. The model packages keep their own licenses; the decision model table lists them for the decision models. EmbeddingGemma 2 by Google DeepMind is Apache-2.0. The converter builds its text and vision packages from the Google checkpoint. EmbeddingGemma 2 is also subject to the Gemma Prohibited Use Policy. pplx-embed-v1-0.6b by Perplexity AI is MIT. Qwen3-Embedding-0.6B by Qwen is Apache-2.0. Mistral-Multimodal-Embed-1B by Mistral AI is Apache-2.0. See the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy), [NOTICE](NOTICE) and the decision models' [NOTICE](Packages/DecisionRuntime/NOTICE).
