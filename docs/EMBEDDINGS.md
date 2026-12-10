# Embedding models in detail

The [README](../README.md) covers choosing, installing and calling the embedding models. This page keeps the per-model details: how each graph is built, the EmbeddingGemma 2 comparison with GPU runtimes, accuracy corpora, image decoding and the load-time self-test. Benchmark inputs and timing boundaries are in [PERFORMANCE.md](PERFORMANCE.md).

## How the models run

**PPLX** uses bidirectional attention and mean pooling. It uses fused functions through 8,192 tokens and tiled attention for longer inputs. The output uses the publisher's signed int8 encoding.

**Qwen3** uses causal attention and pools the last token (EOS). A packed function handles inputs up to 64 tokens. Longer inputs use per-layer functions and tiled attention. ANERun normalizes the requested output dimensions.

**Mistral-Multimodal-Embed** uses causal attention for text, pools the first `</s>` and projects to 1,024 values. Whole-tower functions of 64, 256, 512, 1,024 and 2,048 rows pack several texts per call, chosen by the same cost planner as EmbeddingGemma 2. Longer inputs run 2,048-row tiles through per-layer functions and attend to keys in fixed windows of 2,048 or 8,192 keys; the host merges the windows in FP32, so the text length is bounded only by `--max-tokens` (up to 131,072). The host also applies each layer's input RMSNorm, the final norm and the projection in FP32. Images and videos run in a second package, `ClipstralVision`, installed beside the text one: image functions of 256, 512, 768 and 1,024 patches with padding masks and the image's own RoPE tables as inputs, so one function serves every aspect ratio, and for videos one function for the vision tower of all 16 frames and one for the temporal encoder. Both packages have their own load-time self-test.

### EmbeddingGemma 2 text and vision graphs

**Fixed shapes, packed.** The Neural Engine runs fixed-shape graphs; enumerated or flexible shapes moved the whole graph to the CPU in our tests. So the model package has one function per size, all sharing one copy of the weights: `embed_64` … `embed_1280` with full attention, and above that windowed functions (below). A request's texts are packed back to back into as few calls as possible, with a block-diagonal attention mask so packed texts never see each other (positions need no reset: RoPE is relative). The planner picks the cheapest set of calls from the measured per-call latency of each size, and short queries that arrive while the Neural Engine is busy are merged into the next call.

**Windowed attention, folded.** EmbeddingGemma 2 has 24 layers; 20 of them only look 512 tokens to each side. Full attention over S rows costs S² in those layers for nothing, so the windowed functions split the rows into blocks of 512 and let each block attend to the 1536 rows around it (512 on each side), with the mask passed in as a `[S, 1536]` band. The 4 global layers attend to every row. That keeps one fixed-shape call per text up to 8192 tokens (`winl3072` … `winl8192`) and makes 1281–2048-token calls cheaper (`winp1536`, `winp2048`, which still pack). Attention uses a "fold" layout: the query heads that share a K/V head are folded into the row dimension, because the usual `repeat_interleave` layout is miscompiled (next paragraph).

**Miscompiles, and the self-test.** The Neural Engine compiler runs on your Mac and a wrong graph does not fail, it returns wrong numbers. Converting this model, the usual attention layout came back with three of four query heads zeroed in the global layers, a sliding-window mask built into the graph as a constant was computed wrongly, and padding inside the graph was correct but about 3× slower. Rebuilt with the usual layout, `winp2048`, `winl4096` and `winl8192` score cosine 0.96, 0.95 and 0.89 on the Neural Engine. The package therefore passes every mask as an input, uses the fold layout, and ships one golden test per function that `anerun` runs before serving (see [Self-test](#self-test)).

## EmbeddingGemma 2

EmbeddingGemma 2 can reuse a v0.1.1 installation at its original path. A v0.1.1 configuration needs `--model embeddinggemma-2` or `ANERUN_MODEL=embeddinggemma-2`.

### EmbeddingGemma 2 at a glance

The same 16 GB Apple M4 (macOS 27), the same inputs, warm medians, measured on a quiet machine. Every runtime runs the official google/embeddinggemma-2 model; accuracy is the lowest cosine to the official fp32 vectors over the same 26 texts. Details, versions and flags: [docs/PERFORMANCE.md](PERFORMANCE.md).

| Apple M4, 16 GB | **ANERun** (Neural Engine) | llama.cpp (Metal GPU) | MLX (Metal GPU) | official PyTorch, fp32 (MPS GPU) |
|---|---:|---:|---:|---:|
| short query (32 tokens) | **5.4 ms** | 14 ms | 15–17 ms | 59–72 ms |
| 2048-token document | **213 ms** | 406 ms | 396 ms | 616 ms |
| 8192-token document | **1.33 s** | 2.9 s | 3.5 s | 6.6 s (13.4 GB process) |
| image (official 280-token budget) | 518 ms | 575 ms¹ | **468 ms**² | 958 ms |
| 10 × 2048-token documents, one request | **2.1 s** | 4.0 s | 4.0 s | 6.4 s³ |
| 8 clients sending short queries | **440 req/s** | 189 req/s | n/a⁴ | n/a⁴ |
| process memory, idle | **140–270 MB** | 0.8–1.2 GB | 5.1–5.7 GB held | 6.7 GB |
| memory wired while idle | **none** | 2.1–2.6 GB | none | none |
| uses the GPU | **no** | yes | yes | yes |
| lowest text cosine vs official fp32 | 0.99997 | 0.999997 (BF16) / 0.99989 (Q8_0) | 0.99994 (bf16) / 0.99976 (8bit) | 1 (reference) |

ANERun and llama.cpp are measured as servers over loopback HTTP; MLX and PyTorch have no embedding server here and are measured in process, which spares them the HTTP round trip. For llama.cpp and MLX each cell shows the best of BF16 and 8-bit. The ANERun column was measured again on 2026-11-28 with the v0.3.2 package: warm HTTP medians, five rounds per case, two passes alternating with the v0.3.1 package, which reproduced its earlier numbers within 0.5 % for 8192 tokens and the image and ran up to 23 % faster for short inputs than on 2026-11-15. The other columns and the cosine row are from 2026-11-15. On an M5 Ultra ANERun took 3.4 ms, 168 ms and 1.19 s for the three text sizes with the v0.3.1 package.

¹ At `--image-min-tokens 280` (304 tokens, cosine 0.99934). llama.cpp's default budget is 134 tokens: 217 ms, but cosine 0.9963 to the official image vector.

² In process, with PyTorch and torchvision added for the image processor; its cosine to the official image vector was not measured.

³ Only with the user logged out: the process reached 13.1 GB. With apps open it ran out of memory, as did the 8192-token case (6.6 s logged out, 13.4 GB).

⁴ No embedding server; measured in process only.

### EmbeddingGemma 2 features

- **Leaves the GPU alone.** Nothing runs on the GPU, so a local LLM keeps all of it.
- **Memory the OS can take back.** The process itself uses about 140–380 MB, all of it pageable: under memory pressure it is compressed or swapped like any app. The Neural Engine's working buffers are wired only while a call runs and for about 10 s after it; idle, they are purgeable. A Metal runtime keeps its buffers wired, or held, for as long as the model is loaded. Request data is never written to disk.
- **Fast.** One Neural Engine call per text up to 8192 tokens, short texts packed together, and separate lanes so long documents and images do not hold short queries back.
- **Accurate.** Cosine ≥ 0.99994 to the official fp32 model on every public test input, texts up to 8192 tokens and images; median 0.999995 for short queries and 0.999998 for texts over 2048 tokens (see [Validation corpus](#embeddinggemma-2-validation-corpus)).
- **Checks itself.** Every model function is tested against golden outputs when it loads, and one the Neural Engine compiler got wrong is not used (see [Self-test](#self-test)).
- **OpenAI drop-in, CLI and MCP** from one binary: `POST /v1/embeddings` with text and images, `encoding_format` float/base64, Matryoshka `dimensions` 768/512/256/128; `anerun embed`, `anerun serve`, `anerun mcp`.

### EmbeddingGemma 2 trade-offs

- **The first install compiles for the Neural Engine:** about 4 minutes (M5 Ultra) to 5.5 minutes (M5 Max), plus about 6 more for `--max-tokens 8192`. The OS caches the result; an upgraded `anerun` or a macOS update compiles again. llama.cpp and MLX start in seconds.
- **llama.cpp BF16 is closer to the official vectors** (0.999997 against ANERun's 0.99997). Both are far closer than the 8-bit ports.
- **Texts over 2048 tokens need `--max-tokens 8192`**, which compiles four more functions. At start the self-test wires about 9 GB of Neural Engine buffers for about a minute; on a 16 GB Mac, start it when memory is free.
- **The Neural Engine runs one call at a time.** While a request of large images is processed, short queries wait for it (on an M4: query p90 0.28 s while one client uploads 8 photos of 12–24 MP per request, 0.66 s with three such clients). See [Best practices](../README.md#best-practices) for bulk image jobs.
- **Apple silicon and macOS 15 or later only.** Text up to 8192 tokens (2048 by default); images at the model's official 280-token budget; HEIC decodes slightly differently from the official path (see [Image input formats](#image-input-formats)).

### EmbeddingGemma 2 across machines

| ANERun, warm median | Apple M4 (16 GB) | M5 Max (64 GB) | M5 Ultra (256 GB) |
|---|---:|---:|---:|
| short query | 5.1 ms | 3.2 ms | 3.4 ms |
| 512 / 2048 tokens | 31 / 211 ms | 26 / 167 ms | 27.5 / 168 ms |
| 4096 / 8192 tokens (`--max-tokens 8192`) | 515 ms / 1.46 s | 410 ms / 1.16 s | 424 ms / 1.19 s |
| image, 280-token budget | 488 ms | 383 ms | 378 ms |

All three with `anerun bench` in process. A text runs in the smallest function that holds it, so latency steps at each function size (for example at 769, 1281, 2049, 3073, 4097 and 6145 tokens) and is flat in between.

- **Process memory**: about 140–380 MB, all pageable. A request keeps at most 3 Neural Engine calls of its short texts in flight, so even a batch of 2048 texts holds only a few input buffers (2048 × 512-token texts: 24 MiB).
- **Neural Engine buffers**: owned by the process but outside its footprint, 5.3 GB at the default settings and 13.3 GB with `--max-tokens 8192`. They are wired only while used: for about a minute after start (the self-test), and during and about 10 s after each call. Idle, none is wired and the OS may discard them; the next call recreates them, which costs up to about 0.1 s once.
- **Request bodies**: all connections share a budget of one `--max-body` (72 MiB). Bodies up to 1 MiB, which covers a single text of up to 8192 tokens, never wait; larger ones (image uploads, big batches) queue for it.
- **Images**: a JPEG streams from the decoder into the resize, so a 40-megapixel baseline JPEG adds about 4 MiB. Progressive JPEG and other formats need the whole image: up to about 310 MiB per concurrent decode.

### EmbeddingGemma 2 context and startup costs

| `--max-tokens` | 2048 (default) | 8192 |
|---|---|---|
| functions loaded | 12 (7 `embed_S`, 2 `winp`, 3 vision) | 16 (+ 4 `winl`) |
| first install, compile included (M5 Ultra) | 242 s | + 383 s |
| start with the compile cached, self-test included (M5 Ultra) | 4.9 s | 9.1 s |
| Neural Engine buffers wired during the start | 5.3 GB | 9–13 GB |
| longest text (M5 Ultra) | 2048 tokens, 171 ms | 8192 tokens, 1.19 s |

### EmbeddingGemma 2 validation corpus

The reference is google/embeddinggemma-2 in fp32 through its official `transformers` stack on the CPU. Mean pooling over all tokens followed by L2 normalization matches `sentence-transformers` at cosine 1.0000000. Every input went through `anerun` 0.3.1 with the v0.3.2 package over HTTP on a 16 GB M4 (macOS 27.0.1) with the 8,192-token cap; the previous package gives the earlier numbers on the same Mac, identical to those measured on an M5 Ultra. Inputs are public: multilingual READMEs (en/ko/ja/zh/fr) of an Apache-2.0 project, the Korean and Japanese constitutions (public domain), MIT-licensed technical documents and this repository's MIT-licensed converter source (corpus v2), cut to exact token counts with the document prompt; 13 images bundled with scikit-learn, networkx, llama.cpp and stable-diffusion.cpp plus synthetic ones, at the official 280-token budget. `usage.prompt_tokens` matched the reference token count in all 167 requests.

| Input | n | min cos | median cos |
|---|---:|---:|---:|
| text, one per request, 37–128 tokens | 24 | 0.999991 | 0.999995 |
| text, one per request, 129–512 tokens | 24 | 0.999947 | 0.999976 |
| text, one per request, 389–2048 tokens (every function size, and one token over each) | 70 | 0.999945 | 0.999976 |
| text, 10–40 short texts (9–200 tokens) per request, packed | 200 | 0.999946 | 0.999975 |
| text, 2049–4096 tokens (incl. 3072 / 3073) | 12 | 0.999976 | 0.999998 |
| text, 4097–8192 tokens (incl. 6144 / 6145) | 14 | 0.999993 | 0.999998 |
| image, one per request | 13 | 0.999960 | 0.999984 |
| images, up to 8 per request | 13 | 0.999960 | 0.999984 |

The default `--max-tokens 2048` gives the same numbers for everything up to 2048 tokens (same functions). The model package itself, checked through the Python host contract (`tools/convert/verify.py`), gives the same picture per function: 380 packed and single texts up to 2048 tokens at ≥ 0.999936 and 44 long texts at ≥ 0.999996. To reproduce: `tools/convert/fetch.py data`, `corpus.py` and `images.py` rebuild the inputs from pinned public sources, `scripts/accuracy/reference.py` writes the reference vectors (needs PyTorch and the original model), `scripts/accuracy/compare.py` queries a running `anerun serve` (standard library only).

### Image input formats

The official path reads an image with transformers' `load_image` (PIL): RGB, EXIF orientation applied, alpha dropped. `anerun` decodes JPEG with its own decoder (libjpeg-turbo's algorithms, bit-exact with PIL) and every other format with ImageIO, taking the decoded values without colour management. The cosines in this table were measured with the package of v0.3.1 and earlier; the decoded-pixel comparison does not depend on the package. Measured like the table above (over HTTP, M5 Ultra; JPEG: the 4 JPEG files among the public images), with the 13 public images re-encoded in each format (`scripts/accuracy/formats.py`; 3 files whose data URLs were over the 8 MiB limit are left out; the reference reads the same files with `load_image`, HEIC through `pillow-heif` 1.8.1, libheif 1.23.6):

| Format | Decoder | n | min cos | median cos | Decoded pixels vs PIL |
|---|---|---:|---:|---:|---|
| JPEG | own | 4 | 0.999954 | 0.999966 | identical (bit-exact on the golden test images) |
| PNG | ImageIO | 13 | 0.999954 | 0.999979 | identical |
| WebP, lossy (quality 90) and lossless | ImageIO | 26 | 0.999949 | 0.999978 | identical |
| GIF (256 colours) | ImageIO | 13 | 0.999950 | 0.999979 | identical |
| TIFF, BMP | ImageIO | 24 | 0.999954 | 0.999977 | identical |
| animated GIF / WebP / PNG (3 frames) | ImageIO, first frame | 38 | 0.999950 | 0.999979 | identical (frame 0) |
| HEIC (8-bit, written by `sips`) | ImageIO | 13 | 0.997272 | 0.999463 | differ: mean 0.4–1.0 levels, 11.8 on a noise image |
| CMYK / YCCK JPEG | ImageIO | | | | differ: mean 32, max 130 levels (synthetic test image) |

- **Animated images** use the first frame only, as the official transformers path does; other frames are ignored.
- **HEIC** is the one format that does not match: ImageIO's HEVC decode is about 0.2–0.8 levels darker per channel even on flat areas and differs strongly at sharp colour edges (chroma upsampling), compared with libheif. It is not colour management (both files and decoders are sRGB): the same HEIC pixels decoded by PIL and sent as PNG score min 0.999913. Matching it would need a HEVC decoder in `anerun`; convert HEIC to PNG or JPEG where this matters. Note that PIL itself reads HEIC only with the `pillow-heif` plugin.
- **CMYK JPEG** falls back to ImageIO, which converts colours differently from PIL.
- **Progressive JPEGs** with more than 100 scans, or with scans out of the order the format defines, are refused (`400 image_decode_failed`, "JPEG refused: …") instead of decoded; libjpeg and PIL would decode the latter with a warning. Standard progressive files (10 scans) are unaffected.
- Images are limited to 40 megapixels and to 8 MiB as a data URL (about 6 MiB of image file); formats ImageIO cannot read return `400 image_decode_failed`.

The tokenizer is checked token for token against Hugging Face `tokenizers` on 12,420 generated texts (every id must match), and image preprocessing bit for bit against `Gemma4ImageProcessor`.

## Mistral-Multimodal-Embed

Each `embed` or `similarity` command loads and self-tests only the functions its inputs need (the text size, the image bucket, or the frame and temporal functions), in the same process that answers: with the compile cache warm, `embed` took 0.5 s for a text, 0.7 s for an image and 2.0 s for a 16-frame video on the M4, wall time end to end. For repeated use keep `anerun serve` or `anerun mcp` running, which load once and also run the warm-up; MCP over stdio accepts a file `path` for `embed_video` and `embed_image` as well as base64 data.

An image is resized as the publisher's default transform does (longer side 448 px, aspect ratio kept, each side rounded up to a multiple of 28, OpenCV's `INTER_AREA`, reproduced bit for bit). A video gives one vector of 16 evenly spaced frames at 224 px through the model's temporal encoder; it is decoded with AVFoundation (MP4 or MOV, as the platform's decoders allow) and limited to `--max-video` (48 MiB by default; as base64 in JSON that is 64 MiB, within the default `--max-body` of 72 MiB, so raise `--max-body` with it). A request holds texts, images or videos, not a mix. Known differences from the publisher's Python example:

- **EXIF orientation is applied** to images, as for EmbeddingGemma 2. The publisher's quick-start opens images with PIL without `exif_transpose`, so a photo with an orientation tag gives a different vector there.
- **Video colours are within one level of OpenCV's** (FFmpeg's) frames, not equal to them: on seven test clips the end-to-end cosine to the publisher's FP32 vectors was 0.9973 or higher, and 0.99993 or higher on identical decoded frames.
- **Single-colour images are ill-conditioned in the model**: their patches differ only by position, so FP16 rounding moves the vector (cosine 0.987 and 0.999 on two such images; the publisher's own bfloat16 gives 0.941 and 0.989).

The Neural Engine keeps only some recently used functions ready. After loading, `serve` and `models warm` leave the text functions warm; the first image of each size, the first video and the first text after many other calls took 0.1–0.7 s longer on an M4 while they were made ready again, and then ran at their warm latency ([details](PERFORMANCE.md#mistral-multimodal-embed-images-and-videos-on-apple-m4)).

## PPLX at 32K tokens

For pplx, use `anerun serve --model pplx-embed-v1-0.6b --max-tokens 32768` after installing that model. The 32K path runs attention in tiles and can give short queries time between predictions. Allow several minutes for a full-length request on an M4. One-off commands load and self-test the model each time. For regular use keep `serve` or `mcp` running.

## Self-test

The EmbeddingGemma 2 package ships one golden test per function (`selftest.json` / `selftest.bin`, 16 tests, expectations from the original model in fp32), and `anerun` runs the test of every function it loads before serving. Only a function that passes in this run serves (an allowlist): one below the tolerance (cosine 0.999; packing functions also unused rows ≤ 0.001, images relative error 0.05; a package may tighten these, not loosen them), one with a NaN or infinite output, or one the package has no test for is not used. A larger function, a shorter text limit or fewer image sizes take its place, the log gives the limits that remain, `/health` reports `degraded`, and `anerun doctor` lists it (records of functions a smaller `--max-tokens` did not load are kept). On an M5 Ultra (macOS 27.0.1) every function scores cosine ≥ 0.99990; the same functions rebuilt with the usual attention layout score 0.89–0.96 on the Neural Engine and fail (see [How the models run](#how-the-models-run)).

A package needs a valid `manifest.json` with its function and file signatures. Normal loads require readable self-test data and serve only validated routes. The diagnostic option `--selftest skip` skips numerical reference checks. pplx still checks tensor signatures and test predictions for availability. Each load checks source sizes and hashes assets such as the tokenizer and the self-test files. `anerun models verify --model ID` hashes all source files and checks that local compiled packages are complete. The self-test verifies what the compiled packages compute.

## Known pitfalls

- **Graph-constant masks miscompile on the ANE.** The sliding-window mask of Gemma's local layers is an input (`local_bias`, or the `band_bias` of the windowed functions), not a constant in the graph.
- **EmbeddingGemma 2 graph shapes.** Every text function has fixed shapes (64…1280 tokens with full attention, 1536 and 2048 windowed and packable, 3072…8192 windowed for one text); several short texts are packed into one call with block-diagonal attention.
- **The first compile takes minutes**, and the OS caches the result. After changing the binary or model path, verify readiness with the same invocation you plan to use for the service. `doctor` reports the recorded warm state, and `serve` loads and self-tests before reporting healthy.
- **Memory reporting**: the Neural Engine's buffers do not show in the process footprint (`footprint -w` lists them as `(neural)`), and freed malloc pages only become reclaimable about a minute later, so short-lived measurements overstate the process's own memory and miss the Neural Engine's.
- **EmbeddingGemma 2 with llama.cpp GGUF**: text vectors are compatible; image preprocessing in llama.cpp differs from the official recipe, so image vectors are not interchangeable.
