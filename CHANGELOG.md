# Changelog

## v0.3.7

[Valen-0.8B](https://huggingface.co/junmo-k/valen-0.8b-ane) (Apache-2.0) joins the decision models: `anerun models install --model valen-0.8b`. On the 52 English and Korean test inputs it gave the original model's answer on all of them, with candidate probabilities within 0.0059 of the original in FP32 on both Macs. A warm server answered short inputs in 62 ms on the M4 and 42 ms on the M5 Ultra, and a 256 × 256 image in 114 ms and 85 ms.

Its graphs compute RMS norms with one shared reduction instead of a matrix product per row, read the recurrent memory once per step, and run each block of three linear-attention layers with the next attention query in one call. Together these cut its warm latency by 54–64 %; the norm change made most of the difference. The packages of the other decision models are unchanged.

Decision packages check their answers when they install, and install on any Apple silicon whose answers pass. After compiling, `anerun models install` sends a package six to eight requests that together run every compiled function: short choice and yes/no questions, inputs that reach every context size up to 4,096 tokens and, for Valen, images that reach both vision functions. The probabilities are compared with the original model run in FP32 on the CPU and with the answers on the base M4 (h16g) and the M5 Ultra (h17d). The install reports `matches_verified` when the answers are those of the verified Macs, `within_reference` when every answer still matches the original within 0.01, and otherwise stops with `selftest_failed` and keeps the previous revision. `anerun models verify` runs the same check again. On another architecture `anerun` prints a link to a prefilled chip report on GitHub.

Every package gave the same probabilities on every repeat, and the five packages verified on both Macs gave the same probabilities on the M4 and the M5 Ultra, so `matches_verified` allows only a rounding difference of 0.000001. The largest differences from the original were 0.0057 for Valen-0.8B, 0.0023 for Valen-2B, 0.0016 for Valen-4B, 0.0030 for GLiDE-0.8B, 0.0008 for GLiDE-2B, 0.0010 for GLiDE-9B and 0.0008 for Elephant-1, with the original's answer every time. These inputs also checked, for the first time, the 512-token context of every model and the large-image function of Valen-0.8B and Valen-2B. The check adds 3–27 seconds to an install on the M5 Ultra, where GLiDE-9B is the slowest, and 3–12 seconds on the M4 for the models up to 2B. On a 16 GB M4 that was already swapping, Valen-4B took two minutes.

## v0.3.6

[Valen-4B](https://huggingface.co/junmo-k/valen-4b-ane) takes the FP16 changes of the GLiDE packages. On the 52 English and Korean test inputs its largest difference in a candidate probability from the original model in FP32 fell from 0.036 to 0.0048, with the same answers, on both the M4 and the M5 Ultra; warm latency rose by at most 4 %. Graphs that did not change keep the bytes of the previous package, so `anerun models install --model valen-4b` upgrades an existing installation in place.

Installing a new revision over an earlier one no longer fails with `native_identity_failed` when a graph kept its name but changed bytes; the installer replaces that graph's cached specialization and compiles it again. This fixes upgrading GLiDE-9B and GLiDE-2B from their 0.3.3 packages.

## v0.3.5

[mistral-multimodal-embed](https://huggingface.co/junmo-k/mistral-multimodal-embed-ane) runs Mistral's Clipstral (Mistral-Multimodal-Embed-1B, Apache-2.0) on the Neural Engine: texts, images and 16-frame videos in one 1,024-dimensional space. The Core ML packages target macOS 15; the measurements below are from macOS 27. Install it with `anerun models install --model mistral-multimodal-embed`.

- **Text up to 131,072 tokens** (`--max-tokens`, 2,048 by default). Texts up to 2,048 tokens are packed into whole-model functions; longer texts attend over fixed key windows that the host merges, so no function depends on the text length. On an M4 Mac mini every tested length from 7 to 131,072 tokens matched the original model in FP32 with cosine of at least 0.99999. A warm short query took 19 ms, a 512-token text 0.10 s and a 131,072-token text 558 s.
- **Images and videos**: `embed --image` / `--video`, image and `video_url` items in `/v1/embeddings`, the MCP tools `embed_image` and `embed_video`, and image or video operands for `similarity`. Images follow the publisher's default transform, with OpenCV's `INTER_AREA` reproduced bit for bit. On the M4, 20 images matched the original with a lowest cosine of 0.99991 and seven videos with 0.9973 end to end; video frames decoded by AVFoundation are within one colour level of OpenCV's. A warm image took 40–218 ms and a video 0.80–0.87 s, decoding included.

[Valen-2B](https://huggingface.co/junmo-k/valen-2b-ane) (Apache-2.0) joins the decision models: `anerun models install --model valen-2b`. Valen-2B, Valen-4B, GLiDE-0.8B and GLiDE-2B now install on both the M4 (h16g) and the M5 Ultra (h17d), with the same answers and probability differences on both; GLiDE-9B and Elephant-1 remain M5 Ultra only until they can be verified on an M4 with 32 GB. On the 52 English and Korean test inputs, Valen-2B gave the original model's answer on 51 (the other is a near tie) with differences up to 0.0046, and answered short inputs in 164 ms on the M4 and 109 ms on the M5 Ultra.

One-off `embed` and `similarity` commands now load and self-test only the functions their inputs need, for every embedding model. With mistral-multimodal-embed a text took 0.5 s instead of 16.8 s and a video 2.0 s instead of 19.1 s. `serve`, `mcp` and `models warm` still load everything, and now warm the packed text functions after loading.

## v0.3.4

[GLiDE-0.8B](https://huggingface.co/junmo-k/glide-0.8b-ane) is the fastest decision model: `anerun models install --model glide-0.8b` on the M4 Mac mini (h16g) or the M5 Ultra Mac Studio (h17d). A warm server answered short inputs in 119 ms on the M4 and 99 ms on the Mac Studio (median). On the 52 English and Korean test inputs every answer matched the original model run in FP32, and candidate probabilities differed by at most 0.0053.

The [GLiDE-9B](https://huggingface.co/junmo-k/glide-9b-ane) package moves to the precision changes of GLiDE-2B. On the same inputs its largest difference from the original fell from 0.019 to 0.0024, with unchanged latency. The changed graph first crashed the Neural Engine's large-model compiler on the Mac Studio. The cause and the fix are in [the measurements](docs/PERFORMANCE.md#glide-9b). Reinstall with `anerun models install --model glide-9b`.

GLiDE is distributed under the Fastino Community License, which requires a separate agreement for production commercial use above its revenue threshold.

## v0.3.3

[GLiDE-2B](https://huggingface.co/junmo-k/glide-2b-ane) brings fast local decisions to the M4 Mac mini (h16g) on macOS 27: `anerun models install --model glide-2b`. The package accepts prompts of up to 4,096 tokens. On 52 English and Korean test inputs of 69–3,105 tokens, every answer matched the original model run in FP32, and candidate probabilities differed by at most 0.0036. A warm server answered short inputs in 143 ms (median). GLiDE is distributed under the Fastino Community License, which requires a separate agreement for production commercial use above its revenue threshold.

`anerun models prune` lists inactive model revisions and unused Core AI specializations, which macOS keeps in `~/Library/Application Support/coreai-cache` and does not clear on its own; `--apply` removes them.

## v0.3.2

EmbeddingGemma 2 is closer to the original model. Short queries of up to 128 tokens now reach a median cosine of 0.999995 to the original fp32 vectors (was 0.999972), texts over 2,048 tokens a lowest cosine of 0.999993 (was 0.999902), and images a median of 0.999984 (was 0.999979). Texts of 129–2,048 tokens give the same vectors as before, so existing indexes stay valid: on the public test set, new queries against old document vectors returned the same top five results for all 48 queries. On an M4 over HTTP, an 8,192-token text takes 1.33 s instead of 1.44 s and an image 518 ms instead of 488 ms; short queries and texts up to 2,048 tokens take the same time as before. To switch an existing installation, run `anerun models install --model embeddinggemma-2`; until then `anerun serve` and `anerun doctor` print a reminder.

## v0.3.1

[Valen-4B](https://huggingface.co/junmo-k/valen-4b-ane) brings local text and image decisions to the M4 Mac mini (h16g) on macOS 27. Across nine text and image inputs, every choice and token count matched the original model on both first and repeated requests. The largest candidate probability difference was 0.042 percentage points. On the tested 16 GiB Mac, six short text requests took 0.38–0.45 seconds on repeat. A 133-token image request took 0.82 seconds on repeat, and a larger 768-patch image took 1.42 seconds in a separate traced run. If you installed a v0.3.0 Valen bundle, reinstall with `anerun models install --model valen-4b` on h16g. Other chips require a matching local device-operator bundle.

## v0.3.0

ANERun can now answer questions about local data with [Elephant-1](https://huggingface.co/junmo-k/elephant-1-ane) or [GLiDE-9B](https://huggingface.co/junmo-k/glide-9b-ane) on the Apple Neural Engine. Both models accept text and structured state, and Elephant-1 also accepts images. Install a model once, then try it in the browser playground or send a request to `POST /v1/decisions` while your embedding server stays online. On an M5 Ultra Mac Studio running macOS 27, all choices across ten test inputs matched the original models, and every candidate probability was within 0.1 percentage points of its reference.

## v0.2.0

ANEEmbed is now ANERun. Alongside EmbeddingGemma 2 for text and images, ANERun supports two text embedding models with up to 32,768 tokens: PPLX produces compact int8 vectors, and Qwen3-Embedding supports retrieval instructions and configurable vector dimensions. Use `anerun playground --model ID` to rank your own documents against a query on your Mac. To keep using an existing EmbeddingGemma 2 installation, change the executable to `anerun` and add `--model embeddinggemma-2`.

## v0.1.1

`POST /tokenize` and `POST /detokenize` in llama-server's format (`add_special`, `parse_special`, `with_pieces`), so clients that measure or split their texts with llama-server's tokenizer API work unchanged; for EmbeddingGemma 2 the responses match llama-server's. Content is limited to 1 MiB, and invalid requests are refused with a `400` where llama-server is lenient. `docs/PERFORMANCE.md` now compares the M4, M5 Max and M5 Ultra in one table, measured the same way. See the README for details.

## v0.1.0

First release. EmbeddingGemma 2 text and image embeddings on the Apple Neural Engine from one dependency-free Swift binary: an OpenAI-compatible `/v1/embeddings` server, MCP over stdio and HTTP, and CLI commands. Nothing runs on the GPU and idle memory stays around 200 MB; texts up to 8192 tokens run entirely on the Neural Engine, and every function is checked against reference vectors before it serves. See the README for setup, limits and measurements.
