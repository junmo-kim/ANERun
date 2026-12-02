# Changelog

## Unreleased

`mistral-multimodal-embed` adds the text tower of [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) (Clipstral): normalized 1,024-dimensional text embeddings in the space the model shares with images and videos. A text can be as long as `--max-tokens` allows, up to 131,072 tokens (2,048 by default): texts up to 2,048 tokens are packed several per call into whole-model functions, and longer texts attend over fixed key windows, so no Core ML function depends on the text length. On an M4 Mac mini, 30 texts of 7–131,072 tokens and a batch of 32 300-token texts matched the original model in FP32 with a lowest cosine of 0.9999914. Warm, a short query took 17–19 ms, a 512-token text 0.10 s, a 2,048-token text 0.60 s, the 32-text batch 2.6 s and a 131,072-token text 558 s. All functions share one 1.0 GB copy of the weights. Build the package with `tools/convert` and install it with `anerun models install --model mistral-multimodal-embed --from DIR`.

The same model embeds images and videos into that space: `anerun embed --image` / `--video`, image and `video_url` items in `/v1/embeddings`, the MCP tools `embed_image` and `embed_video`, `QUERY /embed_video`, and image or video operands for `similarity`. Images follow the publisher's default transform (longer side 448 px, OpenCV's `INTER_AREA` reproduced bit for bit); a video gives one vector of 16 evenly spaced frames at 224 px. On the M4, 20 images matched the original model in FP32 with a lowest cosine of 0.99991 and seven videos with 0.9973 end to end (0.99993 on identical decoded frames: AVFoundation's frames are within one colour level of OpenCV's). A warm image took 40–218 ms by size and a 16-frame video 0.80–0.87 s, decoding included. The image and video package installs into the same directory as the text package, with its own load-time self-test. A video is limited by `--max-video` (48 MiB, which fits the default `--max-body` as base64).

After loading, `serve` and `models warm` now run the packed text functions until they are warm, and the text runtime reuses its input buffers: the first text of each size took 0.36–2.7 s on the M4 instead of 0.02–0.60 s, and now takes at most 0.08 s more than later ones.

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
