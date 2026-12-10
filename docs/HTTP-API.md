# HTTP API reference

`anerun serve` answers HTTP/1.1 on loopback (port 18180 by default). An embedding server and a decision server are separate processes with different endpoints, listed in the [README](../README.md#http-api).

## Embeddings

Request fields of `/v1/embeddings`:

- `encoding_format` is `float` (a JSON numeric array) or `base64` (little-endian Float32 bytes for every embedding model). With pplx the numeric values are signed int8 coordinates in either encoding.
- `dimensions` defaults to the model's full output width. EmbeddingGemma 2 and Qwen3 normalize the selected prefix; Mistral-Multimodal-Embed always returns 1,024 values. pplx takes the prefix of the mean-pooled vector, applies `tanh`, scales by 127 and rounds to signed int8 codes. Use cosine similarity to compare quantized vectors.
- `input_type` accepts `query` and `document`. EmbeddingGemma 2 adds the corresponding prompt prefix. PPLX embeds the provided text as-is in either mode. Qwen3 adds its retrieval instruction to queries and uses document text as supplied. Mistral-Multimodal-Embed embeds the text as given, as its model card does. For a custom Qwen3 instruction, pass the full `Instruct: …\nQuery:…` text and omit `input_type`. Images require EmbeddingGemma 2 or Mistral-Multimodal-Embed, videos Mistral-Multimodal-Embed.
- `truncate` defaults to `true` for text. Clipped response items carry `"truncated": true`. Send `false` to reject text over the configured context limit with `400 context_length_exceeded`.
- The response names the server's selected model or its `--model-name` alias. The request's `model` and `user` fields are accepted and ignored.

`usage.prompt_tokens_per_second` reports effective input throughput. It divides the tokens actually used across the batch by elapsed processing time, including tokenization or image preparation, scheduling and inference. The timer starts after HTTP parsing and ends before JSON serialization. llama-swap v273 reads this oMLX-compatible field for `/v1/embeddings`.

`usage.prompt_tokens` counts the model tokens used. EmbeddingGemma 2 includes `<bos>` and `<eos>` for text and counts an image as its soft tokens plus four. PPLX has no automatic boundary tokens. Qwen3 counts the appended EOS token and any query instruction. Mistral-Multimodal-Embed counts `<s>` and `</s>`, an image as its merged 28 × 28 px tokens (16–256) and a video as those of its 16 frames. Errors use OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`. Server-side failures carry a stable code and a generic message, with details in the server log. Invalid UTF-8 in JSON bodies receives `400 invalid_json`; raw `QUERY /embed_text` receives `400 invalid_utf8`.

`/tokenize` and `/detokenize` use the selected model's vocabulary. For pplx, `add_special` has no effect and `parse_special` controls recognition of the tokenizer's special tokens. `/tokenize` accepts at most 1 MiB of text, counts beyond the embedding limit and can return token pieces via `with_pieces`. `/detokenize` decodes the IDs back to text, including special tokens, and replaces invalid UTF-8 with U+FFFD. The response is capped at 1 MiB plus any boundary token bytes. Content over these limits receives `413 content_too_long`.

For EmbeddingGemma 2, `add_special` defaults to `false` and adds `<bos>` and `<eos>` when enabled. `parse_special` defaults to `true` and recognizes control tokens such as `<bos>`. The six user-defined tokens such as `<|channel>` are always recognized. A token piece contains the ID and its text or, for incomplete UTF-8, its bytes. `--long-concurrency` bounds the number of parallel tokenize and detokenize requests.

For valid requests the responses were compared with llama-server's (b12428 with `ggml-org/embeddinggemma-2-GGUF`) and are identical: every option combination on 16 hand-written texts (spaces, newlines, emoji, CJK compatibility characters, byte-fallback characters, control and user-defined added tokens), default options and `add_special` on 311 texts sampled from the tokenizer golden set, and `/detokenize` of all their ids. Where llama-server is lenient this API is strict, like the rest of it: a missing or non-string `content` (llama-server returns no tokens, and accepts an undocumented list of strings and ids), a missing `tokens` (llama-server returns empty content) and a flag that is not a boolean (llama-server uses the default) are `400`, and an id outside the vocabulary is `400 invalid_token` with `param: tokens[i]` (llama-server answers `500`).

## Decisions

A decision server (`anerun serve --model valen-2b`, for example) answers `POST /v1/decisions`, `GET /v1/models` (`{"object": "list", "data": [{"object": "model", "id": ...}]}`) and `GET` or `HEAD /health` (always `200` with `{"status": "ok", "loaded": true|false}`; the model loads on the first decision). `anerun decide --stdin` takes the same JSON and prints the answer as YAML (`--format json` for JSON).

Request fields:

- `state` (string, required): the situation to judge. Pass JSON state as its serialized text; property order and whitespace are kept.
- `questions` (array, required): each has a `name`, an `instructions` sentence and a `kind`:
  - `choice`: pick one of `candidates`, each `{"key", "description"}`. The answer has `choice`, `probabilities` per key and a `confidence`.
  - `noul`: a yes/no predicate without candidates. The answer's `noul` is the probability of yes; GLiDE also returns a `confidence`.
  - `score`: rate on levels given as `candidates` with keys `"0"`, `"1"`, … in order (at least two; Elephant-1 takes up to ten). Valen and Elephant-1 return the expected level as `score`, with `probabilities` per level, a `confidence` and the levels' descriptions as `legend`. GLiDE returns the most probable level as `score` and the expected level as `expected_level`, with `probabilities` and a `confidence` but no `legend`.
- `image` (string, optional): the image file's bytes in base64, not a `data:` URL, for Valen and Elephant-1.
- `model` (string, optional): if present, it must name the served model.
- `truncate` (boolean, default `true`): when the prompt exceeds the model's context, keep the longest whole-character prefix of `state` that fits; questions, candidates and the image are always kept. Send `false` to reject such a request instead.

Questions and candidates keep their order. Each answer is keyed by its question's `name`:

```json
{"model": "valen-0.8b",
 "answers": {
   "action":  {"type": "choice", "choice": "refund", "confidence": 0.81, "probabilities": {"refund": 0.905, "replace": 0.094}},
   "damaged": {"type": "noul", "noul": 0.994},
   "upset":   {"type": "score", "score": 1.68, "confidence": 0.52, "probabilities": {"0": 0.062, "1": 0.196, "2": 0.743},
               "legend": {"0": "Calm", "1": "Annoyed", "2": "Angry"}}},
 "usage": {"input_tokens": 156, "output_tokens": 0, "prompt_tokens_per_second": 253.5},
 "internal_usage": {"compute_tokens": 156}}
```

`usage.truncated: true` appears only when `state` was clipped. `usage.input_tokens` counts the logical input tokens, and `usage.prompt_tokens_per_second` divides the tokens the model processed by the processing time, excluding model loading and queueing. Valen and Elephant-1 also report `internal_usage.compute_tokens`, the tokens the backbone processed. Errors use the same OpenAI error shape as the embedding API, for example `invalid_decision_request` for malformed JSON and `invalid_decision_input` for a question the model cannot take.

## MCP over HTTP and stdio

On an embedding server the MCP tools (`embed_text`, `similarity`, `embed_image`, `embed_video`) are also reachable over HTTP as `POST /mcp` and as one-shot `QUERY /{tool}?<options>`. For a strict `QUERY` call, use `?truncate=false` or put `"truncate": false` in the JSON arguments body. Over stdio a message (one line) is limited to `--max-body`: a longer one is skipped and answered with a `-32600` error (`id` null). At most 16 messages are handled at once; further input is not read until one finishes. `embed --stdin` and `tokenize --stdin` stop with `line_too_long` (exit 65) at a line over `--max-body`. `embed_image` checks the number of images before decoding any of them, and each image's size before decoding it.

## HTTP protocol

Both kinds of server use the same HTTP handling. HTTP/1.1 with keep-alive. `HEAD /health` answers with the `GET` response's headers, `Content-Length` included, and no body. A body needs `Content-Length`: chunked uploads are `411`, and ambiguous framing (`Transfer-Encoding` with `Content-Length`, other transfer codings, or repeated `Content-Length` headers with different values) is `400` and closes the connection. A request head must arrive within 60 s (of connecting, or of the previous response on a kept-alive connection); a body may take longer as long as no pause between its bytes exceeds 60 s. A response must be sent within 60 s plus 1 s per 64 KiB; a client that stops reading is disconnected, so it cannot hold a connection slot.
