# Clipstral tokenizer fixtures

`tokenizer.json.xz` contains the unmodified `tokenizer.json` (Mistral Tekken) from the
[Mistral-Multimodal-Embed-1B revision](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/4d0e936674cff0439f1727058fcf98fc15066090)
(Apache-2.0). Its uncompressed SHA-256 is `4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471`.

`golden.jsonl.xz` holds 13,779 rows and 1,028,812 IDs.
Its uncompressed SHA-256 is `2e694c3c96a18b50cffd3e348860389fc2df7fb5dfe1f69b8c5a980ab36e017b`.
The texts are synthetic cases (mixed case such as `HTTPServer`, titlecase and modifier letters,
combining marks, `/` after punctuation, whitespace runs), every added-token literal alone and embedded,
seeded mixes of multilingual sentences and code, seeded samples weighted toward the letter and mark
categories of the split pattern, every text of the Qwen golden set, and Markdown, Swift, Python and
shell text of this repository at v0.3.4
([`233e3f72`](https://github.com/junmo-kim/ANERun/commit/233e3f725cb643953f471c0f7d0f3bc3f7570728)).

The reference is [Hugging Face tokenizers 0.23.3](https://pypi.org/project/tokenizers/0.23.3/).
The golden `ids` use `add_special_tokens=True` (`<s>` A `</s>`) and the default
`encode_special_tokens=False`, corresponding to `parseSpecial: true`. The generator checks that
`add_special_tokens=False` gives the same IDs without `<s>` and `</s>`, and that HF truncation to
half the length keeps both and clips the body, as `encodeForEmbedding(limit:truncate:)` does.
A row has `plain` when `encode_special_tokens=True` without the template (`parseSpecial: false`)
differs from the body. The golden `pieces` record the isolated regex split of the raw text, before
added-token handling. The split's Unicode classes come from `scripts/golden/pin_hf_classes.py`.

To regenerate from the repository root, use Python 3.12 (its `unicodedata` selects the category
samples) with `tokenizers==0.23.3` installed.

```sh
curl -fL -o /tmp/clipstral-tokenizer.json \
  https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/resolve/4d0e936674cff0439f1727058fcf98fc15066090/tokenizer.json
python Tests/Fixtures/Clipstral/make_golden.py /tmp/clipstral-tokenizer.json
python scripts/golden/pin_hf_classes.py
```
