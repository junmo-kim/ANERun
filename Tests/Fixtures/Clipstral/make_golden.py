"""Rebuild the Clipstral (Mistral Tekken) HF corpus and model fixture from pinned public sources."""
import argparse
import hashlib
import json
import lzma
import random
import subprocess
import sys
import unicodedata
from pathlib import Path

import tokenizers
from tokenizers import Regex, Tokenizer, pre_tokenizers

ROOT = Path(__file__).resolve().parents[3]
# ANERun v0.3.4: the public source text of the "repo-*" rows.
REVISION = "233e3f725cb643953f471c0f7d0f3bc3f7570728"
MODEL_SHA256 = "4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471"
QWEN_GOLDEN_SHA256 = "8830d983af6e957dd7a4a2b2cefaa876fd3f646dc5969cfb7875aee9a8953731"
GOLDEN_SHA256 = "2e694c3c96a18b50cffd3e348860389fc2df7fb5dfe1f69b8c5a980ab36e017b"
SEED = 20261202
BOS, EOS = 1, 2

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "HTTPServer handles XMLHttpRequest and parseJSONResponse in iOS and macOS.",
    "McDonald's iPhone eBay O'Neill DESIGN-Review TODO: FIXME(v2)",
    "Hello, World! It's 3:45 PM on 2026-12-02; the price is $1,234.56 (≈ €1.1k).",
    "한국어 문장은 띄어쓰기와 받침이 있습니다. 서울특별시 강남구 테헤란로 123번길",
    "임베딩 모델의 토크나이저가 HF와 토큰 단위로 일치해야 합니다!",
    "日本語の文章です。東京都渋谷区で「カタカナ」とひらがなを混ぜます。",
    "ｶﾀｶﾅ半角とＦｕｌｌｗｉｄｔｈ　全角スペース。",
    "中文简体与繁體字混合，北京市海淀区。人工智能（AI）正在改变世界。",
    "Ελληνικά: Η γρήγορη καφέ αλεπού. ΣΊΣΥΦΟΣ ς σ",
    "Русский текст: Съешь же ещё этих мягких французских булок.",
    "العربية: النص العربي مع أرقام ١٢٣ وتشكيل مُشَكَّل.",
    "עברית: שלום עולם, זה טקסט בעברית.",
    "हिन्दी: नमस्ते दुनिया, यह एक परीक्षण है।",
    "ภาษาไทย: สวัสดีชาวโลก นี่คือการทดสอบ",
    "Tiếng Việt: Xin chào thế giới, đây là bài kiểm tra.",
    "Deutsch: Größenwahn, Straße, ÄÖÜäöüß; Français: garçon, élève, cœur.",
    "Español: ¿Dónde está la biblioteca? ¡Olé! Ñandú.",
    "Türkçe: İstanbul, ıspanak, Iğdır.",
    "Titlecase digraphs: ǅungla ǈubljana ǋjegoš ǲ ᾈ ᾩ",
    "Modifier letters: ʰʲʷ ˀ ˈstress ꜰ ᵃᵇᶜ ー々〻",
    "Combining: e\u0301 a\u0300 n\u0303 A\u030a Z\u0335 q\u0307\u0323 \u0915\u093f",
    "Emoji: 🇰🇷🇯🇵 👩‍💻 🧑🏽‍🚀 ❤️‍🔥 1️⃣ #️⃣ 👍🏻 🙌",
    "Math: ∑_{i=1}^{n} x_i² ≤ √(a+b) ∞ ≠ ±0.5 ½ ⅔ Ⅻ",
    "path/to/file.swift ../../a/b//c https://example.com/a/b?c=1&d=2#frag",
    "snake_case camelCase PascalCase SCREAMING_CASE kebab-case dot.case",
    "numbers 0 12 345 6789 01234567890 3.14159 1e-10 0xFF 0b1010 1_000_000",
    "tabs\tand\tnewlines\nwith\r\nCRLF\rand trailing spaces   \n\n\n  ",
    "<s>[INST] What is the capital of France? [/INST]Paris</s>",
    "[AVAILABLE_TOOLS][{\"name\": \"search\"}][/AVAILABLE_TOOLS][TOOL_CALLS]",
    "<unk> <pad> [IMG][IMG_BREAK][IMG_END] <SPECIAL_42> <SPECIAL_999>",
]

CODE = [
    'func f(_ s: String) -> String {\n  "👋 " + s\n}\n',
    "def f(xs):\r\n\treturn [x**2 for x in xs if x % 3]\n",
    '{"a":[true,null,32],"b":"안녕","c":"\\n","d":"<s>"}',
    "#include <stdio.h>\nint main(void) { printf(\"%d\\n\", 42); return 0; }\n",
    "SELECT u.id, COUNT(*) AS n FROM users u WHERE u.name LIKE 'A%' GROUP BY 1;",
    "const re = /^[a-z]+\\/\\d{2,}$/gi; // comment /* block */\n",
    "<html><body><div class=\"x\">Hello &amp; <b>bye</b></div></body></html>",
    "fn main() {\n    let v: Vec<u8> = vec![1, 2, 3];\n    println!(\"{:?}\", v);\n}\n",
    "$ curl -fsSL https://x.y/z | sh -s -- --flag=1 >/dev/null 2>&1\n",
    "| a | b |\n|---|---|\n| 1 | 2 |\n\n> quote\n- item\n  - nested\n",
]


def verify(data, expected):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise SystemExit(f"SHA-256 mismatch: expected {expected}, got {digest}")
    return digest


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def repo_texts(rng):
    paths = [p for p in git("ls-tree", "-r", "--name-only", REVISION).decode().splitlines()
             if p.endswith((".md", ".swift", ".py", ".sh"))]
    blocks = []
    for path in paths:
        text = git("show", f"{REVISION}:{path}").decode("utf-8")
        blocks += [b for b in text.split("\n\n") if b.strip()]
    whole = [(f"repo-file-{name}", git("show", f"{REVISION}:{name}").decode("utf-8"))
             for name in ("README.md", "CHANGELOG.md")]
    unique = sorted(set(blocks))
    rng.shuffle(unique)
    return whole + [(f"repo-block-{i}", b) for i, b in enumerate(unique[:1000])]


def qwen_texts():
    raw = lzma.decompress((ROOT / "Tests/Fixtures/Qwen/golden.jsonl.xz").read_bytes())
    verify(raw, QWEN_GOLDEN_SHA256)
    for line in raw.splitlines():
        row = json.loads(line)
        yield "qwen-" + row["name"], row["text"]


def category_pools():
    pools = {}
    for n in list(range(0xD800)) + list(range(0xE000, 0x30000)):
        pools.setdefault(unicodedata.category(chr(n)), []).append(chr(n))
    pools["Zs"] = pools.get("Zs", []) + [" "] * 50
    pools["Cc"] = ["\r", "\n", "\t", "\r\n", "\x0b", "\x0c", "\x85", "\0"]
    pools["/"] = ["/", "//", "/\n", "\r\n/"]
    pools["ASCII"] = [chr(n) for n in range(32, 127)]
    return pools


def examples(config, rng):
    fixed = {
        "empty": "",
        "space": " ",
        "newline": "\n",
        "crlf-runs": "a\r\n\r\n  \r\n\t b\n\n\nc  \n",
        "korean-nfd": "\u1112\u1161\u11ab\uae00 \ud55c\uae00 \uac01",
        "mixed-case": "HTTPServer HTTPServerError XMLParser iOSApp ABCdef abcDEF AbCdEf A a",
        "case-after-mark": "A\u0301b \u0301A Ab\u0301C \u00c0B\u0301c \u01c5\u01c5 \u01c5a a\u01c5",
        "lm-lo-mix": "ʰA ʰa Aʰ aʰ 々A A々 ー日本 カナA",
        "punct-slash": "a!/ b?// c.\n/ d,/\r\n e ;/ x/ //y /// ////",
        "digits": "0123456789 １２３４ ١٢٣ Ⅲ ³፩ 𝟘𝟙",
        "spaces": " \t\r\n\r\n  \n  a\t  ! \u0085\u00a0\u2003\u2028\u2029\u3000  ",
        "controls": "\0\u000b\u000c\u001c\u001d\u001e\u001f\u007f\ufeff\uffff",
        "partial-special": "<s <s/> </s <SPECIAL_ <SPECIAL_1000> [INST [/INST [inst] <S> </S>",
        "astral-letters": "𝐀𝐁𝐂 𝐚𝐛𝐜 𐐀𐐨 𞤀𞤢 𠀀𪚥 𓀀",
        "overlaps": "a" * 963 + "!" * 1025 + " " * 8193 + "/" * 300,
    }
    for name, text in fixed.items():
        yield name, text
    for i, text in enumerate(SENTENCES):
        yield f"sentence-{i}", text
    for i, text in enumerate(CODE):
        yield f"code-{i}", text
    literals = [x["content"] for x in config["added_tokens"]]
    for i, lit in enumerate(literals):
        yield f"literal-{i}", lit
        yield f"embedded-{i}", "a" + lit + lit + "\u0301\ud55c"
    yield "adjacent-literals", "".join(literals[:200])

    pieces = SENTENCES + CODE + literals[:40]
    seps = [" ", "", "\n", "\r\n", "\t", "/", " / ", "  ", "\n\n", "1", "!", "\u0301"]
    cases = [str, str.upper, str.lower, str.title, str.swapcase]
    for i in range(1500):
        parts = [rng.choice(cases)(rng.choice(pieces)) for _ in range(rng.randint(1, 4))]
        text = "".join(p + rng.choice(seps) for p in parts)
        lo = rng.randrange(len(text) + 1)
        yield f"combo-{i}", text[lo:lo + rng.randint(1, 400)]

    pools = category_pools()
    weights = {k: (4 if k in ("Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Me") else 1) for k in pools}
    keys = sorted(pools)
    for i in range(3000):
        text = "".join(
            rng.choice(pools[rng.choices(keys, [weights[k] for k in keys])[0]])
            for _ in range(rng.randint(1, 40))
        )
        yield f"category-{i}", text

    yield from qwen_texts()
    yield from repo_texts(rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.23.3":
        raise SystemExit("use tokenizers==0.23.3")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("use Python 3.12 (its unicodedata selects the category samples)")
    model = args.tokenizer_json.read_bytes()
    verify(model, MODEL_SHA256)
    config = json.loads(model)
    tokenizer = Tokenizer.from_str(model.decode("utf-8"))
    plain = Tokenizer.from_str(model.decode("utf-8"))
    plain.encode_special_tokens = True
    pattern = config["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    splitter = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
    truncating = Tokenizer.from_str(model.decode("utf-8"))

    rows = []
    for name, text in examples(config, random.Random(SEED)):
        ids = tokenizer.encode(text, add_special_tokens=True).ids
        body = tokenizer.encode(text, add_special_tokens=False).ids
        assert ids == [BOS] + body + [EOS], name
        # The Swift bounded encoding keeps <s> and </s> and clips the body, as HF truncation does.
        cap = max(2, len(ids) // 2)
        truncating.enable_truncation(cap)
        assert truncating.encode(text).ids == [BOS] + body[:cap - 2] + [EOS], name
        pieces = [piece for piece, _ in splitter.pre_tokenize_str(text)]
        assert "".join(pieces) == text, name
        row = dict(name=name, text=text, ids=ids, pieces=pieces)
        raw = plain.encode(text, add_special_tokens=False).ids
        if raw != body:
            row["plain"] = raw
        rows.append(json.dumps(row, separators=(",", ":")))
    golden = ("\n".join(rows) + "\n").encode("ascii")
    print(len(rows), "rows,", sum(len(json.loads(r)["ids"]) for r in rows), "ids,",
          "SHA-256", verify(golden, GOLDEN_SHA256))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [("tokenizer.json.xz", model), ("golden.jsonl.xz", golden)]:
        (args.output_dir / name).write_bytes(lzma.compress(data, preset=6))


if __name__ == "__main__":
    main()
