import Foundation
import Testing

@testable import EmbedCore

@Suite("Tekken tokenizer golden (Hugging Face tokenizers)")
struct TekkenTokenizerGoldenTests {
    private struct Golden: Decodable {
        var name: String
        var text: String
        var ids: [Int32]
        var pieces: [String]
        /// HF encode_special_tokens=True without the template, present when it differs from the body.
        var plain: [Int32]?
    }

    private static let model = Result { try Fixtures.data("Clipstral/tokenizer.json.xz") }
    private static let loaded = Result { try ByteLevelBPETokenizer(data: model.get(), flavor: .tekken) }

    /// The comparison takes about 100 s on a 3-core CI runner. It runs on its own thread so it does not hold a
    /// cooperative-pool thread that timing-sensitive tests in other suites need.
    @Test func matchesAllGoldenIDsAndSplitBoundaries() async throws {
        let (lineCount, idCount, idMismatches, splitMismatches) = try await withCheckedThrowingContinuation { done in
            Thread.detachNewThread { done.resume(with: Result { try Self.compareGolden() }) }
        }
        #expect(lineCount == 13_779)
        #expect(idCount == 1_028_812)
        #expect(idMismatches.isEmpty, "\(idMismatches.count) ID mismatches: \(idMismatches.prefix(10))")
        #expect(splitMismatches.isEmpty, "\(splitMismatches.count) split mismatches: \(splitMismatches.prefix(10))")
    }

    private static func compareGolden() throws -> (Int, Int, [String], [String]) {
        let tokenizer = try Self.loaded.get()
        let lines = try Fixtures.data("Clipstral/golden.jsonl.xz").split(separator: UInt8(ascii: "\n"))
        let decoder = JSONDecoder()
        var idCount = 0
        var idMismatches: [String] = []
        var splitMismatches: [String] = []
        for line in lines {
            let record = try decoder.decode(Golden.self, from: Data(line))
            let body = Array(record.ids.dropFirst().dropLast())
            let plain = record.plain ?? body
            if record.ids.first != 1 || record.ids.last != 2
                || tokenizer.encode(record.text) != record.ids
                || tokenizer.encode(record.text, addSpecial: false, parseSpecial: true) != body
                || tokenizer.encode(record.text, addSpecial: false, parseSpecial: false) != plain
                || tokenizer.encode(record.text, addSpecial: true, parseSpecial: false) != [1] + plain + [2] {
                idMismatches.append(record.name)
            }
            // make_golden.py checks this against HF truncation.
            let cap = max(2, record.ids.count / 2)
            let expected: BoundedTokenization = record.ids.count > cap
                ? .clipped([1] + body.prefix(cap - 2) + [2]) : .ids(record.ids)
            if tokenizer.encodeForEmbedding(record.text, limit: cap, truncate: true) != expected
                || tokenizer.encodeForEmbedding(record.text, limit: record.ids.count) != .ids(record.ids) {
                idMismatches.append(record.name + " (bounded)")
            }
            var pieces: [[UInt8]] = []
            tokenizer.forEachSplit(in: record.text) { pieces.append(Array($0.utf8)) }
            if pieces != record.pieces.map({ Array($0.utf8) }) {
                splitMismatches.append(record.name)
            }
            idCount += record.ids.count
        }
        return (lines.count, idCount, idMismatches, splitMismatches)
    }

    @Test func templateKeepsBOSAndEOSAndClipsTheBody() throws {
        let tokenizer: any TextTokenizer = try Self.loaded.get()
        #expect(tokenizer.prefixIDs == [1])
        #expect(tokenizer.suffixIDs == [2])
        #expect(tokenizer.encode("") == [1, 2])
        #expect(tokenizer.encode("", addSpecial: false, parseSpecial: true).isEmpty)
        #expect(tokenizer.encode("hello world") == [1, 29706, 4304, 2])
        #expect(tokenizer.encode("hello world", addSpecial: false, parseSpecial: true) == [29706, 4304])

        let text = "한글 e\u{0301} <s>[INST] HTTPServer </s> fox"
        let full = tokenizer.encode(text)
        for cap in 2..<full.count {
            #expect(tokenizer.encodeForEmbedding(text, limit: cap, truncate: true)
                    == .clipped(Array(full.prefix(cap - 1)) + [2]))
            #expect(tokenizer.encodeForEmbedding(text, limit: cap) == .tooLong(atLeast: cap + 1))
        }
        #expect(tokenizer.encodeForEmbedding(text, limit: full.count) == .ids(full))
        #expect(tokenizer.encodeForEmbedding(text, limit: Int.max) == .ids(full))
        #expect(tokenizer.encodeForEmbedding("", limit: 2) == .ids([1, 2]))
        for limit in 0..<2 {
            #expect(tokenizer.encodeForEmbedding("", limit: limit) == .tooLong(atLeast: 2))
            #expect(tokenizer.encodeForEmbedding(text, limit: limit, truncate: true) == .tooLong(atLeast: 2))
        }
        #expect(tokenizer.encodeForEmbedding("<s>", limit: 2) == .tooLong(atLeast: 3))
        let long = String(repeating: "word ", count: 10_000)
        #expect(tokenizer.encodeForEmbedding(long, limit: 16) == .tooLong(atLeast: 17))
    }

    @Test func matchesFocusedHFReferences() throws {
        let tokenizer = try Self.loaded.get()
        // One pre-token: [Lu]* takes "HTTPS", then [Ll]+ "erver".
        var pieces: [String] = []
        tokenizer.forEachSplit(in: "HTTPServer a/\n/b") { pieces.append($0) }
        #expect(pieces == ["HTTPServer", " a", "/\n/", "b"])
        #expect(tokenizer.encode("HTTPServer") == [1, 30499, 11473, 2])
        #expect(tokenizer.encode("a/\n/b") == [1, 1097, 19602, 1047, 1098, 2])
        #expect(tokenizer.encode("\u{01C5}ungla") == [1, 1199, 1133, 1851, 2584, 2])
        #expect(tokenizer.encode("한글") == [1, 2316, 32989, 2])
        // No normalizer: a decomposed accent stays two scalars.
        #expect(tokenizer.encode("e\u{0301}") == [1, 1101, 1204, 1129, 2])
        #expect(tokenizer.encode("<s>") == [1, 1, 2])
        #expect(tokenizer.encode("<s>[INST]x</s>") == [1, 1, 3, 1120, 2, 2])

        let text = "x<s>[IMG]<SPECIAL_42>한"
        #expect(tokenizer.encode(text) == [1, 1120, 1, 10, 42, 2316, 2])
        // HF encode_special_tokens=True: every Tekken added token is special, so all become text.
        #expect(tokenizer.encode(text, addSpecial: false, parseSpecial: false)
            == [1120, 1060, 1115, 110391, 125250, 110501, 1083, 7134, 83281, 1095, 1052, 1050, 1062, 2316])
    }

    @Test func ignoreMergesEmitsWholeVocabularyPreTokens() throws {
        // Without the three merges that build "Server", only ignore_merges can produce id 11473 (HF 0.23.3).
        var json = try #require(JSONValue.parse(Self.model.get()).objectValue)
        var model = try #require(json["model"]?.objectValue)
        let merges = try #require(model["merges"]?.arrayValue)
        let kept = merges.filter { pair in
            pair.arrayValue.map { $0.compactMap(\.stringValue).joined() } != "Server"
        }
        try #require(merges.count - kept.count == 3)
        model["merges"] = .array(kept)
        for ignoreMerges in [true, false] {
            model["ignore_merges"] = .bool(ignoreMerges)
            json["model"] = .object(model)
            let tokenizer = try ByteLevelBPETokenizer(data: JSONValue.object(json).jsonData(), flavor: .tekken)
            #expect(tokenizer.encode("Server", addSpecial: false, parseSpecial: true)
                == (ignoreMerges ? [11473] : [6868, 1465]))
            #expect(tokenizer.encode("HTTPServer", addSpecial: false, parseSpecial: true) == [30499, 6868, 1465])
            #expect(tokenizer.encode("Servers", addSpecial: false, parseSpecial: true) == [44901, 1428])
        }
    }

    @Test func decodesByteLevelPiecesAndSpecialTokens() throws {
        let tokenizer = try Self.loaded.get()
        #expect(tokenizer.pieceBytes(1) == Array("<s>".utf8))
        #expect(tokenizer.pieceBytes(2) == Array("</s>".utf8))
        #expect(tokenizer.pieceBytes(999) == Array("<SPECIAL_999>".utf8))
        #expect(tokenizer.pieceBytes(4304) == Array(" world".utf8))
        #expect(tokenizer.pieceBytes(131_071) != nil)
        #expect(tokenizer.pieceBytes(131_072) == nil)
        #expect(tokenizer.pieceBytes(-1) == nil)

        let ids = tokenizer.encode("\u{0FF0}", addSpecial: false, parseSpecial: true)
        #expect(ids == [1224, 1191, 1176])
        #expect(try TokenizerResponse.content(ids, tokenizer: tokenizer) == "\u{0FF0}")
    }

    @Test func rejectsOtherFlavorsAndIncompatibleTekkenSchemas() throws {
        let qwen = try Fixtures.data("Qwen/tokenizer.json.xz")
        #expect(throws: TokenizerError.self) { try ByteLevelBPETokenizer(data: qwen, flavor: .tekken) }
        #expect(throws: TokenizerError.self) { try ByteLevelBPETokenizer(data: Self.model.get(), flavor: .qwen) }
        #expect(throws: TokenizerError.self) { try ByteLevelBPETokenizer(data: Fixtures.data("tokenizer.json.xz"), flavor: .tekken) }
        // The runtime does not serve Tekken yet.
        for model in [ModelID.pplx, .qwen3Embedding] {
            #expect(throws: TokenizerError.self) { try Self.loaded.get().checked(for: model) }
        }

        let text = String(decoding: try Self.model.get(), as: UTF8.self)
        for (old, new) in [
            (#""normalizer": null"#, #""normalizer": {"type": "NFC"}"#),
            (#""behavior": "Isolated""#, #""behavior": "Removed""#),
            (#""use_regex": false"#, #""use_regex": true"#),
            (#""byte_fallback": false"#, #""byte_fallback": true"#),
            (#"\\r\\n/]*"#, #"\\r\\n]*"#),
            ("\"ids\": [\n          1\n        ]", "\"ids\": [\n          5000\n        ]"),
            ("\"decoder\": {\n    \"type\": \"ByteLevel\"", "\"decoder\": {\n    \"type\": \"Metaspace\""),
        ] {
            let incompatible = text.replacingOccurrences(of: old, with: new)
            try #require(incompatible != text)
            #expect(throws: TokenizerError.self) {
                try ByteLevelBPETokenizer(data: Data(incompatible.utf8), flavor: .tekken)
            }
        }
    }
}
