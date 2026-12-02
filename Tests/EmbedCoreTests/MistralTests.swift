import Foundation
import Testing

@testable import EmbedCore

@Suite("mistral-multimodal-embed contract and host math")
struct MistralTests {
    // MARK: Package contract

    @Test func packsUpTo2048TokensAndLoadsTheTiledPathOnlyAbove() throws {
        let contract = try PPLXPackageContract.parse(.object(Self.root), files: Self.files)
        #expect(contract.model == .mistralMultimodalEmbed)
        let layers = (0..<14).flatMap { ["pre\($0)", "post\($0)"] }
        let packed = ["embed_64", "embed_256", "embed_512", "embed_1024", "embed_2048"]
        let tiled = packed + layers + ["attn_Q2048_K2048"]
        for (cap, expected) in [(2, ["embed_64"]), (64, ["embed_64"]), (65, Array(packed[0..<2])), (512, Array(packed[0..<3])),
                                (513, Array(packed[0..<4])), (2048, packed), (2049, tiled), (6144, tiled),
                                (6145, tiled + ["attn_Q2048_K8192"]), (131_072, tiled + ["attn_Q2048_K8192"])] {
            let functions = contract.requiredFunctions(for: cap)
            #expect(functions.map(\.function) == expected, "cap \(cap)")
            #expect(functions.allSatisfy { $0.runtimeFunctionName == $0.function })
            #expect(contract.requiredPackages(for: cap) == ["MistralText"])
        }
        let bucket = try #require(contract.requiredFunctions(for: 2048).last)
        #expect(bucket.inputs.map(\.name) == ["inputs_embeds", "h0", "bias", "cos", "sin", "pool"])
        #expect(bucket.inputs.map(\.shape) == [[1, 2048, 1792], [1, 2048, 1792], [1, 1, 2048, 2048], [2048, 64], [2048, 64],
                                               [64, 2048]])
        #expect(bucket.outputs.map(\.shape) == [[64, 1792]])
        #expect(Set(PPLXPackageContract.requiredAssets(for: .mistralMultimodalEmbed)) == Set(Self.assets.map(\.0)))
        let window = try #require(contract.requiredFunctions(for: 131_072).last)
        #expect(window.role == .window && window.length == 8192)
        #expect(window.inputs.map(\.shape) == [[1, 14, 2048, 128], [4, 14, 2048, 128], [4, 14, 2048, 128],
                                               [1, 1, 2048, 1], [1, 1, 1, 8192]])
        #expect(window.outputs.map(\.name) == ["out", "peak", "mass"])
    }

    @Test func manifestParsingSelectsTheMistralContract() throws {
        var root = Self.root
        root["files"] = .array(Self.files.map { ["path": .string($0.path), "size": .int($0.size), "sha256": .string($0.sha256)] })
        let manifest = try Manifest.parse(JSONValue.object(root).jsonData())
        #expect(manifest.modelID == .mistralMultimodalEmbed)
        #expect(manifest.pplxContract?.model == .mistralMultimodalEmbed)
        #expect(PPLXPackageContract.hashedAssets(for: .mistralMultimodalEmbed).contains("projection.f32"))
    }

    @Test func visionSectionAddsTheClipstralVisionPackage() throws {
        var root = Self.root
        root["vision"] = Self.vision()
        let files = Self.files + Self.visionFiles
        let contract = try PPLXPackageContract.parse(.object(root), files: files)
        #expect(contract.hasVision)
        #expect(contract.requiredPackages(for: 2048) == ["MistralText", "ClipstralVision"])
        #expect(contract.requiredFunctions(for: 2048).allSatisfy { $0.package == "MistralText" })
        #expect(Set(ClipstralVisionContract.selfTestFiles).isSubset(of: contract.requiredAssets))
        #expect(Set(ClipstralVisionContract.selfTestFiles).isSubset(of: contract.hashedAssets))
        #expect(try !PPLXPackageContract.parse(.object(Self.root), files: Self.files).hasVision)

        // The package and its self-test must be listed; the functions must be the ones the runtime calls.
        for missing in ["vision-selftest.bin", "ClipstralVision.mlpackage/Manifest.json",
                        "ClipstralVision.mlpackage/Data/com.apple.CoreML/model.mlmodel"] {
            #expect(throws: ServiceError.self) {
                try PPLXPackageContract.parse(.object(root), files: files.filter { $0.path != missing })
            }
        }
        #expect(throws: ServiceError.self) { try PPLXPackageContract.parse(.object(Self.root), files: files) }
        for spoiled in [Self.vision(frames: 8), Self.vision(patches: 512), Self.vision(package: "Other"),
                        Self.vision(revision: String(repeating: "a", count: 40))] {
            root["vision"] = spoiled
            #expect(throws: ServiceError.self) { try PPLXPackageContract.parse(.object(root), files: files) }
        }
        // A file of the vision package is attributed to it, so a damaged one drops only images and videos.
        #expect(Manifest.Problem(path: "vision-selftest.json", issue: "missing").sourcePackage == "ClipstralVision")
        #expect(Manifest.Problem(path: "ClipstralVision.mlpackage/Manifest.json", issue: "missing").sourcePackage == "ClipstralVision")
    }

    // MARK: One-off loads

    private static func manifest(vision: Bool = true) throws -> Manifest {
        var root = Self.root
        if vision { root["vision"] = Self.vision() }
        let files = Self.files + (vision ? Self.visionFiles : [])
        root["files"] = .array(files.map { ["path": .string($0.path), "size": .int($0.size), "sha256": .string($0.sha256)] })
        return try Manifest.parse(JSONValue.object(root).jsonData())
    }

    @Test func plansTheFunctionsAOneOffRequestNeeds() throws {
        let manifest = try Self.manifest()
        let layers = (0..<14).flatMap { ["pre\($0)", "post\($0)"] }
        var plan = try #require(LoadPlan.make(for: LoadNeed(textTokens: 100), model: .mistralMultimodalEmbed, manifest: manifest,
                                              maxTokens: 2048))
        #expect(plan.text == [["embed_256"], ["embed_512"], ["embed_1024"], ["embed_2048"]])
        #expect(plan.selection == ["embed_256"])
        plan = try #require(LoadPlan.make(for: LoadNeed(textTokens: 100), model: .mistralMultimodalEmbed, manifest: manifest,
                                          maxTokens: 8192))
        #expect(plan.text.last == Set(layers + ["attn_Q2048_K2048", "attn_Q2048_K8192"]))
        plan = try #require(LoadPlan.make(for: LoadNeed(textTokens: 5000), model: .mistralMultimodalEmbed, manifest: manifest,
                                          maxTokens: 8192))
        #expect(plan.text == [Set(layers + ["attn_Q2048_K2048", "attn_Q2048_K8192"])])
        // An image needs only its bucket (and larger ones as fallbacks); a video the frame and temporal functions.
        plan = try #require(LoadPlan.make(for: LoadNeed(images: [576, 100], video: true), model: .mistralMultimodalEmbed,
                                          manifest: manifest, maxTokens: 2048))
        #expect(plan.text.isEmpty && plan.image == [["image_768"], ["image_1024"]])
        #expect(plan.selection == ["image_768", "frames16", "temporal"])
        #expect(LoadPlan.make(for: LoadNeed(images: [100]), model: .mistralMultimodalEmbed, manifest: try Self.manifest(vision: false),
                              maxTokens: 2048) == nil)
        #expect(LoadPlan.make(for: LoadNeed(), model: .mistralMultimodalEmbed, manifest: manifest, maxTokens: 2048) == nil)
    }

    @Test func plansEmbeddingGemmaTextsAndImages() throws {
        // EmbeddingGemma 2 has no contract manifest; its plan comes from the bucket and vision functions.
        let manifest = try Manifest.parse(Data(#"{"name": "embeddinggemma-2-ane", "files": []}"#.utf8))
        let plan = try #require(LoadPlan.make(for: LoadNeed(textTokens: 100, images: [280]), model: .embeddingGemma2,
                                              manifest: manifest, maxTokens: 2048))
        #expect(plan.text.first == ["embed_128"])
        #expect(plan.image.first == ["vision_280", "embed_512"])
        #expect(plan.selection == ["embed_128", "vision_280", "embed_512"])
        #expect(LoadPlan.make(for: LoadNeed(textTokens: 3000), model: .embeddingGemma2, manifest: manifest, maxTokens: 8192) == nil)
    }

    /// A runtime that serves what a selection's passing functions serve, for the fallback loop.
    private struct SelectionRuntime: EmbeddingRuntime {
        let info: RuntimeInfo
        init(_ passing: Set<String>) {
            let packed = passing.compactMap { $0.hasPrefix("embed_") ? Int($0.dropFirst(6)) : nil }.max() ?? 0
            let image = passing.compactMap { $0.hasPrefix("image_") ? Int($0.dropFirst(6)) : nil }.max() ?? 0
            let video = passing.isSuperset(of: ["frames16", "temporal"])
            info = RuntimeInfo(maxTokens: packed, maxImageTokens: image / 4, maxVideoFrames: video ? 16 : 0, bucketLengths: [],
                               backend: "test")
        }
        func embed(tokenized texts: [[Int32]]) async throws -> [[Float]] { [] }
        func embed(images: [PreparedImage]) async throws -> [[Float]] { [] }
        func warm() async throws {}
    }

    @Test func aFunctionThatFailsItsSelfTestFallsBackToTheNextRoute() async throws {
        let manifest = try Self.manifest()
        let config = try Config(flags: ["max-tokens": "2048"], environment: [:])
        let need = LoadNeed(textTokens: 100, images: [576])
        let plan = try #require(LoadPlan.make(for: need, model: .mistralMultimodalEmbed, manifest: manifest, maxTokens: 2048))
        let attempts = Attempts()
        func run(failing: Set<String>, throwing: Bool = false) async throws -> [Set<String>?] {
            await attempts.reset()
            _ = try await ModelLoader.load(config, need: need, plan: plan, log: { _ in }) { config throws(ServiceError) in
                await attempts.add(config.loadOnly)
                if throwing, await attempts.count == 1 {
                    throw ServiceError(.unavailable, "selftest_failed", "every text function failed the self-test")
                }
                let selected = config.loadOnly ?? ["embed_2048", "image_1024", "frames16", "temporal"]
                let service = EmbeddingService(tokenizer: ByteTokenizer(modelID: .mistralMultimodalEmbed),
                                               runtime: SelectionRuntime(selected.subtracting(failing)), modelID: .mistralMultimodalEmbed)
                return (service, LoadReport())
            }
            return await attempts.all
        }
        // Everything passes: one load of the two needed functions.
        #expect(try await run(failing: []) == [["embed_256", "image_768"]])
        // embed_256 fails its self-test: the next load takes embed_512 (the image's bucket is loaded and tested again).
        #expect(try await run(failing: ["embed_256"]) == [["embed_256", "image_768"], ["embed_512", "image_768"]])
        // Both kinds fail at first.
        #expect(try await run(failing: ["embed_256", "image_768"]) == [["embed_256", "image_768"], ["embed_512", "image_1024"]])
        // No candidate serves the text: everything the cap needs loads, as without a plan.
        let all = ["embed_256", "embed_512", "embed_1024", "embed_2048"]
        #expect(try await run(failing: Set(all)).last == .some(nil))
        // A load that fails outright moves every kind on.
        #expect(try await run(failing: [], throwing: true) == [["embed_256", "image_768"], ["embed_512", "image_1024"]])
    }

    /// The `vision` section clipstral_vision.py writes (functions as coremltools reports them).
    private static func vision(frames: Int = 16, patches: Int = 1024, package: String = "ClipstralVision",
                               revision: String = "4d0e936674cff0439f1727058fcf98fc15066090") -> JSONValue
    {
        func tensors(_ list: [(String, [Int], String)]) -> JSONValue {
            .array(list.map { ["name": .string($0.0), "shape": .array($0.1.map { .int($0) }), "dtype": .string($0.2)] })
        }
        var functions = JSONObject()
        for (name, signature) in ClipstralVisionContract.functions.sorted(by: { $0.key < $1.key }) {
            var inputs = signature.inputs
            if name == "image_1024" { inputs[0].1 = [1, patches, 588] }
            functions[name] = ["inputs": tensors(inputs), "outputs": tensors(signature.outputs)]
        }
        return [
            "package": .string(package), "converter": "tools/convert/clipstral_vision.py",
            "source": ["id": "mistralai/Mistral-Multimodal-Embed-1B", "revision": .string(revision), "license": "Apache-2.0"],
            "functions": .object(functions), "image_buckets": [1024, 768, 512, 256], "frames": .int(frames),
            "frame_patches": 256, "frame_tokens": 64, "dimensions": 1024,
        ]
    }

    private static let visionFiles = [
        entry("ClipstralVision.mlpackage/Manifest.json"), entry("ClipstralVision.mlpackage/Data/com.apple.CoreML/model.mlmodel"),
        entry("vision-selftest.json"), entry("vision-selftest.bin"),
    ]

    @Test func rejectsWrongAssetSizesAndForeignFunctions() {
        let resized = Self.files.map { $0.path == "embeddings.bf16" ? Self.entry($0.path, size: 151_936 * 4096) : $0 }
        #expect(throws: ServiceError.self) { try PPLXPackageContract.parse(.object(Self.root), files: resized) }
        let missing = Self.files.filter { $0.path != "input_norms.f32" }
        #expect(throws: ServiceError.self) { try PPLXPackageContract.parse(.object(Self.root), files: missing) }
        var root = Self.root
        var functions = Self.functions
        functions[5]["inputs"] = .array([Self.tensor("xs", [1, 2048, 1792])])
        root["functions"] = .array(functions.map(JSONValue.object))
        #expect(throws: ServiceError.self) { try PPLXPackageContract.parse(.object(root), files: Self.files) }
    }

    // MARK: Windows

    @Test func coversKeyBlocksLargestFirst() {
        typealias W = MistralWindowPlan.Window
        #expect(MistralWindowPlan.cover(blocks: 1, sizes: [4, 1]) == [W(start: 0, blocks: 1)])
        #expect(MistralWindowPlan.cover(blocks: 4, sizes: [1, 4]) == [W(start: 0, blocks: 4)])
        #expect(MistralWindowPlan.cover(blocks: 7, sizes: [4, 1]) ==
                [W(start: 0, blocks: 4), W(start: 4, blocks: 1), W(start: 5, blocks: 1), W(start: 6, blocks: 1)])
        #expect(MistralWindowPlan.cover(blocks: 3, sizes: [1]).count == 3)
        #expect(MistralWindowPlan.cover(blocks: 64, sizes: [4, 1]).count == 16)
    }

    @Test func keyPositionsAreRelativeToTheQueryTile() {
        let rows = MistralContract.tileRows
        var positions = [Float16](repeating: 0, count: 2 * rows)
        positions.withUnsafeMutableBufferPointer {
            MistralWindowPlan.keyPositions(window: .init(start: 1, blocks: 2), tile: 2, length: 2 * rows + 10, into: $0.baseAddress!)
        }
        // Block 1 lies before tile 2: every key visible. Block 2 is the diagonal block with 10 valid keys.
        #expect(positions[0..<rows].allSatisfy { $0 == -1 })
        #expect(Array(positions[rows..<(rows + 10)]) == (0..<10).map { Float16($0) })
        #expect(positions[(rows + 10)...].allSatisfy { $0 == Float16(rows) })
    }

    /// Splitting the keys into windows and merging their normalized outputs equals softmax over all keys.
    @Test(arguments: [[2048], [1000, 1048], [1, 7, 300, 4000, 2], [4096, 4096, 512]])
    func windowMergeMatchesOneSoftmax(split: [Int]) {
        let heads = 3, rows = 5, width = 16
        let keys = split.reduce(0, +)
        var generator = SplitMix(seed: UInt64(keys))
        // Large score spread and some fully masked keys, so peaks differ widely between windows.
        let scores = (0..<(heads * rows * keys)).map { _ in Double(generator.next() * 24 - 12) }
        let masked = Set((0..<keys).filter { $0 % 11 == 3 })
        let values = (0..<(keys * width)).map { _ in Double(generator.next() * 8 - 4) }
        var merge = MistralAttentionMerge(heads: heads, rows: rows, width: width)
        var start = 0
        for size in split {
            var out = [Float](repeating: 0, count: heads * rows * width)
            var peak = [Float](repeating: 0, count: heads * rows)
            var mass = peak
            for r in 0..<(heads * rows) {
                let visible = (start..<(start + size)).map { masked.contains($0) ? -30_000 : scores[r * keys + $0] }
                let top = visible.max()!
                let weights = visible.map { exp($0 - top) }
                let total = weights.reduce(0, +)
                peak[r] = Float(top)
                mass[r] = Float(total)
                for d in 0..<width {
                    out[r * width + d] = Float(zip(weights, start..<(start + size)).reduce(0) { $0 + $1.0 * values[$1.1 * width + d] } / total)
                }
            }
            merge.merge(out: out, peak: peak, mass: mass)
            start += size
        }
        var worst = 0.0
        var worstLog = 0.0
        for r in 0..<(heads * rows) {
            let all = (0..<keys).filter { !masked.contains($0) }
            let top = all.map { scores[r * keys + $0] }.max()!
            let weights = all.map { exp(scores[r * keys + $0] - top) }
            let total = weights.reduce(0, +)
            worstLog = max(worstLog, abs(Double(merge.logMass[r]) - (top + log(total))))
            for d in 0..<width {
                let expected = zip(weights, all).reduce(0) { $0 + $1.0 * values[$1.1 * width + d] } / total
                worst = max(worst, abs(Double(merge.output[r * width + d]) - expected))
            }
        }
        #expect(merge.windows == split.count)
        #expect(worst < 2e-5, "max error \(worst)")
        #expect(worstLog < 1e-4, "log mass error \(worstLog)")
    }

    // MARK: Host math

    @Test func rotaryUsesFloat32PhasesOfTheSourceConvention() {
        let rotary = MistralRotary(rows: 131_072)
        #expect(MistralRotary.inverse[0] == 1)
        #expect(abs(MistralRotary.inverse[63] - Float(pow(1e6, -63.0 / 64))) < 1e-12)
        let row = 131_071
        let phase = Float(row) * MistralRotary.inverse[1]
        #expect(rotary.cosine[row * 64 + 1] == Float(cos(Double(phase))))
        #expect(rotary.sine[row * 64 + 1] == Float(sin(Double(phase))))
    }

    @Test func tokenTableWidensBFloat16Exactly() throws {
        var data = Data(count: MistralContract.vocabulary * MistralContract.hidden * 2)
        let row = 7
        data.withUnsafeMutableBytes { raw in
            for (column, value) in [(0, Float(1.5)), (1, Float(-0.0078125)), (1791, Float(896))] {
                let bits = UInt16(value.bitPattern >> 16).littleEndian
                raw.storeBytes(of: bits, toByteOffset: (row * MistralContract.hidden + column) * 2, as: UInt16.self)
            }
        }
        let table = try MistralTokenTable(data: data)
        var out = [Float](repeating: .nan, count: 2 * MistralContract.hidden)
        try out.withUnsafeMutableBufferPointer { try table.gatherFloat([Int32(row), 0], into: $0.baseAddress!) }
        #expect(out[0] == 1.5 && out[1] == -0.0078125 && out[1791] == 896)
        #expect(out[MistralContract.hidden...].allSatisfy { $0 == 0 })
        #expect(throws: RuntimeError.self) { try out.withUnsafeMutableBufferPointer { try table.gatherFloat([131_072], into: $0.baseAddress!) } }
        #expect(throws: RuntimeError.self) { try MistralTokenTable(data: Data(count: 4)) }
    }

    @Test func embeddingAppliesFinalNormProjectionAndL2() throws {
        let width = MistralContract.hidden
        var projection = [Float](repeating: 0, count: MistralContract.projection * width)
        projection[0] = 2            // output 0 reads hidden 0
        projection[width + 1] = -1   // output 1 reads hidden 1
        let assets = try MistralAssets(table: MistralTokenTable(data: Data(count: MistralContract.vocabulary * width * 2)),
                                       inputNorms: Array(repeating: Array(repeating: 1, count: width), count: 14),
                                       finalNorm: Array(repeating: 1, count: width), projection: projection)
        var hidden = [Float](repeating: 0, count: width)
        hidden[0] = 3
        hidden[1] = 4
        let vector = try hidden.withUnsafeBufferPointer { try assets.embedding($0.baseAddress!) }
        let expected = [Float(6), -4] / Float(52).squareRoot()
        #expect(vector.count == 1024 && abs(vector[0] - expected[0]) < 1e-6 && abs(vector[1] - expected[1]) < 1e-6)
        #expect(vector[2...].allSatisfy { $0 == 0 })
    }

    @Test func plannerUsesTheMeasuredBucketCosts() {
        let planner = PackingPlanner(lengths: MistralContract.packedLengths, costs: MistralContract.packedCosts)
        let documents = planner.plan(Array(repeating: 300, count: 32))
        #expect(documents.count == 11 && documents.allSatisfy { $0.length == 1024 })
        #expect(Set(documents.flatMap { $0.segments.map(\.item) }) == Set(0..<32))
        #expect(planner.plan([100]).map(\.length) == [256])
        #expect(planner.plan([1500]).map(\.length) == [2048])
        #expect(planner.plan(Array(repeating: 7, count: 8)).map(\.length) == [64])
        #expect(MistralContract.packedLengths.map(MistralContract.slots(forLength:)) == [8, 8, 16, 32, 64])
    }

    @Test func runtimePoolsThroughTheFirstEOS() throws {
        #expect(try MistralTextRuntime.pooledPrefix([1, 5, 2, 9, 2], index: 0) == [1, 5, 2])
        #expect(throws: RuntimeError.self) { try MistralTextRuntime.pooledPrefix([1, 5, 6], index: 0) }
        #expect(throws: RuntimeError.self) { try MistralTextRuntime.pooledPrefix([], index: 0) }
    }

    // MARK: Self-test descriptor

    @Test func selfTestRequiresEveryRouteWithTemplateTokens() throws {
        let blob = Data(count: 4 * 1024 * 4)
        func route(_ name: String, _ sequences: [[Int]]) -> JSONValue {
            ["function": .string(name), "kind": "route", "offset": 0, "sequences": .array(sequences.map { .array($0.map(JSONValue.int)) })]
        }
        func descriptor(_ packed: [[Int]], _ tiled: [[Int]], omit: String? = nil) -> JSONValue {
            let buckets = [256, 512, 1024, 2048].map { route("embed_\($0)", [[1] + Array(repeating: 9, count: $0 / 2) + [2]]) }
            let cases = [route("embed_64", packed)] + buckets + [route("tiled", tiled)]
            return ["format": "anerun-mistral-selftest/1",
                    "cases": .array(cases.filter { $0["function"]?.stringValue != omit })]
        }
        let long = [1] + Array(repeating: 9, count: 100) + [2]
        let suite = try MistralSelfTest.parse(descriptor([[1, 5, 2], [1, 6, 7, 2]], [long]), blob: blob)
        #expect(suite.routes["embed_64"]?.sequences.count == 2)
        #expect(suite.routes["tiled"]?.sequences.first?.count == 102)
        for bad in [descriptor([[5, 2]], [long]), descriptor([[1, 2, 5, 2]], [long]), descriptor([[1, 5, 2]], [[1, 5, 2]]),
                    descriptor([[1, 5, 2]], [long, long]), descriptor([[1, 5, 2]], [long], omit: "embed_512"),
                    descriptor(Array(repeating: [1, 2], count: 9), [long])] {
            #expect(throws: ServiceError.self) { try MistralSelfTest.parse(bad, blob: blob) }
        }
    }

    // MARK: Fixtures

    private static let assets: [(String, Int)] = [
        ("tokenizer.json", 1), ("tokenizer_config.json", 1), ("selftest.json", 1), ("selftest.bin", 1), ("LICENSE", 1),
        ("NOTICE", 1), ("embeddings.bf16", 131_072 * 1792 * 2), ("final_norm.f32", 1792 * 4),
        ("input_norms.f32", 14 * 1792 * 4), ("projection.f32", 1024 * 1792 * 4),
    ]

    private static func entry(_ path: String, size: Int = 1) -> ManifestEntry {
        ManifestEntry(path: path, size: size, sha256: String(repeating: "0", count: 64))
    }

    private static func tensor(_ name: String, _ shape: [Int], _ dtype: JSONValue = "fp16") -> JSONValue {
        ["name": .string(name), "shape": .array(shape.map(JSONValue.int)), "dtype": dtype]
    }

    private static let functions: [JSONObject] = {
        func declaration(_ role: String, _ name: String, inputs: [JSONValue], outputs: [JSONValue],
                         length: Int? = nil, layer: Int? = nil) -> JSONObject {
            var result: JSONObject = ["role": .string(role), "function": .string(name), "package": "MistralText",
                                      "inputs": .array(inputs), "outputs": .array(outputs)]
            result["length"] = length.map(JSONValue.int)
            result["layer"] = layer.map(JSONValue.int)
            return result
        }
        let hidden = [1, 2048, 1792]
        var result = [64, 256, 512, 1024, 2048].map { s in
            declaration("packed", "embed_\(s)", inputs: [
                tensor("inputs_embeds", [1, s, 1792]), tensor("h0", [1, s, 1792]), tensor("bias", [1, 1, s, s]), tensor("cos", [s, 64]),
                tensor("sin", [s, 64]), tensor("pool", [max(8, s / 32), s]),
            ], outputs: [tensor("pooled", [max(8, s / 32), 1792], "fp32")], length: s)
        }
        for layer in 0..<14 {
            result.append(declaration("pre", "pre\(layer)", inputs: [tensor("h", hidden)],
                                      outputs: [tensor("q", hidden), tensor("k", hidden), tensor("v", hidden)], layer: layer))
            result.append(declaration("post", "post\(layer)", inputs: [tensor("xs", hidden), tensor("o", hidden)],
                                      outputs: [tensor("a", hidden), tensor("d", hidden)], layer: layer))
        }
        for blocks in [1, 4] {
            result.append(declaration("window", "attn_Q2048_K\(blocks * 2048)", inputs: [
                tensor("q", [1, 14, 2048, 128]), tensor("k", [blocks, 14, 2048, 128]), tensor("v", [blocks, 14, 2048, 128]),
                tensor("qpos", [1, 1, 2048, 1]), tensor("kpos", [1, 1, 1, blocks * 2048]),
            ], outputs: [tensor("out", [1, 14, 2048, 128]), tensor("peak", [1, 14, 2048, 1]), tensor("mass", [1, 14, 2048, 1])],
            length: blocks * 2048))
        }
        return result
    }()

    private static let packages = ["MistralText"]

    private static let files = assets.map { entry($0.0, size: $0.1) } + packages.flatMap {
        [entry("\($0).mlpackage/Manifest.json"), entry("\($0).mlpackage/Data/com.apple.CoreML/model.mlmodel")]
    }

    private static let root: JSONObject = [
        "contract_version": 1, "model": "mistral-multimodal-embed", "revision": "4d0e936674cff0439f1727058fcf98fc15066090",
        "created": "2026-12-02", "packages": .array(packages.map(JSONValue.string)),
        "source_model": ["id": "mistralai/Mistral-Multimodal-Embed-1B", "revision": "4d0e936674cff0439f1727058fcf98fc15066090",
                         "license": "Apache-2.0"],
        "converter": ["script": "tools/convert/build.py", "precision": "fp16 ML Program, macOS 15"],
        "functions": .array(functions.map(JSONValue.object)),
    ]
}

private struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> Float {
        state = state &+ 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return Float(z >> 40) / Float(1 << 24)
    }
}

private func / (lhs: [Float], rhs: Float) -> [Float] { lhs.map { $0 / rhs } }

/// The selections the fallback loop loaded, in order.
private actor Attempts {
    private(set) var all: [Set<String>?] = []
    var count: Int { all.count }
    func add(_ selection: Set<String>?) { all.append(selection) }
    func reset() { all = [] }
}
