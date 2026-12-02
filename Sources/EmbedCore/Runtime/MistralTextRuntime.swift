@preconcurrency import CoreML
import Foundation

/// mistral-multimodal-embed: texts up to the largest served bucket are packed into whole-tower embed_S calls
/// by the cost planner; longer texts run the tiled path, whose key windows bound the length only by the cap.
/// Images and videos go to the package's own vision tower (`pooledVision`).
final class MistralTextRuntime: EmbeddingRuntime {
    let info: RuntimeInfo
    private let runner: any PPLXPredicting
    private let assets: MistralAssets
    private let planner: PackingPlanner?
    private let rotary: MistralRotary
    /// Loaded window functions in key blocks; empty when the tiled path is not served.
    let windowSizes: [Int]
    private let longWorkspace = AsyncSemaphore(1)
    /// Packed-call buffers, kept for reuse (the runner serializes predictions, so few are in use at once).
    private let packedBuffers = MistralPackedPool()
    let pooledVision: (any PooledVisionEncoder)?

    init(runner: any PPLXPredicting, assets: MistralAssets, packedLengths: [Int], windowSizes: [Int], maxTokens: Int,
         vision: (any PooledVisionEncoder)? = nil, functions: [String], notServed: [String], skipped: Bool)
    {
        self.runner = runner
        self.assets = assets
        self.windowSizes = windowSizes
        let lengths = packedLengths.sorted()
        planner = lengths.isEmpty ? nil : PackingPlanner(lengths: lengths, costs: MistralContract.packedCosts)
        rotary = MistralRotary(rows: lengths.last ?? 0)
        let limit = windowSizes.isEmpty ? min(maxTokens, lengths.last ?? 0) : maxTokens
        let vision = vision.flatMap { $0.maxImagePatches > 0 || $0.supportsVideo ? $0 : nil }
        pooledVision = vision
        info = RuntimeInfo(maxTokens: limit, maxImageTokens: (vision?.maxImagePatches ?? 0) / 4,
                           maxVideoFrames: vision?.supportsVideo == true ? ClipstralVision.frames : 0,
                           bucketLengths: lengths + (windowSizes.isEmpty || limit <= (lengths.last ?? 0) ? [] : [limit]),
                           backend: "coreml-ane", functions: functions, notServed: notServed, selfTestSkipped: skipped)
    }

    /// The vision functions once, then every served packed function until its calls stop getting faster, largest first.
    /// The Neural Engine keeps only some recently used functions ready: on an M4 a call of a function that is not
    /// ready took 0.05–1.5 s more than a warm call (up to 4 s for a video), and the load-time self-test, whose last
    /// functions are the tiled path and the vision tower, leaves the packed text functions in that state. Text goes
    /// last so that the first text requests run at the warm latency; embed_64 (queries) is the most recent.
    func warm() async throws {
        try await pooledVision?.warm()
        for length in (planner?.lengths ?? []).reversed() {
            try await Self.settle { _ = try await self.embedPacked([Self.warmSequence(length: length)], length: length) }
        }
    }

    /// Repeats `body` until a call is no longer clearly faster than the one before (at most `maxCalls`).
    static func settle(maxCalls: Int = 6, _ body: () async throws -> Void) async throws {
        var previous = Duration.zero
        for call in 0..<maxCalls {
            let start = ContinuousClock.now
            try await body()
            let elapsed = ContinuousClock.now - start
            if call > 0, elapsed * 100 > previous * 85 { return }
            previous = elapsed
        }
    }

    /// One text that fills `length` rows, so the call touches every row of its inputs.
    static func warmSequence(length: Int) -> [Int32] {
        var ids: [Int32] = [MistralContract.bos]
        ids.reserveCapacity(length)
        for position in 1..<(length - 1) {
            ids.append(Int32(1000 + position % 1000))
        }
        ids.append(MistralContract.eos)
        return ids
    }

    func embed(images: [PreparedImage]) async throws -> [[Float]] {
        throw RuntimeError.unsupported("mistral-multimodal-embed embeds images with its own vision tower")
    }

    /// Each text through its first </s>: the model pools there, and causal attention makes later tokens irrelevant.
    static func pooledPrefix(_ ids: [Int32], index: Int) throws(RuntimeError) -> ArraySlice<Int32> {
        guard !ids.isEmpty else { throw .unsupported("input[\(index)] has no tokens") }
        guard let eos = ids.firstIndex(of: MistralContract.eos) else {
            throw .unsupported("input[\(index)] has no </s> token to pool")
        }
        return ids[...eos]
    }

    func embed(tokenized texts: [[Int32]]) async throws -> [[Float]] {
        var prefixes: [ArraySlice<Int32>] = []
        for (index, ids) in texts.enumerated() {
            guard ids.count <= info.maxTokens else { throw RuntimeError.tooLong(tokens: ids.count, max: info.maxTokens) }
            prefixes.append(try Self.pooledPrefix(ids, index: index))
        }
        var vectors = [[Float]](repeating: [], count: texts.count)
        let packedLimit = planner?.maxLength ?? 0
        let short = prefixes.indices.filter { prefixes[$0].count <= packedLimit }
        if let planner, !short.isEmpty {
            for call in planner.plan(short.map { prefixes[$0].count }) {
                try Task.checkCancellation()
                let items = call.segments.map { short[$0.item] }
                let results = try await MistralPacked.embed(items.map { prefixes[$0] }, length: call.length, runner: runner,
                                                            assets: assets, rotary: rotary, buffers: packedBuffers)
                for (item, vector) in zip(items, results) { vectors[item] = vector }
            }
        }
        for index in prefixes.indices where prefixes[index].count > packedLimit {
            try Task.checkCancellation()
            vectors[index] = try await profile(Array(prefixes[index])).vector
        }
        return vectors
    }

    /// The tiled path with its per-layer timings, under the one long-request permit.
    func profile(_ ids: [Int32]) async throws -> MistralDecomposition.Profile {
        guard !windowSizes.isEmpty else { throw RuntimeError.model("the mistral tiled path is not served") }
        return try await longWorkspace.withPermit {
            try Task.checkCancellation()
            return try await MistralDecomposition.run(ids, runner: self.runner, assets: self.assets,
                                                      windowSizes: self.windowSizes)
        }
    }

    /// One packed call of the given bucket (measurement and self-test).
    func embedPacked(_ sequences: [[Int32]], length: Int) async throws -> [[Float]] {
        try await MistralPacked.embed(sequences.map { $0[...] }, length: length, runner: runner, assets: assets, rotary: rotary,
                                      buffers: packedBuffers)
    }
}

/// Package self-test: FP32 Hugging Face embeddings for every packed function and the tiled route, plus a synthetic
/// canary per window function checked against a Float64 evaluation of the same inputs.
struct MistralSelfTest {
    static let format = "anerun-mistral-selftest/1"
    static let packedRoutes = Dictionary(uniqueKeysWithValues: MistralContract.packedLengths.map { ("embed_\($0)", $0) })
    static let tiledRoute = "tiled"
    static let minimumCosine: Float = 0.999

    struct Route {
        let sequences: [[Int32]]
        let expected: [[Float]]
    }

    let routes: [String: Route]

    static func load(from directory: URL, manifest: Manifest) throws(ServiceError) -> Self {
        do {
            let descriptor = try SmallFile.read(directory.appendingPathComponent(ModelLayout.selfTest), limit: ModelLayout.selfTestLimit)
            guard let entry = manifest.sourceFiles.first(where: { $0.path == ModelLayout.selfTestData }),
                  entry.size <= ModelLayout.selfTestLimit
            else { throw invalid("selftest.bin is absent or exceeds the size limit") }
            let blob = try SmallFile.read(directory.appendingPathComponent(ModelLayout.selfTestData), limit: entry.size)
            return try parse(JSONValue.parse(descriptor), blob: blob)
        } catch let error as ServiceError {
            throw error
        } catch {
            throw invalid(String(describing: error))
        }
    }

    static func parse(_ json: JSONValue, blob: Data) throws(ServiceError) -> Self {
        guard json["format"]?.stringValue == format, let cases = json["cases"]?.arrayValue else {
            throw invalid("expected \(format) and its cases")
        }
        var routes: [String: Route] = [:]
        let width = MistralContract.projection
        for item in cases {
            guard let name = item["function"]?.stringValue, packedRoutes[name] != nil || name == tiledRoute, routes[name] == nil,
                  item["kind"]?.stringValue == "route", let list = item["sequences"]?.arrayValue, !list.isEmpty,
                  let offset = item["offset"]?.intValue, offset >= 0, offset % 4 == 0
            else { throw invalid("malformed, unknown or duplicate case") }
            let length = packedRoutes[name]
            guard list.count <= length.map(MistralContract.slots(forLength:)) ?? 1 else {
                throw invalid("\(name) has too many sequences")
            }
            var sequences: [[Int32]] = []
            for input in list {
                guard let tokens = input.arrayValue, !tokens.isEmpty else { throw invalid("\(name) has an empty sequence") }
                var ids: [Int32] = []
                for token in tokens {
                    guard let id = token.intValue, (0..<MistralContract.vocabulary).contains(id) else {
                        throw invalid("\(name) contains an invalid token id")
                    }
                    ids.append(Int32(id))
                }
                guard ids.first == MistralContract.bos, ids.firstIndex(of: MistralContract.eos) == ids.count - 1 else {
                    throw invalid("\(name) sequences must be <s> text </s>")
                }
                sequences.append(ids)
            }
            let rows = sequences.reduce(0) { $0 + $1.count }
            guard length.map({ rows <= $0 }) ?? (rows > MistralContract.packedLengths[0]) else {
                throw invalid("\(name) sequences do not fit their route")
            }
            let bytes = width * MemoryLayout<Float>.stride
            guard offset <= blob.count, sequences.count * bytes <= blob.count - offset else {
                throw invalid("\(name) exceeds selftest.bin")
            }
            let expected = (0..<sequences.count).map { index in
                blob.withUnsafeBytes { raw in
                    (0..<width).map {
                        Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset + index * bytes + $0 * 4,
                                                                                 as: UInt32.self)))
                    }
                }
            }
            guard expected.joined().allSatisfy(\.isFinite) else { throw invalid("\(name) has nonfinite reference values") }
            routes[name] = Route(sequences: sequences, expected: expected)
        }
        guard Set(routes.keys) == Set(packedRoutes.keys).union([tiledRoute]) else {
            throw invalid("the suite must cover every packed function and the tiled route")
        }
        return Self(routes: routes)
    }

    private static func invalid(_ detail: String) -> ServiceError {
        ServiceError(.unavailable, "selftest_invalid", detail, hint: "verify and reinstall the mistral-multimodal-embed package")
    }

    static func compare(_ actual: [[Float]], with expected: [[Float]], name: String) -> PPLXSelfTest.Metrics {
        guard actual.count == expected.count, zip(actual, expected).allSatisfy({ $0.0.count == $0.1.count }) else {
            return .failed("unexpected \(name) output shape")
        }
        var minimum: Float = 1
        for (vector, reference) in zip(actual, expected) {
            let cosine = Vectors.cosine(vector, reference)
            guard cosine.isFinite else { return .failed("\(name) returned a nonfinite cosine") }
            minimum = min(minimum, cosine)
        }
        let passed = minimum >= minimumCosine
        return PPLXSelfTest.Metrics(passed: passed, cosine: Double(minimum),
                                    error: passed ? nil : "\(name) cosine \(minimum) < \(minimumCosine)")
    }

    func runPacked(_ name: String, runner: any PPLXPredicting, assets: MistralAssets, rotary: MistralRotary) async
        -> PPLXSelfTest.Metrics
    {
        guard let route = routes[name], let length = Self.packedRoutes[name] else { return .failed("no self-test for \(name)") }
        do {
            let actual = try await MistralPacked.embed(route.sequences.map { $0[...] }, length: length, runner: runner,
                                                       assets: assets, rotary: rotary)
            return Self.compare(actual, with: route.expected, name: name)
        } catch {
            return .failed(String(describing: error))
        }
    }

    func runTiled(runner: any PPLXPredicting, assets: MistralAssets, windowSizes: [Int]) async -> PPLXSelfTest.Metrics {
        let route = routes[Self.tiledRoute]!
        do {
            var actual: [[Float]] = []
            for ids in route.sequences {
                actual.append(try await MistralDecomposition.run(ids, runner: runner, assets: assets, windowSizes: windowSizes).vector)
            }
            return Self.compare(actual, with: route.expected, name: Self.tiledRoute)
        } catch {
            return .failed(String(describing: error))
        }
    }

    /// A window function on deterministic inputs against Float64: the last block is the causal diagonal block, its
    /// last 100 keys are padding, and earlier blocks are fully visible.
    static func windowCanary(blocks: Int, runner: any PPLXPredicting) async -> PPLXSelfTest.Metrics {
        let rows = MistralContract.tileRows
        let heads = MistralContract.heads
        let width = MistralContract.headWidth
        let keys = blocks * rows
        let valid = keys - 100
        func value(_ index: Int, _ salt: UInt64) -> Float {
            var z = UInt64(index) &* 0x9E37_79B9_7F4A_7C15 &+ salt &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            return Float(z >> 40) / Float(1 << 24) * 2 - 1
        }
        do {
            let q = try PPLXTensor.half([1, heads, rows, width])
            let k = try PPLXTensor.half([blocks, heads, rows, width])
            let v = try PPLXTensor.half([blocks, heads, rows, width])
            let qpos = try PPLXTensor.half([1, 1, rows, 1])
            let kpos = try PPLXTensor.half([1, 1, 1, keys])
            let qp = PPLXHostMath.halfPointer(q), kp = PPLXHostMath.halfPointer(k), vp = PPLXHostMath.halfPointer(v)
            for i in 0..<(heads * rows * width) { qp[i] = Float16(value(i, 1) * 0.6) }
            for i in 0..<(blocks * heads * rows * width) {
                kp[i] = Float16(value(i, 2) * 0.6)
                vp[i] = Float16(value(i, 3) * 4)
            }
            for row in 0..<rows { PPLXHostMath.halfPointer(qpos)[row] = Float16(row) }
            MistralWindowPlan.keyPositions(window: .init(start: 0, blocks: blocks), tile: blocks - 1, length: valid,
                                           into: PPLXHostMath.halfPointer(kpos))
            let name = MistralContract.windowFunction(blocks: blocks)
            let result = try await runner.predict(name, inputs: ["q": q, "k": k, "v": v, "qpos": qpos, "kpos": kpos])
            let out = try PPLXTensor.output(result, "out")
            let peak = try PPLXTensor.output(result, "peak")
            let mass = try PPLXTensor.output(result, "mass")
            var worstOutput: Double = 0
            var worstLog: Double = 0
            for row in [0, 1, 517, rows - 101, rows - 1] {
                let visible = (0..<keys).filter { column in
                    column < valid && (column < (blocks - 1) * rows || column - (blocks - 1) * rows <= row)
                }
                for head in 0..<heads {
                    var scores: [Double] = []
                    for column in visible {
                        let block = column / rows, key = column % rows
                        var dot = 0.0
                        for d in 0..<width {
                            dot += Double(qp[(head * rows + row) * width + d])
                                * Double(kp[((block * heads + head) * rows + key) * width + d])
                        }
                        scores.append(dot)
                    }
                    let top = scores.max()!
                    let weights = scores.map { exp($0 - top) }
                    let total = weights.reduce(0, +)
                    let logMass = try Double(Self.element(peak, [0, head, row, 0])) + log(Double(Self.element(mass, [0, head, row, 0])))
                    worstLog = max(worstLog, abs(logMass - (top + log(total))))
                    for d in 0..<width {
                        var expected = 0.0
                        for (weight, column) in zip(weights, visible) {
                            let block = column / rows, key = column % rows
                            expected += weight * Double(vp[((block * heads + head) * rows + key) * width + d])
                        }
                        let actual = try Double(Self.element(out, [0, head, row, d]))
                        worstOutput = max(worstOutput, abs(actual - expected / total))
                    }
                }
            }
            guard worstOutput.isFinite, worstLog.isFinite, worstOutput <= 0.02, worstLog <= 0.02 else {
                return .failed("\(name) canary error: output \(worstOutput), log mass \(worstLog)")
            }
            return PPLXSelfTest.Metrics(passed: true, cosine: 1, error: nil)
        } catch {
            return .failed(String(describing: error))
        }
    }

    private static func element(_ array: MLMultiArray, _ index: [Int]) throws -> Float {
        guard array.dataType == .float16, array.shape.count == index.count else {
            throw RuntimeError.model("unexpected mistral canary output")
        }
        let offset = zip(index, array.strides.map(\.intValue)).reduce(0) { $0 + $1.0 * $1.1 }
        return array.withUnsafeBufferPointer(ofType: Float16.self) { Float($0[offset]) }
    }
}

extension ModelLoader {
    static func mistral(_ config: Config, manifest: Manifest, contract: PPLXPackageContract,
                        unavailablePackages: [String: String], started: Date, log: @Sendable (String) -> Void)
        async throws(ServiceError) -> (service: EmbeddingService, report: LoadReport)
    {
        let directory = config.modelDirectory
        let model = contract.model
        var functions: [String] = []
        var effectiveMaxTokens = 0
        var report: SelfTestReport?
        defer {
            if !Task.isCancelled {
                let now = Date()
                let warm = WarmState(osBuild: operatingSystemBuild, binaryVersion: aneembedVersion,
                                     manifestSHA256: manifest.sha256, maxTokens: effectiveMaxTokens,
                                     functions: functions, warmedAt: now,
                                     seconds: (now.timeIntervalSince(started) * 10).rounded() / 10, selfTest: report)
                // A one-off load of selected functions (loadOnly) leaves the recorded warm state alone.
                if config.loadOnly == nil {
                    do { try warm.recordCapability(requestedMaxTokens: config.maxTokens, in: directory) }
                    catch { log("could not record warm state: \(error)") }
                }
                if let report { log("\(model.rawValue) self-test: \(report.summary)") }
            }
        }
        let suite = config.skipSelfTest ? nil : try MistralSelfTest.load(from: directory, manifest: manifest)
        if config.skipSelfTest { log("warning: --selftest skip: \(model.rawValue) predictions are served unchecked") }

        let assets: MistralAssets
        let tokenizer: any TextTokenizer
        do {
            assets = try MistralAssets.load(from: directory)
            tokenizer = try makeTokenizer(model, from: directory.appendingPathComponent(ModelLayout.tokenizer))
        } catch {
            throw ServiceError(.unavailable, "model_load_failed", "\(error)", hint: "run anerun models verify --model \(model.rawValue)")
        }

        let required = contract.requiredFunctions(for: config.maxTokens).filter { config.loadOnly?.contains($0.function) ?? true }
        let (loaded, failures) = await PPLXCoreMLRunner.load(required, from: directory, unavailablePackages: unavailablePackages)
        let testStart = Date()
        var serving: Set<String> = []
        var results: [SelfTestResult] = []
        func failure(_ names: [String]) -> String? {
            let found = names.compactMap { name in failures[name].map { "\(name): \($0)" } }
            return found.isEmpty ? nil : found.joined(separator: ", ")
        }
        func record(_ names: [String], kind: String, _ check: PPLXSelfTest.Metrics) {
            for name in names {
                results.append(SelfTestResult(function: name, kind: kind, passed: check.passed, cosine: check.cosine, error: check.error))
            }
            if !check.passed { log("\(model.rawValue) \(kind) unavailable: \(check.error ?? "self-test cosine \(check.cosine)")") }
        }

        // Each packed function is independent: the planner uses whichever passed.
        var packedLengths: [Int] = []
        let rotary = MistralRotary(rows: MistralContract.packedLengths.last!)
        for function in required where function.role == .packed {
            let check: PPLXSelfTest.Metrics
            if let problem = failure([function.function]) {
                check = .failed(problem)
            } else if let suite {
                check = await suite.runPacked(function.function, runner: loaded, assets: assets, rotary: rotary)
            } else {
                do {
                    _ = try await MistralPacked.embed([[MistralContract.bos, MistralContract.eos]], length: function.length!,
                                                      runner: loaded, assets: assets, rotary: rotary)
                    check = .pass
                } catch {
                    check = .failed(String(describing: error))
                }
            }
            if check.passed {
                packedLengths.append(function.length!)
                serving.insert(function.function)
            }
            if suite != nil || !check.passed { record([function.function], kind: "mistral_packed", check) }
        }

        var windowSizes: [Int] = []
        let layerNames = required.filter { $0.role == .pre || $0.role == .post }.map(\.function)
        let windows = required.filter { $0.role == .window }.compactMap { function in
            function.length.map { (blocks: $0 / MistralContract.tileRows, name: function.function) }
        }.sorted { $0.blocks < $1.blocks }
        if !layerNames.isEmpty {
            for window in windows {
                let check: PPLXSelfTest.Metrics
                if let problem = failure([window.name]) {
                    check = .failed(problem)
                } else {
                    check = await MistralSelfTest.windowCanary(blocks: window.blocks, runner: loaded)
                }
                if check.passed { windowSizes.append(window.blocks) }
                record([window.name], kind: "mistral_window", check)
            }
            let check: PPLXSelfTest.Metrics
            if let problem = failure(layerNames) {
                check = .failed(problem)
            } else if !windowSizes.contains(1) {
                check = .failed("the one-block window failed its canary")
            } else if let suite {
                check = await suite.runTiled(runner: loaded, assets: assets, windowSizes: windowSizes)
            } else {
                do {
                    _ = try await MistralDecomposition.run([MistralContract.bos, MistralContract.eos], runner: loaded,
                                                           assets: assets, windowSizes: windowSizes)
                    check = .pass
                } catch {
                    check = .failed(String(describing: error))
                }
            }
            if suite != nil || !check.passed { record(layerNames, kind: "mistral_tiled", check) }
            if check.passed {
                serving.formUnion(layerNames)
                serving.formUnion(windows.filter { windowSizes.contains($0.blocks) }.map(\.name))
            } else {
                windowSizes = []
            }
        }

        let (vision, visionLoaded, visionResults) = await clipstralVision(config, contract: contract,
                                                                          unavailablePackages: unavailablePackages, log: log)
        results += visionResults
        report = suite.map { _ in
            SelfTestReport(osBuild: operatingSystemBuild, ranAt: Date(), seconds: Date().timeIntervalSince(testStart),
                           results: results)
        }
        let visionServed = vision?.functionNames ?? []
        functions = required.map(\.function).filter(serving.contains) + visionServed
        // A one-off image or video request selects no text function at all.
        guard !packedLengths.isEmpty || !windowSizes.isEmpty || (config.loadOnly != nil && required.isEmpty) else {
            throw ServiceError(.unavailable, suite == nil ? "model_load_failed" : "selftest_failed",
                               "no usable text route for \(model.rawValue)",
                               hint: "run anerun doctor --model \(model.rawValue) and inspect the load log")
        }
        let runtime = MistralTextRuntime(runner: loaded.keeping(serving), assets: assets, packedLengths: packedLengths,
                                         windowSizes: windowSizes,
                                         maxTokens: config.maxTokens, vision: vision, functions: functions,
                                         notServed: required.map(\.function).filter { !serving.contains($0) }
                                             + visionLoaded.filter { !visionServed.contains($0) },
                                         skipped: config.skipSelfTest)
        effectiveMaxTokens = runtime.info.maxTokens
        if config.loadOnly == nil, runtime.info.maxTokens < config.maxTokens {
            log("\(model.rawValue) max context reduced to \(runtime.info.maxTokens) after validating the loaded functions")
        }
        if config.loadOnly == nil, contract.hasVision {
            log("\(model.rawValue) images: " + (runtime.info.maxImageTokens > 0 ? "up to \(runtime.info.maxImageTokens * 4) patches" : "off")
                + ", videos: " + (runtime.info.maxVideoFrames > 0 ? "\(runtime.info.maxVideoFrames) frames" : "off"))
        }
        let service = EmbeddingService(tokenizer: tokenizer, runtime: runtime, limits: config.limits,
                                       modelName: config.modelName, modelID: model)
        var loadReport = LoadReport()
        loadReport.functions = functions
        loadReport.manifestSHA256 = manifest.sha256
        loadReport.selfTest = report
        loadReport.seconds = Date().timeIntervalSince(started)
        return (service, loadReport)
    }

    /// ClipstralVision.mlpackage, when the manifest declares it: loaded and self-tested like the text functions, with
    /// only the passing functions served. Returns the servable encoder (nil: no images or videos), the names of the
    /// functions that were loaded and the self-test results. A vision failure never fails the text model.
    static func clipstralVision(_ config: Config, contract: PPLXPackageContract, unavailablePackages: [String: String],
                                log: @Sendable (String) -> Void) async
        -> (encoder: CoreMLClipstralVisionEncoder?, loaded: [String], results: [SelfTestResult])
    {
        let all = ClipstralVisionContract.functions.keys.sorted().filter { config.loadOnly?.contains($0) ?? true }
        guard contract.hasVision, !all.isEmpty else { return (nil, [], []) }
        func failed(_ reason: String) -> (CoreMLClipstralVisionEncoder?, [String], [SelfTestResult]) {
            log("\(contract.model.rawValue) images and videos unavailable: \(reason)")
            return (nil, all, all.map { SelfTestResult(function: $0, kind: "clipstral_vision", passed: false, cosine: 0, error: reason) })
        }
        if let problem = unavailablePackages[ClipstralVisionContract.package] { return failed(problem) }
        let directory = config.modelDirectory
        let encoder: CoreMLClipstralVisionEncoder
        do {
            encoder = try await CoreMLClipstralVisionEncoder.load(
                model: directory.appendingPathComponent(ClipstralVisionContract.package + ".mlpackage"), functions: Set(all))
        } catch {
            return failed("\(error)")
        }
        guard !config.skipSelfTest else { return (encoder, encoder.functionNames, []) }
        do {
            let results = try await ClipstralVisionSelfTest.run(encoder: encoder, directory: directory,
                                                                functions: Set(encoder.functionNames))
            for result in results where !result.passed {
                log("\(contract.model.rawValue) vision self-test failed, not serving \(result.function): cos \(result.cosine)"
                    + (result.error.map { ", \($0)" } ?? ""))
            }
            let servable = Set(results.filter(\.passed).map(\.function))
            return (encoder.keeping(servable), encoder.functionNames, results)
        } catch {
            return failed("vision self-test: \(error)")
        }
    }
}
