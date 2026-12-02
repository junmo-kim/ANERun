// One-off commands (`anerun embed`, `similarity`) know their inputs before the model loads. Loading and self-testing
// only the functions those inputs need takes a fraction of a full load (Core ML loads each function separately).
// The safety rule stays the self-test allowlist's: every function that produces an answer has passed its self-test
// in this process. When a selected function fails, the next route is loaded and tested, in the order the allowlist
// falls back today (the next larger text function or image bucket), and as a last resort everything the cap needs.
// serve, mcp and models warm do not use this: they load everything and warm up.
import Foundation

/// What a one-off request needs from the model.
public struct LoadNeed: Sendable, Equatable {
    /// The longest text in model tokens as it will be embedded (clipped at the cap when truncating); nil: no text.
    public var textTokens: Int?
    /// Per image: soft tokens (EmbeddingGemma 2) or 14 px patches (mistral-multimodal-embed).
    public var images: [Int]
    public var video: Bool

    public init(textTokens: Int? = nil, images: [Int] = [], video: Bool = false) {
        self.textTokens = textTokens
        self.images = images
        self.video = video
    }

    /// Which of the needed input kinds `service` can embed.
    func served(by service: EmbeddingService) -> (text: Bool, image: Bool, video: Bool) {
        let text = textTokens.map { service.maxTokens >= $0 } ?? true
        var image = true
        if let largest = images.max() {
            image = service.modelID == .embeddingGemma2
                ? service.maxImageTokens >= largest && service.maxTokens >= largest + 4
                : service.maxImageTokens * 4 >= largest
        }
        return (text, image, !video || service.maxVideoFrames > 0)
    }
}

/// The candidate function sets of a need, per input kind, in fallback order.
public struct LoadPlan: Sendable, Equatable {
    public var text: [Set<String>]
    public var image: [Set<String>]
    public var video: [Set<String>]
    private var next = [0, 0, 0]

    public init(text: [Set<String>] = [], image: [Set<String>] = [], video: [Set<String>] = []) {
        self.text = text
        self.image = image
        self.video = video
    }

    private var kinds: [[Set<String>]] { [text, image, video] }

    /// The current candidate of every needed kind together; nil once a needed kind has none left.
    public var selection: Set<String>? {
        var functions = Set<String>()
        for (kind, candidates) in kinds.enumerated() where !candidates.isEmpty {
            guard next[kind] < candidates.count else { return nil }
            functions.formUnion(candidates[next[kind]])
        }
        return functions
    }

    /// Moves past the candidates of the kinds that were not served.
    public mutating func advance(text: Bool, image: Bool, video: Bool) {
        for (kind, served) in [text, image, video].enumerated() where !served { next[kind] += 1 }
    }

    /// The plan of `need` for the package in `manifest`; nil when the need has no plan (then everything loads).
    public static func make(for need: LoadNeed, model: ModelID, manifest: Manifest, maxTokens: Int) -> LoadPlan? {
        var plan = LoadPlan()
        if let contract = manifest.pplxContract {
            if let tokens = need.textTokens {
                plan.text = contract.textRoutes(for: maxTokens).filter { $0.length >= tokens }.map { Set($0.functions) }
                guard !plan.text.isEmpty else { return nil }
            }
            if let patches = need.images.max() {
                guard contract.hasVision else { return nil }
                plan.image = ClipstralVision.imageBuckets.sorted().filter { $0 >= patches }
                    .map { [ClipstralVision.imageFunction($0)] }
                guard !plan.image.isEmpty else { return nil }
            }
            if need.video {
                guard contract.hasVision else { return nil }
                plan.video = [[ClipstralVision.framesFunction, ClipstralVision.temporalFunction]]
            }
        } else if model == .embeddingGemma2 {
            // Texts up to the largest packing function; longer texts load everything (winl needs a packing function too).
            let lengths = CoreMLBucketRunner.lengths(forMaxTokens: maxTokens)
            if let tokens = need.textTokens {
                plan.text = lengths.filter { $0 >= tokens }.map { [BucketContract.functionName(forLength: $0)] }
                guard !plan.text.isEmpty else { return nil }
            }
            if let soft = need.images.max() {
                // An image needs its vision function and a text function for its soft tokens and four markers.
                plan.image = CoreMLVisionEncoder.allBudgets.filter { $0 >= soft }.flatMap { budget in
                    lengths.filter { $0 >= soft + 4 }.map { ["vision_\(budget)", BucketContract.functionName(forLength: $0)] }
                }
                guard !plan.image.isEmpty else { return nil }
            }
            guard !need.video else { return nil }
        } else {
            return nil
        }
        return plan.selection == nil || plan.selection!.isEmpty ? nil : plan
    }
}

extension LoadNeed {
    /// The need of a one-off request: token counts from the model's tokenizer (no Neural Engine), image sizes from
    /// the same preprocessing the service runs. Images that cannot be decoded fail here, as the service would.
    public static func of(texts: [String], inputType: InputType?, truncate: Bool, images: [Data], videos: [Data],
                          config: Config) throws(ServiceError) -> LoadNeed?
    {
        guard let model = config.modelID, !model.isDecision else { return nil }
        var need = LoadNeed(video: !videos.isEmpty)
        if !texts.isEmpty {
            let tokenizer = try ModelLoader.loadTokenizer(config)
            let cap = config.maxTokens
            var longest = 0
            for text in texts {
                let prepared = inputType?.apply(text, modelID: model) ?? text
                switch tokenizer.encodeForEmbedding(prepared, limit: cap, truncate: truncate) {
                case .ids(let ids), .clipped(let ids): longest = max(longest, ids.count)
                case .tooLong: longest = max(longest, cap)
                }
            }
            need.textTokens = min(max(longest, 1), cap)
        }
        for (index, data) in images.enumerated() {
            do {
                switch model {
                case .embeddingGemma2: need.images.append(try ImagePrep.prepare(data).tokens)
                case .mistralMultimodalEmbed: need.images.append(try ClipstralImagePrep.prepare(data).patches)
                default: return nil
                }
            } catch {
                throw ServiceError(.invalidInput, "image_decode_failed",
                                   "input[\(index)] cannot be decoded as an image (\(error))", param: "input")
            }
        }
        return need
    }
}

extension ModelLoader {
    /// A one-off load for `need`: only the planned functions load and are self-tested; see the top of this file.
    /// Without a need (or a plan for it), and for the fake runtime, everything the cap needs loads as before.
    public static func load(_ config: Config, need: LoadNeed?, log: @Sendable (String) -> Void = { _ in })
        async throws(ServiceError) -> (service: EmbeddingService, report: LoadReport)
    {
        let config = try config.selectingModel(for: "load model")
        guard let need, !config.useFakeRuntime, let model = config.modelID,
              let manifest = try? Manifest.load(from: config.modelDirectory),
              let plan = LoadPlan.make(for: need, model: model, manifest: manifest, maxTokens: config.maxTokens)
        else { return try await load(config, log: log) }
        return try await load(config, need: need, plan: plan, log: log) { config throws(ServiceError) in
            try await load(config, log: log)
        }
    }

    /// The fallback loop, with the loader as a parameter (tests pass a fake one).
    static func load(_ config: Config, need: LoadNeed, plan: LoadPlan, log: @Sendable (String) -> Void,
                     attempt: (Config) async throws(ServiceError) -> (service: EmbeddingService, report: LoadReport))
        async throws(ServiceError) -> (service: EmbeddingService, report: LoadReport)
    {
        var plan = plan
        while let selection = plan.selection {
            do {
                let loaded = try await attempt(config.loadingOnly(selection))
                let served = need.served(by: loaded.service)
                if served.text && served.image && served.video { return loaded }
                plan.advance(text: served.text, image: served.image, video: served.video)
            } catch where ["selftest_failed", "model_load_failed"].contains(error.reason) {
                // Which selected function failed is not known here: try the next candidate of every kind.
                plan.advance(text: false, image: false, video: false)
            }
            log("a selected function is not served; loading the next route")
        }
        log("no selected route is served; loading every function")
        return try await attempt(config.loadingOnly(nil))
    }
}
