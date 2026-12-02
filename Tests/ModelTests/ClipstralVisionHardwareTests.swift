import Foundation
import Testing

@testable import EmbedCore

/// ClipstralVision.mlpackage on the Neural Engine against the publisher's fp32 vectors. Runs only with
///   ANEEMBED_CLIPSTRAL_VISION   the package (.mlmodelc or .mlpackage)
///   ANEEMBED_CLIPSTRAL_CASES    cases.json from `clipstral_vision.py reference` (images and videos, fp32 vectors)
/// and optionally ANEEMBED_CLIPSTRAL_DUMP (a directory: the decoded video frames are written there for
/// `clipstral_vision.py decoded-reference`, which adds the fp32 vector of exactly these frames to the cases).
enum ClipstralGate {
    static let environment = ProcessInfo.processInfo.environment
    static var package: URL? {
        guard environment["CI"] == nil, let path = environment["ANEEMBED_CLIPSTRAL_VISION"] else { return nil }
        return URL(fileURLWithPath: path)
    }
    static var cases: URL? { environment["ANEEMBED_CLIPSTRAL_CASES"].map { URL(fileURLWithPath: $0) } }
    static var enabled: Bool { package != nil && cases != nil }
    /// The installed mistral-multimodal-embed package (text and vision) for the end-to-end service test.
    static var modelDirectory: String? {
        guard environment["CI"] == nil, cases != nil else { return nil }
        return environment["ANEEMBED_TEST_MODEL_DIR"]
    }
}

/// The whole mistral-multimodal-embed package through ModelLoader and EmbeddingService: both self-tests at load, the
/// warm-up, then every reference image and video as an API request would run it (decode included).
@Suite("mistral-multimodal-embed images and videos through the service", .serialized,
       .enabled(if: ClipstralGate.modelDirectory != nil, "needs ANEEMBED_TEST_MODEL_DIR and ANEEMBED_CLIPSTRAL_CASES"))
struct ClipstralServiceHardwareTests {
    @Test func servesImagesAndVideosOfTheInstalledPackage() async throws {
        let config = try Config(flags: ["model-dir": ClipstralGate.modelDirectory!], environment: [:])
            .selectingModel(for: "test clipstral service")
        let (service, report) = try await ModelLoader.load(config)
        let suite = try #require(report.selfTest)
        for result in suite.results where ClipstralVisionContract.functions.keys.contains(result.function) {
            print("CLIPSTRAL SERVICE selftest \(result.function) pass=\(result.passed) cos=\(String(format: "%.6f", result.cosine))")
        }
        #expect(suite.failed.isEmpty)
        #expect(service.maxImageTokens == 256 && service.maxVideoFrames == 16)
        let warmStart = ContinuousClock.now
        try await service.runtime.warm()
        print("CLIPSTRAL SERVICE warm \(ContinuousClock.now - warmStart)")
        let root = try JSONValue.parse(Data(contentsOf: ClipstralGate.cases!))
        var worst = (image: Float(1), video: Float(1))
        for item in root["cases"]!.arrayValue! {
            let name = item["name"]!.stringValue!
            let data = try Data(contentsOf: URL(fileURLWithPath: item["file"]!.stringValue!))
            let reference = item["vector"]!.arrayValue!.map { Float($0.doubleValue!) }
            let video = item["kind"]!.stringValue! == "video"
            var result: EmbeddingResult?
            let ms = try await ClipstralVisionHardwareTests.timed(3) {
                result = video ? try await service.embedVideos([data]) : try await service.embedImages([data])
            }
            let cosine = Vectors.cosine(result!.vectors[0], reference)
            if video { worst.video = min(worst.video, cosine) } else if result!.tokenCounts[0] > 0 {
                let (rgb, _, _) = try ImagePrep.decode(data)
                let uniform = stride(from: 3, to: rgb.count, by: 3).allSatisfy {
                    rgb[$0] == rgb[0] && rgb[$0 + 1] == rgb[1] && rgb[$0 + 2] == rgb[2]
                }
                if !uniform { worst.image = min(worst.image, cosine) }
            }
            print("CLIPSTRAL SERVICE \(video ? "video" : "image") \(name) tokens \(result!.tokenCounts[0]) "
                  + "cos \(String(format: "%.6f", cosine)) request \(String(format: "%.1f", ms)) ms")
        }
        print("CLIPSTRAL SERVICE worst image \(worst.image) video \(worst.video)")
        #expect(worst.image >= 0.999)
        #expect(worst.video >= 0.995)
        // Text and images share the space: the same service embeds text next to them.
        let text = try await service.embedTexts(["a photo"])
        #expect(text.vectors[0].count == 1024)
    }

    /// Request latency through the service after load and warm-up (ANERUN_CLIPSTRAL_MEASURE=1; loaded at
    /// ANERUN_MISTRAL_MAX_TOKENS, 8,192 by default): texts of fixed token counts, one image per function, the first
    /// reference video (decode included), switching between text and images, and the process footprint.
    @Test(.enabled(if: ClipstralGate.environment["ANERUN_CLIPSTRAL_MEASURE"] == "1"))
    func measuresRequestLatencyAndMemory() async throws {
        func ms(_ start: ContinuousClock.Instant) -> String {
            let elapsed = ContinuousClock.now - start
            return String(format: "%.1f", Double(elapsed.components.seconds) * 1000 + Double(elapsed.components.attoseconds) / 1e15)
        }
        let cap = ClipstralGate.environment["ANERUN_MISTRAL_MAX_TOKENS"] ?? "8192"
        let config = try Config(flags: ["model-dir": ClipstralGate.modelDirectory!, "max-tokens": cap], environment: [:])
            .selectingModel(for: "measure clipstral")
        let loadStart = ContinuousClock.now
        let (service, _) = try await ModelLoader.load(config)
        print("CLIPSTRAL MEASURE load \(ms(loadStart)) ms footprint \(String(format: "%.0f", Memory.footprintMB)) MiB")
        let warmStart = ContinuousClock.now
        try await service.runtime.warm()
        print("CLIPSTRAL MEASURE warm \(ms(warmStart)) ms footprint \(String(format: "%.0f", Memory.footprintMB)) MiB")

        func run(_ label: String, repeats: Int = 5, _ body: () async throws -> EmbeddingResult) async throws {
            var times: [String] = []
            var tokens = 0
            for _ in 0..<repeats {
                let start = ContinuousClock.now
                tokens = try await body().tokenCounts[0]
                times.append(ms(start))
            }
            let sorted = times.compactMap(Double.init).sorted()
            print("CLIPSTRAL MEASURE \(label) tokens \(tokens) first \(times[0]) ms median \(String(format: "%.1f", sorted[sorted.count / 2])) ms "
                  + "all [\(times.joined(separator: ","))]")
        }
        let query = "What is the capital of France?"
        try await run("text query") { try await service.embedTexts([query]) }
        for tokens in [256, 512, 2048, 8192] where tokens <= service.maxTokens {
            let text = try Bench.text(tokens: tokens, service: service)
            try await run("text \(tokens)", repeats: tokens > 2048 ? 3 : 5) { try await service.embedTexts([text], truncate: false) }
        }
        let root = try JSONValue.parse(Data(contentsOf: ClipstralGate.cases!))
        let files = Dictionary(uniqueKeysWithValues: root["cases"]!.arrayValue!.map {
            ($0["name"]!.stringValue!, URL(fileURLWithPath: $0["file"]!.stringValue!))
        })
        // 448 x 112, 448 x 224, 448 x 336 (the 1,024-row function's 4:3 neighbour), 448 x 448
        for name in ["syn_wide_gradient.png", "llama1-banner.png", "down_1600x1200.png", "cat_with_sd_cpp_20184.png"] {
            let data = try Data(contentsOf: files[name]!)
            try await run("image \(name)") { try await service.embedImages([data]) }
        }
        let video = try Data(contentsOf: files["video_11.mp4"]!)
        try await run("video video_11.mp4", repeats: 3) { try await service.embedVideos([video]) }
        // Alternating modalities: the first call after a switch shows whether the Neural Engine keeps both resident.
        let image = try Data(contentsOf: files["cat_with_sd_cpp_20184.png"]!)
        let long = try Bench.text(tokens: 2048, service: service)
        for round in 0..<3 {
            try await run("switch \(round) text 2048", repeats: 2) { try await service.embedTexts([long]) }
            try await run("switch \(round) image 1024", repeats: 2) { try await service.embedImages([image]) }
            try await run("switch \(round) text query", repeats: 2) { try await service.embedTexts([query]) }
            try await run("switch \(round) video", repeats: 2) { try await service.embedVideos([video]) }
        }
        print("CLIPSTRAL MEASURE footprint \(String(format: "%.0f", Memory.footprintMB)) MiB peak "
              + "\(String(format: "%.0f", Memory.peakFootprintMB)) MiB")
    }
}

@Suite("Clipstral vision on the Neural Engine", .serialized,
       .enabled(if: ClipstralGate.enabled, "needs ANEEMBED_CLIPSTRAL_VISION and ANEEMBED_CLIPSTRAL_CASES"))
struct ClipstralVisionHardwareTests {
    static func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }

    static func timed(_ runs: Int, _ body: () async throws -> Void) async rethrows -> Double {
        var times: [Double] = []
        for _ in 0..<runs {
            let start = ContinuousClock.now
            try await body()
            let elapsed = ContinuousClock.now - start
            times.append(Double(elapsed.components.seconds) * 1000 + Double(elapsed.components.attoseconds) / 1e15)
        }
        return median(times)
    }

    @Test func matchesThePublisherFP32Vectors() async throws {
        let encoder = try await CoreMLClipstralVisionEncoder.load(model: ClipstralGate.package!)
        #expect(encoder.supportsVideo && encoder.maxImagePatches == 1024)
        try await encoder.warm()
        let root = try JSONValue.parse(Data(contentsOf: ClipstralGate.cases!))
        let dump = ClipstralGate.environment["ANEEMBED_CLIPSTRAL_DUMP"].map { URL(fileURLWithPath: $0) }
        var worst = (image: Float(1), uniform: Float(1), video: Float(1), decoded: Float(1))
        for item in root["cases"]!.arrayValue! {
            let name = item["name"]!.stringValue!, url = URL(fileURLWithPath: item["file"]!.stringValue!)
            let reference = item["vector"]!.arrayValue!.map { Float($0.doubleValue!) }
            if item["kind"]!.stringValue! == "image" {
                let start = ContinuousClock.now
                let pixels = try ClipstralImagePrep.prepare(Data(contentsOf: url))
                let prep = ContinuousClock.now - start
                var vector: [Float] = []
                let ms = try await Self.timed(3) { vector = try await encoder.embed(image: pixels) }
                let cosine = Vectors.cosine(vector, reference)
                // A single-colour image is ill-conditioned: its tokens differ only by RoPE and the tower amplifies
                // any rounding (the publisher's bf16 gives 0.941 on syn_tiny.png); it gets the looser bound.
                let (rgb, _, _) = try ImagePrep.decode(Data(contentsOf: url))
                let uniform = stride(from: 3, to: rgb.count, by: 3).allSatisfy {
                    rgb[$0] == rgb[0] && rgb[$0 + 1] == rgb[1] && rgb[$0 + 2] == rgb[2]
                }
                if uniform {
                    worst.uniform = min(worst.uniform, cosine)
                } else {
                    worst.image = min(worst.image, cosine)
                }
                print("CLIPSTRAL image \(name)\(uniform ? " (single colour)" : "") \(pixels.width)x\(pixels.height) "
                      + "patches \(pixels.patches) cos \(String(format: "%.6f", cosine)) embed \(String(format: "%.1f", ms)) ms prep \(prep)")
            } else {
                let start = ContinuousClock.now
                let decoded = try await ClipstralVideo.decodeFrames(url: url)
                let frames = decoded.map {
                    ClipstralImagePrep.prepare(rgb: $0.rgb, width: $0.width, height: $0.height, size: 224)
                }
                let prep = ContinuousClock.now - start
                if let dump {
                    let file = dump.appendingPathComponent("\(name).\(decoded[0].width)x\(decoded[0].height).rgb")
                    try Data(decoded.flatMap(\.rgb)).write(to: file)
                }
                var vector: [Float] = []
                let ms = try await Self.timed(3) { vector = try await encoder.embed(video: frames) }
                let cosine = Vectors.cosine(vector, reference)
                worst.video = min(worst.video, cosine)
                var line = "CLIPSTRAL video \(name) \(frames[0].width)x\(frames[0].height) cos \(String(format: "%.6f", cosine))"
                if let decodedReference = item["vector_decoded"]?.arrayValue {
                    let model = Vectors.cosine(vector, decodedReference.map { Float($0.doubleValue!) })
                    worst.decoded = min(worst.decoded, model)
                    line += " (same frames: \(String(format: "%.6f", model)))"
                }
                print(line + " embed \(String(format: "%.1f", ms)) ms decode+prep \(prep)")
            }
        }
        print("CLIPSTRAL worst image \(worst.image) single-colour image \(worst.uniform) video \(worst.video) "
              + "video on the same frames \(worst.decoded)")
        #expect(worst.image >= 0.999)
        #expect(worst.uniform >= 0.98)
        // End to end, a video also carries the decode difference: AVFoundation + the swscale-style conversion is
        // within one level of OpenCV's frames, which alone moves the fp32 vector to 0.9973 ... 1.0 on the test clips.
        #expect(worst.video >= 0.995)
        #expect(worst.decoded >= 0.999)
    }

    @Test func latencyPerBucketAndVideo() async throws {
        let encoder = try await CoreMLClipstralVisionEncoder.load(model: ClipstralGate.package!)
        try await encoder.warm()
        for bucket in encoder.imageBuckets {
            let height = bucket / 32 * 14
            let image = ClipstralPixels(values: (0..<(3 * 448 * height)).map { Float($0 % 97) / 50 - 1 }, width: 448,
                                        height: height)
            let ms = try await Self.timed(7) { _ = try await encoder.embed(image: image) }
            print("CLIPSTRAL latency image_\(bucket) (448x\(height)) \(String(format: "%.1f", ms)) ms")
        }
        let frame = ClipstralPixels(values: (0..<(3 * 224 * 224)).map { Float($0 % 89) / 45 - 1 }, width: 224, height: 224)
        let ms = try await Self.timed(5) { _ = try await encoder.embed(video: Array(repeating: frame, count: 16)) }
        print("CLIPSTRAL latency video 16 x 224x224 \(String(format: "%.1f", ms)) ms")
    }
}
