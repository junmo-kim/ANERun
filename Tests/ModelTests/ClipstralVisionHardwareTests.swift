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
