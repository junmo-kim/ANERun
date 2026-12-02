// Load-time self-test of ClipstralVision.mlpackage (vision-selftest.json + vision-selftest.bin, written by
// `clipstral_vision.py selftest`): one procedural image per image function and one procedural clip for the video
// chain (frames16 then temporal), compared by cosine with the publisher's fp32 vectors. Like SelfTestSuite, a
// function whose result fails must not serve (CoreMLClipstralVisionEncoder.keeping(servable)).
import Foundation

public enum ClipstralVisionSelfTest {
    public static let jsonFile = "vision-selftest.json"

    /// The procedural image of clipstral_vision.pattern: u8(c, y, x) = (5X + 3y + 70c + 90 * ((X / 24 + y / 24) % 2))
    /// % 256 with X = x + shift, normalized like ClipstralImagePrep.
    public static func pattern(width: Int, height: Int, shift: Int = 0) -> ClipstralPixels {
        var values = [Float](repeating: 0, count: 3 * width * height)
        for c in 0..<3 {
            for y in 0..<height {
                for x in 0..<width {
                    let X = x + shift
                    let u8 = (5 * X + 3 * y + 70 * c + 90 * ((X / 24 + y / 24) % 2)) % 256
                    values[(c * height + y) * width + x] =
                        (Float(u8) / 255 - ClipstralImagePrep.mean[c]) / ClipstralImagePrep.std[c]
                }
            }
        }
        return ClipstralPixels(values: values, width: width, height: height)
    }

    /// Runs every case in `directory` through `encoder`. The video case reports one result for frames16 and one
    /// for temporal (the chain passes or fails as a whole). With `functions`, only the cases of those functions run.
    public static func run(encoder: any PooledVisionEncoder, directory: URL, functions loaded: Set<String>? = nil)
        async throws -> [SelfTestResult]
    {
        let root = try JSONValue.parse(Data(contentsOf: directory.appendingPathComponent(jsonFile)))
        guard root["format"]?.stringValue == "anerun-clipstral-vision-selftest/1", let tests = root["tests"]?.arrayValue,
            let binName = root["bin"]?.stringValue, let minCos = root["tolerance"]?["min_cos"]?.doubleValue
        else { throw SelfTestError.invalid("\(jsonFile) is not a Clipstral vision self-test") }
        let blob = try Data(contentsOf: directory.appendingPathComponent(binName))
        var results: [SelfTestResult] = []
        for test in tests {
            guard let kind = test["kind"]?.stringValue, let width = test["width"]?.intValue,
                let height = test["height"]?.intValue, let offset = test["expected"]?["offset"]?.intValue,
                offset >= 0, offset + 4 * ClipstralVision.dimensions <= blob.count
            else { throw SelfTestError.invalid("a test in \(jsonFile) is incomplete") }
            let expected = blob.subdata(in: offset..<(offset + 4 * ClipstralVision.dimensions)).withUnsafeBytes {
                $0.bindMemory(to: UInt32.self).map { Float(bitPattern: UInt32(littleEndian: $0)) }
            }
            let image = kind == "image" ? pattern(width: width, height: height) : nil
            let functions = image.map {
                [ClipstralVision.imageFunction(ClipstralVision.imageBucket(patches: $0.patches) ?? $0.patches)]
            } ?? [ClipstralVision.framesFunction, ClipstralVision.temporalFunction]
            if let loaded, !Set(functions).isSubset(of: loaded) { continue }
            var cosine = 0.0, failure: String?
            do {
                let vector: [Float]
                if let image {
                    vector = try await encoder.embed(image: image)
                } else {
                    let shift = test["frame_shift"]?.intValue ?? 0
                    vector = try await encoder.embed(video: (0..<ClipstralVision.frames).map {
                        pattern(width: width, height: height, shift: shift * $0)
                    })
                }
                cosine = Double(Vectors.cosine(vector, expected))
            } catch {
                failure = "\(error)"
            }
            for function in functions {
                results.append(SelfTestResult(function: function, kind: kind, passed: failure == nil && cosine >= minCos,
                                              cosine: cosine, error: failure))
            }
        }
        return results
    }
}
