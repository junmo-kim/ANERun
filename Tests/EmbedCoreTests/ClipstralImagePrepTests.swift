import Foundation
import Testing

@testable import EmbedCore

/// Golden data from scripts/golden/make_clipstral_image_golden.py: the publisher's keep_ratio transform
/// (cv2 INTER_AREA on float32, CLIP normalization) on synthetic fixtures, as SHA-256 of the float32 bytes.
private struct ClipstralGolden {
    struct Case {
        let file: String; let size: Int; let sourceWidth: Int; let sourceHeight: Int; let sourceSHA256: String
        let width: Int; let height: Int; let resizedSHA256: String; let normalizedSHA256: String
    }
    let cases: [Case]

    static let shared: ClipstralGolden = {
        let root = try! JSONValue.parse(Data(contentsOf: Fixtures.url("images/clipstral-golden.json")))
        return ClipstralGolden(cases: root["cases"]!.arrayValue!.map {
            Case(file: $0["file"]!.stringValue!, size: $0["size"]!.intValue!,
                 sourceWidth: $0["source_width"]!.intValue!, sourceHeight: $0["source_height"]!.intValue!,
                 sourceSHA256: $0["source_sha256"]!.stringValue!, width: $0["width"]!.intValue!,
                 height: $0["height"]!.intValue!, resizedSHA256: $0["resized_sha256"]!.stringValue!,
                 normalizedSHA256: $0["normalized_sha256"]!.stringValue!)
        })
    }()
}

private func floatSHA(_ values: [Float]) -> String {
    values.withUnsafeBytes { SHA256Hasher.hex(Array($0)) }
}

@Suite("Clipstral image preprocessing (publisher keep_ratio, OpenCV INTER_AREA)")
struct ClipstralImagePrepTests {
    @Test func goldenCoversEveryResizePath() {
        let cases = ClipstralGolden.shared.cases
        #expect(cases.count >= 20)
        var paths = Set<String>()
        for item in cases {
            let sx = Double(item.sourceWidth) / Double(item.width), sy = Double(item.sourceHeight) / Double(item.height)
            if sx == 1 && sy == 1 { paths.insert("copy") }
            else if sx >= 1 && sy >= 1 { paths.insert(sx == sx.rounded() && sy == sy.rounded() ? "block" : "area") }
            else { paths.insert(sx < 1 && sy < 1 ? "upscale" : "mixed") }
        }
        #expect(paths == ["copy", "block", "area", "upscale", "mixed"])
    }

    @Test func targetSizesMatchKeepRatio() {
        for item in ClipstralGolden.shared.cases {
            let (height, width) = ClipstralImagePrep.targetSize(height: item.sourceHeight, width: item.sourceWidth,
                                                                size: item.size)
            #expect(width == item.width && height == item.height, "\(item.file) at \(item.size)")
        }
        // the model card's example: 200 x 900 at 672 px rounds up to 168 x 672
        #expect(ClipstralImagePrep.targetSize(height: 200, width: 900, size: 672) == (168, 672))
    }

    @Test func resizeAndNormalizationAreBitExact() throws {
        for item in ClipstralGolden.shared.cases {
            let data = try Data(contentsOf: Fixtures.url("images/\(item.file)"))
            let (rgb, width, height) = try ImagePrep.decode(data)
            #expect(SHA256Hasher.hex(rgb) == item.sourceSHA256, "\(item.file): decode differs from PIL")
            let resized = AreaResize.resize(bytes: rgb, width: width, height: height, toWidth: item.width,
                                            toHeight: item.height)
            #expect(floatSHA(resized) == item.resizedSHA256, "\(item.file) at \(item.size): resize differs from cv2")
            let prepared = try ClipstralImagePrep.prepare(data, size: item.size)
            #expect(prepared.width == item.width && prepared.height == item.height)
            #expect(floatSHA(prepared.values) == item.normalizedSHA256, "\(item.file) at \(item.size): end to end")
        }
    }

    @Test func floatAndByteSourcesAgree() {
        var state: UInt32 = 7
        let rgb = (0..<(37 * 23 * 3)).map { _ -> UInt8 in
            state = state &* 1_664_525 &+ 1_013_904_223
            return UInt8(truncatingIfNeeded: state >> 24)
        }
        let floats = rgb.map { Float($0) / 255 }
        for (toWidth, toHeight) in [(37, 23), (12, 7), (74, 46), (80, 11), (5, 60)] {
            #expect(AreaResize.resize(bytes: rgb, width: 37, height: 23, toWidth: toWidth, toHeight: toHeight)
                    == AreaResize.resize(floats, width: 37, height: 23, toWidth: toWidth, toHeight: toHeight))
        }
    }

    @Test func areaWeightsOfEachOutputSumToOne() {
        for (source, destination) in [(1600, 448), (97, 28), (3000, 448), (449, 448)] {
            let scale = 1 / (Double(destination) / Double(source))
            let table = AreaResize.areaTable(source: source, destination: destination, cn: 1, scale: scale)
            var sums = [Double](repeating: 0, count: destination)
            for entry in table { sums[entry.di] += Double(entry.alpha) }
            #expect(sums.allSatisfy { abs($0 - 1) < 1e-5 }, "\(source) -> \(destination)")
        }
    }
}
