import AVFoundation
import CoreVideo
import Foundation
import Testing
import VideoToolbox

@testable import EmbedCore

/// A normalized-looking image whose value encodes (channel, row, column).
private func coded(width: Int, height: Int) -> ClipstralPixels {
    var values = [Float](repeating: 0, count: 3 * width * height)
    for c in 0..<3 {
        for y in 0..<height { for x in 0..<width { values[(c * height + y) * width + x] = Float(c * 100_000 + y * 300 + x) } }
    }
    return ClipstralPixels(values: values, width: width, height: height)
}

private func half(_ count: Int) -> UnsafeMutablePointer<Float16> {
    let p = UnsafeMutablePointer<Float16>.allocate(capacity: count)
    p.initialize(repeating: 99, count: count)
    return p
}

@Suite("Clipstral vision host contract")
struct ClipstralVisionContractTests {
    @Test func bucketsHoldEveryKeepRatioImage() {
        #expect(ClipstralVision.imageBucket(patches: 64) == 256)
        #expect(ClipstralVision.imageBucket(patches: 576) == 768)  // 16:9 -> 448 x 252
        #expect(ClipstralVision.imageBucket(patches: 1024) == 1024)
        #expect(ClipstralVision.imageBucket(patches: 1025) == nil)
        #expect(ClipstralVision.imageBucket(patches: 300, available: [1024]) == 1024)
        // every 448 px keep_ratio size has 64 ... 1024 patches
        for short in stride(from: 1, through: 448, by: 7) {
            let (h, w) = ClipstralImagePrep.targetSize(height: short, width: 448)
            #expect(ClipstralVision.imageBucket(patches: (h / 14) * (w / 14)) != nil)
        }
    }

    @Test func patchesAreInMergeGroupOrder() {
        let image = coded(width: 56, height: 28)  // 4 x 2 patches, 2 x 1 merge groups
        let rows = 12, out = half(rows * 588)
        defer { out.deallocate() }
        ClipstralVision.fillPatches(image, into: out, rows: rows)
        // group (0, 0): patches (0,0) (0,1) (1,0) (1,1); group (0, 1): (0,2) (0,3) (1,2) (1,3)
        let expected = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
        for (row, (pr, pc)) in expected.enumerated() {
            for (c, y, x) in [(0, 0, 0), (1, 3, 5), (2, 13, 13)] {
                let value = Float(out[row * 588 + (c * 14 + y) * 14 + x])
                let want = Float16(Float(c * 100_000 + (pr * 14 + y) * 300 + pc * 14 + x))
                #expect(value == Float(want), "row \(row) c \(c) y \(y) x \(x)")
            }
        }
        #expect((8 * 588..<rows * 588).allSatisfy { out[$0] == 0 })
    }

    @Test func visionAnglesFollowTheGrid() {
        let angles = ClipstralVision.visionAngles(gridRows: 4, columns: 6)
        #expect(angles.count == 24 * 64)
        let f1 = 1 / powf(10000, 2 / 128.0)
        // merge-group order of a 4 x 6 grid: group (gi, gj) -> rows 2gi, 2gi+1, columns 2gj, 2gj+1
        for (index, (r, c)) in [(0, (0, 0)), (3, (1, 1)), (5, (0, 3)), (14, (3, 0)), (23, (3, 5))] {
            #expect(angles[index * 64] == Float(r), "patch \(index) row")
            #expect(angles[index * 64 + 32] == Float(c) * f1, "patch \(index) column")
        }
    }

    @Test func temporalAnglesUseFrameRowAndColumn() {
        let angles = ClipstralVision.temporalAngles(frames: 16, rows: 3, columns: 5)
        #expect(angles.count == 16 * 64 * 64)
        let slot = 7 * 64 + 13  // frame 7, merged row 2, column 3
        #expect(angles[slot * 64] == 7)
        #expect(angles[slot * 64 + 22] == 2)
        #expect(angles[slot * 64 + 43] == 3)
        #expect(abs(angles[slot * 64 + 1] - 7 * powf(10000, -1 / 22.0)) < 1e-6)
        #expect(angles[(7 * 64 + 15) * 64 ..< (7 * 64 + 16) * 64].allSatisfy { $0 == 0 })  // padding slot
    }

    @Test func ropeTablesDuplicateHalvesAndPadIdentity() {
        let angles: [Float] = (0..<(2 * 64)).map { Float($0) * 0.01 }
        let cos = half(3 * 128), sin = half(3 * 128)
        defer { cos.deallocate(); sin.deallocate() }
        ClipstralVision.fillRope(angles, cos: cos, sin: sin, rows: 3)
        #expect(cos[128 + 5] == Float16(Foundation.cos(0.69)) && cos[128 + 69] == cos[128 + 5])
        #expect(sin[128 + 5] == Float16(Foundation.sin(0.69)) && sin[128 + 69] == sin[128 + 5])
        #expect((256..<384).allSatisfy { cos[$0] == 1 && sin[$0] == 0 })
    }

    @Test func biasesMaskPadding() {
        let bias = half(64 * 16)
        defer { bias.deallocate() }
        ClipstralVision.fillTemporalBias(validPerFrame: 40, into: bias)
        for t in 0..<16 {
            #expect((0..<40).allSatisfy { bias[t * 64 + $0] == 0 })
            #expect((40..<64).allSatisfy { bias[t * 64 + $0] == -10000 })
        }
    }

    @Test func clipsMustBeSixteenEqualFramesOfAtMost224() {
        let frame = ClipstralPixels(values: [Float](repeating: 0, count: 3 * 224 * 140), width: 224, height: 140)
        #expect(throws: Never.self) { try ClipstralVision.validateClip(Array(repeating: frame, count: 16)) }
        #expect(throws: RuntimeError.self) { try ClipstralVision.validateClip(Array(repeating: frame, count: 15)) }
        let other = ClipstralPixels(values: [Float](repeating: 0, count: 3 * 140 * 224), width: 140, height: 224)
        #expect(throws: RuntimeError.self) {
            try ClipstralVision.validateClip(Array(repeating: frame, count: 15) + [other])
        }
        let big = ClipstralPixels(values: [Float](repeating: 0, count: 3 * 252 * 224), width: 252, height: 224)
        #expect(throws: RuntimeError.self) { try ClipstralVision.validateClip(Array(repeating: big, count: 16)) }
    }
}

@Suite("Clipstral vision encoder (fake runtime)")
struct ClipstralFakeEncoderTests {
    @Test func imageVectorsAreNormalizedAndDeterministic() async throws {
        let encoder: any PooledVisionEncoder = FakeClipstralVisionEncoder()
        let image = coded(width: 448, height: 336)
        let a = try await encoder.embed(image: image), b = try await encoder.embed(image: image)
        #expect(a.count == 1024 && a == b)
        #expect(abs(a.reduce(0) { $0 + $1 * $1 } - 1) < 1e-4)
        let other = try await encoder.embed(image: coded(width: 448, height: 308))
        #expect(Vectors.cosine(a, other) < 0.9999)
    }

    @Test func rejectsWhatTheModelCannotTake() async {
        let encoder = FakeClipstralVisionEncoder(maxImagePatches: 512, supportsVideo: false)
        await #expect(throws: RuntimeError.self) { try await encoder.embed(image: coded(width: 448, height: 448)) }
        await #expect(throws: RuntimeError.self) { try await encoder.embed(image: coded(width: 30, height: 28)) }
        let frame = coded(width: 224, height: 224)
        await #expect(throws: RuntimeError.self) { try await encoder.embed(video: Array(repeating: frame, count: 16)) }
    }

    @Test func videoDependsOnFrameOrder() async throws {
        let encoder = FakeClipstralVisionEncoder()
        let frames = (0..<16).map { t in
            ClipstralPixels(values: [Float](repeating: Float(t), count: 3 * 224 * 168), width: 224, height: 168)
        }
        let forward = try await encoder.embed(video: frames), backward = try await encoder.embed(video: frames.reversed())
        #expect(forward.count == 1024 && Vectors.cosine(forward, backward) < 0.9999)
    }
}

@Suite("Clipstral video frames", .timeLimit(.minutes(2)))
struct ClipstralVideoTests {
    @Test func frameIndicesMatchNumpyLinspaceRound() {
        // np.linspace(0, n - 1, 16).round().astype(int)
        let expected: [Int: [Int]] = [
            1: Array(repeating: 0, count: 16),
            2: Array(repeating: 0, count: 8) + Array(repeating: 1, count: 8),
            15: [0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14],
            17: [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16],
            40: [0, 3, 5, 8, 10, 13, 16, 18, 21, 23, 26, 29, 31, 34, 36, 39],
            1799: [0, 120, 240, 360, 479, 599, 719, 839, 959, 1079, 1199, 1319, 1438, 1558, 1678, 1798],
        ]
        for (count, indices) in expected { #expect(ClipstralVideo.frameIndices(frameCount: count) == indices, "\(count)") }
    }

    enum Codec {
        /// Motion-JPEG in a QuickTime file: a software codec, so it works on hosts without a hardware video engine.
        case software
        /// H.264 in an MP4 file: needs the hardware encoder and decoder (absent in GitHub's macOS VM runners).
        case h264

        var avCodec: AVVideoCodecType { self == .software ? .jpeg : .h264 }
        var fileType: AVFileType { self == .software ? .mov : .mp4 }
        var fileExtension: String { self == .software ? "mov" : "mp4" }
    }

    struct ClipError: Error, CustomStringConvertible {
        let description: String
    }

    /// Whether this host can encode and decode H.264 in hardware. The H.264 cases are gated on this (not on CI):
    /// VM runners have no media engine, where the AVAssetWriter/AVAssetReader H.264 paths stall instead of failing.
    static let hardwareH264: Bool = {
        guard VTIsHardwareDecodeSupported(kCMVideoCodecType_H264) else { return false }
        var list: CFArray?
        guard VTCopyVideoEncoderList(nil, &list) == noErr, let encoders = list as? [[String: Any]] else { return false }
        return encoders.contains {
            ($0[kVTVideoEncoderList_CodecType as String] as? UInt32) == kCMVideoCodecType_H264
                && ($0[kVTVideoEncoderList_IsHardwareAccelerated as String] as? Bool) == true
        }
    }()

    /// Writes a clip whose frame i is a flat colour that encodes i. Every wait is bounded: a codec that never
    /// progresses fails with a ClipError instead of hanging the run.
    static func writeClip(frames: Int, width: Int, height: Int, rotated: Bool = false, codec: Codec = .software,
                          timeout: Duration = .seconds(30)) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("clipstral-\(UUID().uuidString).\(codec.fileExtension)")
        let writer = try AVAssetWriter(outputURL: url, fileType: codec.fileType)
        var settings: [String: Any] = [AVVideoCodecKey: codec.avCodec, AVVideoWidthKey: width, AVVideoHeightKey: height]
        if codec == .h264 { settings[AVVideoCompressionPropertiesKey] = [AVVideoAverageBitRateKey: 4_000_000] }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        if rotated { input.transform = CGAffineTransform(rotationAngle: .pi / 2) }
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
        ])
        writer.add(input)
        guard writer.startWriting() else { throw ClipError(description: "cannot start writing: \(String(describing: writer.error))") }
        writer.startSession(atSourceTime: .zero)
        let deadline = ContinuousClock.now + timeout
        for i in 0..<frames {
            while !input.isReadyForMoreMediaData {
                if writer.status == .failed { throw ClipError(description: "\(codec) writer failed: \(String(describing: writer.error))") }
                if ContinuousClock.now > deadline {
                    writer.cancelWriting()
                    throw ClipError(description: "\(codec) encoder not ready for frame \(i) of \(frames) within \(timeout)")
                }
                try await Task.sleep(for: .milliseconds(2))
            }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
            let pixel = buffer!
            CVPixelBufferLockBaseAddress(pixel, [])
            let base = CVPixelBufferGetBaseAddress(pixel)!.assumingMemoryBound(to: UInt8.self)
            let rowBytes = CVPixelBufferGetBytesPerRow(pixel)
            for y in 0..<height {
                for x in 0..<width {
                    let p = base + y * rowBytes + x * 4
                    // left half: grey level 5 * i; right half: black (shows the rotation)
                    let v = UInt8(x < width / 2 ? 5 * i : 0)
                    p[0] = v; p[1] = v; p[2] = v; p[3] = 255
                }
            }
            CVPixelBufferUnlockBaseAddress(pixel, [])
            #expect(adaptor.append(pixel, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 25)))
        }
        input.markAsFinished()
        let finished = await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
            let once = Once(continuation)
            writer.finishWriting { once.resume(true) }
            DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(Int(timeout.components.seconds))) { once.resume(false) }
        }
        guard finished else {
            writer.cancelWriting()
            throw ClipError(description: "\(codec) writer did not finish within \(timeout)")
        }
        guard writer.status == .completed else {
            throw ClipError(description: "\(codec) writer ended \(writer.status.rawValue): \(String(describing: writer.error))")
        }
        return url
    }

    /// Resumes its continuation at most once (the writer's completion and the timeout race).
    private final class Once: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<Bool, Never>?
        init(_ continuation: CheckedContinuation<Bool, Never>) { self.continuation = continuation }
        func resume(_ value: Bool) {
            lock.lock()
            let c = continuation
            continuation = nil
            lock.unlock()
            c?.resume(returning: value)
        }
    }

    @Test func encodedBytesGoThroughAFileOfTheirContainerType() async throws {
        let url = try await Self.writeClip(frames: 20, width: 96, height: 64)
        defer { try? FileManager.default.removeItem(at: url) }
        let data = try Data(contentsOf: url)
        #expect(ClipstralVideo.fileExtension(of: data) == "mov")
        // an ISO base media file (MP4 brand) and anything unrecognised read as mp4
        #expect(ClipstralVideo.fileExtension(of: Data([0, 0, 0, 20]) + Data("ftypisom".utf8)) == "mp4")
        #expect(ClipstralVideo.fileExtension(of: Data([0, 0, 0, 20]) + Data("ftypqt  ".utf8)) == "mov")
        #expect(ClipstralVideo.fileExtension(of: Data("x".utf8)) == "mp4")
        let frames = try await ClipstralVideo.prepare(data: data)
        #expect(frames.count == 16 && frames.allSatisfy { $0.width == 224 && $0.height == 168 })
        #expect(try await ClipstralVideo.prepare(url: url) == frames)
    }

    /// The MP4 + H.264 path, only where the host has a hardware H.264 encoder and decoder.
    @Test(.enabled(if: ClipstralVideoTests.hardwareH264, "needs a hardware H.264 encoder and decoder"))
    func h264InAnMP4GoesThroughAnMP4File() async throws {
        let url = try await Self.writeClip(frames: 20, width: 96, height: 64, codec: .h264)
        defer { try? FileManager.default.removeItem(at: url) }
        let data = try Data(contentsOf: url)
        #expect(ClipstralVideo.fileExtension(of: data) == "mp4")
        let frames = try await ClipstralVideo.prepare(data: data)
        #expect(frames.count == 16 && frames.allSatisfy { $0.width == 224 && $0.height == 168 })
        #expect(try await ClipstralVideo.prepare(url: url) == frames)
    }

    @Test(.enabled(if: ClipstralVideoTests.hardwareH264, "needs a hardware H.264 encoder and decoder"))
    func h264FramesAndRotationDecodeInOrder() async throws {
        let url = try await Self.writeClip(frames: 40, width: 128, height: 96, rotated: true, codec: .h264)
        defer { try? FileManager.default.removeItem(at: url) }
        let frames = try await ClipstralVideo.decodeFrames(url: url)
        #expect(frames.count == 16 && frames.allSatisfy { $0.width == 96 && $0.height == 128 })
        for (frame, index) in zip(frames, ClipstralVideo.frameIndices(frameCount: 40)) {
            #expect(abs(Int(frame.rgb[(10 * 96 + 48) * 3]) - 5 * index) <= 4, "frame \(index)")
        }
    }

    @Test func decodesTheSelectedFramesInOrder() async throws {
        let url = try await Self.writeClip(frames: 40, width: 128, height: 96)
        defer { try? FileManager.default.removeItem(at: url) }
        let frames = try await ClipstralVideo.decodeFrames(url: url)
        #expect(frames.count == 16)
        for (frame, index) in zip(frames, ClipstralVideo.frameIndices(frameCount: 40)) {
            #expect(frame.width == 128 && frame.height == 96)
            let left = Int(frame.rgb[(48 * 128 + 10) * 3]), right = Int(frame.rgb[(48 * 128 + 118) * 3])
            #expect(abs(left - 5 * index) <= 4, "frame \(index): \(left)")
            #expect(right <= 4)
        }
        let prepared = try await ClipstralVideo.prepare(url: url)
        #expect(prepared.count == 16 && prepared.allSatisfy { $0.width == 224 && $0.height == 168 })
    }

    @Test func appliesTheRotationOfTheTrack() async throws {
        let url = try await Self.writeClip(frames: 16, width: 128, height: 96, rotated: true)
        defer { try? FileManager.default.removeItem(at: url) }
        let frames = try await ClipstralVideo.decodeFrames(url: url)
        // 90 degrees clockwise: 96 x 128, the bright left half is now on top
        #expect(frames[15].width == 96 && frames[15].height == 128)
        #expect(abs(Int(frames[15].rgb[(10 * 96 + 48) * 3]) - 75) <= 4)
        #expect(Int(frames[15].rgb[(118 * 96 + 48) * 3]) <= 4)
    }

    /// Decodes running together must not starve each other or the rest of the run (the cooperative pool stays free).
    @Test func concurrentDecodesDoNotBlockTheCooperativePool() async throws {
        let url = try await Self.writeClip(frames: 20, width: 96, height: 64)
        defer { try? FileManager.default.removeItem(at: url) }
        let results = try await withThrowingTaskGroup(of: Int.self) { group in
            for _ in 0..<8 { group.addTask { try await ClipstralVideo.decodeFrames(url: url).count } }
            var all: [Int] = []
            for try await n in group { all.append(n) }
            return all
        }
        #expect(results == Array(repeating: 16, count: 8))
    }

    @Test func colourConversionUsesTheClassicFixedPointCoefficients() {
        // the 8-bit BT.601 / BT.709 video-range integer formulas
        #expect(ClipstralVideo.Conversion.of(nil).coefficients == (298, 409, 100, 208, 516))
        #expect(ClipstralVideo.Conversion(fullRange: false, kr: 0.2126, kb: 0.0722).coefficients == (298, 459, 55, 136, 541))
        #expect(ClipstralVideo.Conversion(fullRange: true, kr: 0.299, kb: 0.114).coefficients == (256, 359, 88, 183, 454))
    }

    @Test func rejectsNonVideos() async {
        await #expect(throws: (any Error).self) { try await ClipstralVideo.prepare(data: Data("not a video".utf8)) }
    }
}

@Suite("Clipstral vision self-test")
struct ClipstralVisionSelfTestTests {
    @Test func patternMatchesThePythonGenerator() {
        // clipstral_vision.pattern(224, 168, 21), float32 little endian
        let image = ClipstralVisionSelfTest.pattern(width: 224, height: 168, shift: 21)
        let digest = image.values.withUnsafeBytes { SHA256Hasher.hex(Array($0)) }
        #expect(digest == "59be26c7b7c500891ac877d29e288adedbb966404f6c75c3db021092ad5e5ea0")
    }

    /// A package directory whose expectations are what `encoder` returns, optionally with the video vector spoiled.
    static func package(_ encoder: any PooledVisionEncoder, spoilVideo: Bool) async throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("clipstral-st-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var blob = Data(), tests: [String] = []
        func put(_ vector: [Float]) -> Int {
            let offset = blob.count
            for v in vector { withUnsafeBytes(of: v.bitPattern.littleEndian) { blob.append(contentsOf: $0) } }
            return offset
        }
        for (n, (w, h)) in [(1024, (448, 420)), (256, (112, 448))] {
            let offset = put(try await encoder.embed(image: ClipstralVisionSelfTest.pattern(width: w, height: h)))
            tests.append(#"{"function": "image_\#(n)", "kind": "image", "width": \#(w), "height": \#(h), "#
                         + #""expected": {"offset": \#(offset)}}"#)
        }
        var video = try await encoder.embed(video: (0..<16).map {
            ClipstralVisionSelfTest.pattern(width: 224, height: 168, shift: 7 * $0)
        })
        if spoilVideo { video = video.reversed() }
        let offset = put(video)
        tests.append(#"{"function": "frames16+temporal", "kind": "video", "width": 224, "height": 168, "#
                     + #""frame_shift": 7, "expected": {"offset": \#(offset)}}"#)
        let json = #"{"format": "anerun-clipstral-vision-selftest/1", "bin": "vision-selftest.bin", "#
            + #""tolerance": {"min_cos": 0.999}, "tests": [\#(tests.joined(separator: ","))]}"#
        try Data(json.utf8).write(to: directory.appendingPathComponent("vision-selftest.json"))
        try blob.write(to: directory.appendingPathComponent("vision-selftest.bin"))
        return directory
    }

    @Test func passesMatchingFunctionsAndFailsTheRest() async throws {
        let encoder = FakeClipstralVisionEncoder()
        let good = try await Self.package(encoder, spoilVideo: false)
        defer { try? FileManager.default.removeItem(at: good) }
        let results = try await ClipstralVisionSelfTest.run(encoder: encoder, directory: good)
        #expect(results.map(\.function) == ["image_1024", "image_256", "frames16", "temporal"])
        #expect(results.allSatisfy { $0.passed })

        let bad = try await Self.package(encoder, spoilVideo: true)
        defer { try? FileManager.default.removeItem(at: bad) }
        let spoiled = try await ClipstralVisionSelfTest.run(encoder: encoder, directory: bad)
        #expect(spoiled.filter { !$0.passed }.map(\.function) == ["frames16", "temporal"])
        // without the video functions the video case fails with an error
        let imagesOnly = try await ClipstralVisionSelfTest.run(encoder: FakeClipstralVisionEncoder(supportsVideo: false),
                                                               directory: good)
        #expect(imagesOnly.filter { !$0.passed && $0.error != nil }.count == 2)
    }
}
