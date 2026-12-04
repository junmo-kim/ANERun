// Video frames for Clipstral, following the model card's reader (README "Videos"): 16 evenly spaced frames,
// indices np.linspace(0, frame_count - 1, 16).round() over the container's frame count, decoded to RGB, then the
// image transform at 224 px. The publisher reads with OpenCV (FFmpeg backend: CAP_PROP_FRAME_COUNT, seek by
// CAP_PROP_POS_FRAMES, BGR -> RGB, rotation metadata applied); here AVFoundation decodes:
//   * frame count: the number of samples in the video track (FFmpeg's nb_frames for MP4/MOV)
//   * frames: AVAssetReader decodes the track in presentation order and keeps the selected indices
//   * colour: the decoder's 4:2:0 YCbCr planes converted like FFmpeg's swscale in OpenCV (BT.601 unless the stream
//     is tagged BT.709 or BT.2020, nearest chroma, 8-bit fixed point); measured within 1 level of OpenCV's frames
//   * rotation: the track's preferred transform (multiples of 90 degrees) is applied, as OpenCV does by default
import AVFoundation
import CoreVideo
import Foundation

public enum ClipstralVideo {
    public static let frames = ClipstralVision.frames
    /// Decoded frames above this are rejected.
    public static let maxFramePixels = 16_777_216

    /// np.linspace(0, frameCount - 1, count).round().astype(int) (ties to even, last index exact).
    public static func frameIndices(frameCount: Int, count: Int = frames) -> [Int] {
        precondition(frameCount > 0 && count > 1)
        let stop = Double(frameCount - 1), step = stop / Double(count - 1)
        return (0..<count).map { i in
            i == count - 1 ? frameCount - 1 : Int((Double(i) * step).rounded(.toNearestOrEven))
        }
    }

    /// The 16 frames of the video at `url`, preprocessed at 224 px.
    /// Each frame is resized as soon as it is decoded, so at most one full-size frame is held at a time.
    public static func prepare(url: URL) async throws -> [ClipstralPixels] {
        try await decodeFrames(url: url, count: frames) {
            ClipstralImagePrep.prepare(rgb: $0.rgb, width: $0.width, height: $0.height, size: ClipstralImagePrep.frameSize)
        }
    }

    /// Encoded video bytes (AVFoundation reads from a file, so they go through a private temporary file).
    public static func prepare(data: Data) async throws -> [ClipstralPixels] {
        let name = "anerun-video-\(UUID().uuidString).\(fileExtension(of: data))"
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(name)
        try data.write(to: url, options: [.atomic])
        defer { try? FileManager.default.removeItem(at: url) }
        return try await prepare(url: url)
    }

    /// AVURLAsset picks the container by the file extension: "mov" for a QuickTime file (ftyp brand "qt  "), "mp4"
    /// for every other ISO base media file (MP4, M4V, 3GP read the same way).
    static func fileExtension(of data: Data) -> String {
        data.count >= 12 && data[data.startIndex + 4..<data.startIndex + 12].elementsEqual("ftypqt  ".utf8) ? "mov" : "mp4"
    }

    /// The selected frames as interleaved RGB uint8, rotated upright.
    public static func decodeFrames(url: URL, count: Int = frames) async throws
        -> [(rgb: [UInt8], width: Int, height: Int)]
    {
        try await decodeFrames(url: url, count: count) { $0 }
    }

    /// The selected frames, each passed through `transform` right after it is decoded.
    static func decodeFrames<Frame>(url: URL, count: Int,
                                    _ transform: @escaping ((rgb: [UInt8], width: Int, height: Int)) throws -> Frame) async throws
        -> [Frame]
    {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw ImageError.decode("no video track")
        }
        let rotation = try await track.load(.preferredTransform)
        let conversion = Conversion.of(try await track.load(.formatDescriptions).first)
        // AVAssetReader's copyNextSampleBuffer() blocks until the decoder delivers; keep that off the cooperative pool
        let work = BlockingWork { try readFrames(asset: asset, track: track, count: count, rotation: rotation,
                                                 conversion: conversion, transform) }
        return try await withCheckedThrowingContinuation { continuation in
            decodeQueue.async { continuation.resume(with: Result { try work.run() }) }
        }
    }

    /// Dedicated queue for the blocking AVAssetReader loops (concurrent: one stuck decode must not hold up the others).
    static let decodeQueue = DispatchQueue(label: "anerun.clipstral.video-decode", qos: .userInitiated, attributes: .concurrent)

    /// Wraps a non-Sendable blocking closure so it can cross to `decodeQueue`; it runs exactly once, on that queue.
    private final class BlockingWork<Result>: @unchecked Sendable {
        private let body: () throws -> Result
        init(_ body: @escaping () throws -> Result) { self.body = body }
        func run() throws -> Result { try body() }
    }

    /// The blocking part of the decode: count the samples, then read the selected frames. Runs on `decodeQueue`.
    private static func readFrames<Frame>(asset: AVAsset, track: AVAssetTrack, count: Int, rotation: CGAffineTransform,
                                          conversion: Conversion,
                                          _ transform: ((rgb: [UInt8], width: Int, height: Int)) throws -> Frame) throws
        -> [Frame]
    {
        let total = try sampleCount(asset, track)
        guard total > 0 else { throw ImageError.decode("the video has no frames") }
        let indices = frameIndices(frameCount: total, count: count)
        let wanted = Set(indices)

        let reader = try AVAssetReader(asset: asset)
        // the decoder's own YCbCr planes, converted here the way FFmpeg does (VideoToolbox's RGB output interpolates
        // chroma and treats untagged streams differently)
        let format = conversion.fullRange ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: format])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw ImageError.decode("cannot decode the video: \(reader.error?.localizedDescription ?? "unknown error")")
        }
        var decoded: [Int: Frame] = [:]
        var index = 0
        // Number samples the way sampleCount counts them, so a sample that comes back without an image (a frame the
        // decoder dropped) keeps its place instead of shifting every later frame onto the wrong index.
        while index <= indices.last!, let sample = output.copyNextSampleBuffer() {
            let samples = CMSampleBufferGetNumSamples(sample)
            if let buffer = CMSampleBufferGetImageBuffer(sample) {
                if wanted.contains(index) {
                    decoded[index] = try transform(try rgb(buffer, conversion: conversion, transform: rotation))
                }
                index += max(samples, 1)
            } else {
                if samples > 0, let missing = (index..<index + samples).first(where: wanted.contains) {
                    throw ImageError.decode("frame \(missing) of \(total) did not decode")
                }
                index += samples
            }
        }
        if reader.status == .failed {
            throw ImageError.decode("cannot decode the video: \(reader.error?.localizedDescription ?? "unknown error")")
        }
        reader.cancelReading()
        // A container that announces more frames than it decodes: OpenCV's read() fails there, and so do we.
        guard let last = indices.last, decoded[last] != nil else {
            throw ImageError.decode("decoded \(index) of \(total) announced frames")
        }
        return indices.map { decoded[$0]! }
    }

    /// Samples in the track, counted without decoding.
    static func sampleCount(_ asset: AVAsset, _ track: AVAssetTrack) throws -> Int {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw ImageError.decode("cannot read the video: \(reader.error?.localizedDescription ?? "unknown error")")
        }
        var count = 0
        while let sample = output.copyNextSampleBuffer() { count += CMSampleBufferGetNumSamples(sample) }
        if reader.status == .failed {
            throw ImageError.decode("cannot read the video: \(reader.error?.localizedDescription ?? "unknown error")")
        }
        return count
    }

    /// YCbCr -> RGB as OpenCV's FFmpeg backend converts (swscale, yuv420p -> bgr24 at the same size): the stream's
    /// matrix (BT.709 when tagged so, BT.2020 when tagged so, BT.601 otherwise, including untagged streams), video or
    /// full range, each chroma sample used for its 2 x 2 pixels, 8-bit fixed-point coefficients truncated.
    struct Conversion: Equatable {
        var fullRange: Bool
        var kr: Double
        var kb: Double

        static func of(_ description: CMFormatDescription?) -> Conversion {
            let extensions = description.flatMap { CMFormatDescriptionGetExtensions($0) as? [CFString: Any] } ?? [:]
            let full = extensions[kCMFormatDescriptionExtension_FullRangeVideo] as? Bool ?? false
            let matrix = extensions[kCMFormatDescriptionExtension_YCbCrMatrix] as? String
            if matrix == kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2 as String {
                return Conversion(fullRange: full, kr: 0.2126, kb: 0.0722)
            }
            if matrix == kCMFormatDescriptionYCbCrMatrix_ITU_R_2020 as String {
                return Conversion(fullRange: full, kr: 0.2627, kb: 0.0593)
            }
            return Conversion(fullRange: full, kr: 0.299, kb: 0.114)
        }

        /// (cy, crv, cgu, cgv, cbu) scaled by 256.
        var coefficients: (Int, Int, Int, Int, Int) {
            let kg = 1 - kr - kb
            let ys = fullRange ? 1.0 : 255.0 / 219, cs = fullRange ? 255.0 / 127.5 : 255.0 / 112
            func q(_ v: Double) -> Int { Int((v * 256).rounded()) }
            return (q(ys), q(cs * (1 - kr)), q(cs * (1 - kb) * kb / kg), q(cs * (1 - kr) * kr / kg), q(cs * (1 - kb)))
        }
    }

    /// Bi-planar 4:2:0 pixel buffer -> RGB rows, rotated by `transform` (0, 90, 180 or 270 degrees).
    static func rgb(_ buffer: CVPixelBuffer, conversion: Conversion, transform: CGAffineTransform) throws
        -> (rgb: [UInt8], width: Int, height: Int)
    {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        guard CVPixelBufferGetPlaneCount(buffer) == 2, let lumaBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
            let chromaBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)
        else { throw ImageError.decode("unexpected decoded pixel format") }
        guard width * height <= maxFramePixels else {
            throw ImageError.decode("\(width) x \(height) frames exceed \(maxFramePixels) pixels")
        }
        let lumaRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0), chromaRow = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let luma = lumaBase.assumingMemoryBound(to: UInt8.self), chroma = chromaBase.assumingMemoryBound(to: UInt8.self)
        let (cy, crv, cgu, cgv, cbu) = conversion.coefficients
        let yOffset = conversion.fullRange ? 0 : 16
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        rgb.withUnsafeMutableBufferPointer { out in
            for y in 0..<height {
                let yRow = luma + y * lumaRow, cRow = chroma + (y / 2) * chromaRow
                for x in 0..<width {
                    let l = cy * (Int(yRow[x]) - yOffset)
                    let u = Int(cRow[(x / 2) * 2]) - 128, v = Int(cRow[(x / 2) * 2 + 1]) - 128
                    let o = (y * width + x) * 3
                    out[o] = UInt8(clamping: (l + crv * v) >> 8)
                    out[o + 1] = UInt8(clamping: (l - cgu * u - cgv * v) >> 8)
                    out[o + 2] = UInt8(clamping: (l + cbu * u) >> 8)
                }
            }
        }
        return rotate(rgb, width: width, height: height, transform: transform)
    }

    /// Clockwise quarter turns, as AVFoundation's preferred transform displays the frame (OpenCV applies the
    /// stream's rotation by default too).
    static func rotate(_ rgb: [UInt8], width: Int, height: Int, transform: CGAffineTransform)
        -> (rgb: [UInt8], width: Int, height: Int)
    {
        let quarterTurns = Int((atan2(Double(transform.b), Double(transform.a)) / (Double.pi / 2)).rounded())
        let turns = ((quarterTurns % 4) + 4) % 4
        guard turns != 0 else { return (rgb, width, height) }
        let outWidth = turns % 2 == 0 ? width : height, outHeight = turns % 2 == 0 ? height : width
        var out = [UInt8](repeating: 0, count: rgb.count)
        for y in 0..<height {
            for x in 0..<width {
                let (ox, oy): (Int, Int)
                switch turns {
                case 1: (ox, oy) = (height - 1 - y, x)
                case 2: (ox, oy) = (width - 1 - x, height - 1 - y)
                default: (ox, oy) = (y, width - 1 - x)
                }
                let s = (y * width + x) * 3, d = (oy * outWidth + ox) * 3
                out[d] = rgb[s]
                out[d + 1] = rgb[s + 1]
                out[d + 2] = rgb[s + 2]
            }
        }
        return (out, outWidth, outHeight)
    }
}
