// Mistral Multimodal Embed (Clipstral) image and video towers on the Neural Engine. The package
// (ClipstralVision.mlpackage, tools/convert/clipstral_vision.py) has three kinds of fixed-shape function:
//
//   image_{N}  one image of up to N 14 px patches (N in imageBuckets) -> embedding [1,1024] fp32
//   frames16   16 frames of up to 256 patches (224 px) -> merged tokens [16,64,1024] fp16
//   temporal   the 4-layer temporal encoder over all 16 x 64 token slots, amax, projection -> embedding [1,1024]
//
// The host side (ClipstralVision below) builds the inputs exactly like host_* in clipstral_vision.py: patches in
// 2 x 2 merge-group order, rotate-half RoPE tables, and 0 / -10000 key and pool biases for padding. The vectors are
// L2-normalized here in float32, like the publisher's F.normalize(embeds.float()).
@preconcurrency import CoreML
import Foundation

/// Images and videos -> one L2-normalized vector each (Clipstral: 1024-d, shared with the text tower's space).
public protocol PooledVisionEncoder: Sendable {
    var dimensions: Int { get }
    /// The most 14 px patches of one image (0 without image functions).
    var maxImagePatches: Int { get }
    var supportsVideo: Bool { get }
    /// One image prepared at 448 px (ClipstralImagePrep.prepare).
    func embed(image: ClipstralPixels) async throws -> [Float]
    /// One clip: exactly `ClipstralVision.frames` frames of the same size, prepared at 224 px, in time order.
    func embed(video frames: [ClipstralPixels]) async throws -> [Float]
    /// Loads (and on first use compiles) every function.
    func warm() async throws
}

/// The host contract of ClipstralVision.mlpackage.
public enum ClipstralVision {
    public static let dimensions = 1024
    public static let patch = 14
    static let patchValues = 3 * 14 * 14  // 588, [channel][row][column]
    static let headDim = 128
    static let angles = 64
    /// Patch counts of the image functions (448 px keep_ratio images have 64...1024 patches).
    public static let imageBuckets = [256, 512, 768, 1024]
    public static let frames = 16
    public static let framePatches = 256
    public static let frameTokens = 64
    public static let maskBias: Float16 = -10000
    static let ropeTheta: Float = 10000

    public static func imageFunction(_ patches: Int) -> String { "image_\(patches)" }
    public static let framesFunction = "frames16"
    public static let temporalFunction = "temporal"

    /// The smallest image function that holds `patches` patches.
    public static func imageBucket(patches: Int, available: [Int] = imageBuckets) -> Int? {
        available.sorted().first { $0 >= patches }
    }

    /// Throws unless `frames` is one clip the video functions take.
    public static func validateClip(_ frames: [ClipstralPixels]) throws {
        guard frames.count == Self.frames else {
            throw RuntimeError.unsupported("a video needs \(Self.frames) frames, got \(frames.count)")
        }
        let first = frames[0]
        guard frames.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
            throw RuntimeError.unsupported("video frames differ in size")
        }
        guard first.patches <= framePatches, first.width % 28 == 0, first.height % 28 == 0 else {
            throw RuntimeError.unsupported("\(first.width) x \(first.height) frames exceed 224 x 224")
        }
    }

    // MARK: - inputs

    /// The image's patches in merge-group order into `rows` x 588 values; rows after the image's are zero.
    static func fillPatches(_ image: ClipstralPixels, into out: UnsafeMutablePointer<Float16>, rows: Int) {
        let columns = image.width / patch, gridRows = image.height / patch
        precondition(columns % 2 == 0 && gridRows % 2 == 0 && columns * gridRows <= rows)
        let plane = image.width * image.height
        image.values.withUnsafeBufferPointer { pixels in
            var row = 0
            for gi in 0..<(gridRows / 2) {
                for gj in 0..<(columns / 2) {
                    for (kh, kw) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let top = (2 * gi + kh) * patch, left = (2 * gj + kw) * patch
                        let dst = out + row * patchValues
                        for c in 0..<3 {
                            for y in 0..<patch {
                                let src = c * plane + (top + y) * image.width + left
                                let d = dst + (c * patch + y) * patch
                                for x in 0..<patch { d[x] = Float16(pixels[src + x]) }
                            }
                        }
                        row += 1
                    }
                }
            }
            (out + row * patchValues).update(repeating: 0, count: (rows - row) * patchValues)
        }
    }

    /// 64 RoPE angles of every patch of a `gridRows` x `columns` grid, in merge-group order: angle a < 32 is
    /// row * f[2a], a >= 32 is column * f[2(a - 32) + 1], f[i] = 10000^(-2i/128) (precompute_freqs_cis_2d).
    static func visionAngles(gridRows: Int, columns: Int) -> [Float] {
        let f = (0..<angles).map { 1 / powf(ropeTheta, Float(2 * $0) / Float(headDim)) }
        var out = [Float]()
        out.reserveCapacity(gridRows * columns * angles)
        for gi in 0..<(gridRows / 2) {
            for gj in 0..<(columns / 2) {
                for (kh, kw) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let r = Float(2 * gi + kh), c = Float(2 * gj + kw)
                    for a in 0..<32 { out.append(r * f[2 * a]) }
                    for a in 0..<32 { out.append(c * f[2 * a + 1]) }
                }
            }
        }
        return out
    }

    /// 64 angles of each of `frames` x 64 token slots for frames of a `rows` x `columns` merged grid
    /// (precompute_temporal_rope3d): frame * g22, merged row * g21, merged column * g21, gK[i] = 10000^(-i/K).
    /// Padding slots get 0.
    static func temporalAngles(frames: Int, rows: Int, columns: Int) -> [Float] {
        func freqs(_ n: Int) -> [Float] { (0..<n).map { powf(ropeTheta, -Float($0) / Float(n)) } }
        let nh = angles / 3, nw = angles / 3, nt = angles - nh - nw
        let ft = freqs(nt), fh = freqs(nh), fw = freqs(nw)
        var out = [Float](repeating: 0, count: frames * frameTokens * angles)
        for t in 0..<frames {
            for s in 0..<(rows * columns) {
                let base = (t * frameTokens + s) * angles
                let r = Float(s / columns), c = Float(s % columns)
                for i in 0..<nt { out[base + i] = Float(t) * ft[i] }
                for i in 0..<nh { out[base + nt + i] = r * fh[i] }
                for i in 0..<nw { out[base + nt + nh + i] = c * fw[i] }
            }
        }
        return out
    }

    /// cos / sin tables [rows, 128] (each angle twice: rotate-half); rows past the angles get cos 1, sin 0.
    static func fillRope(_ angles: [Float], cos: UnsafeMutablePointer<Float16>, sin: UnsafeMutablePointer<Float16>,
                         rows: Int)
    {
        let count = angles.count / Self.angles
        precondition(count <= rows)
        for p in 0..<rows {
            for a in 0..<Self.angles {
                let (c, s): (Float16, Float16)
                if p < count {
                    let angle = angles[p * Self.angles + a]
                    (c, s) = (Float16(Foundation.cos(angle)), Float16(Foundation.sin(angle)))
                } else {
                    (c, s) = (1, 0)
                }
                cos[p * headDim + a] = c
                cos[p * headDim + Self.angles + a] = c
                sin[p * headDim + a] = s
                sin[p * headDim + Self.angles + a] = s
            }
        }
    }

    /// 0 for the first `valid` of `count` entries, -10000 for the rest.
    static func fillBias(valid: Int, count: Int, into out: UnsafeMutablePointer<Float16>) {
        out.update(repeating: 0, count: valid)
        (out + valid).update(repeating: maskBias, count: count - valid)
    }

    /// Valid merged-token slots of each frame: 0...valid-1 of 64.
    static func fillTemporalBias(validPerFrame: Int, into out: UnsafeMutablePointer<Float16>) {
        for t in 0..<frames { fillBias(valid: validPerFrame, count: frameTokens, into: out + t * frameTokens) }
    }
}

// MARK: - Core ML

/// One function's fp16 inputs, allocated per call (the largest, frames16, is 4.8 MB of patches).
final class HalfInputs {
    private(set) var arrays: [String: MLMultiArray] = [:]

    func add(_ name: String, _ shape: [Int]) throws -> UnsafeMutablePointer<Float16> {
        let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float16)
        arrays[name] = array
        return array.dataPointer.assumingMemoryBound(to: Float16.self)
    }

    func provider() throws -> MLDictionaryFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: arrays.mapValues { MLFeatureValue(multiArray: $0) })
    }
}

/// ClipstralVision.mlpackage on the Neural Engine. Functions that are missing from the package are not served.
public final class CoreMLClipstralVisionEncoder: PooledVisionEncoder, @unchecked Sendable {
    private let images: [Int: MLModel]
    private let framesModel: MLModel?
    private let temporalModel: MLModel?

    public var dimensions: Int { ClipstralVision.dimensions }
    public var imageBuckets: [Int] { images.keys.sorted() }
    public var maxImagePatches: Int { imageBuckets.last ?? 0 }
    public var supportsVideo: Bool { framesModel != nil && temporalModel != nil }

    public var functionNames: [String] {
        imageBuckets.map(ClipstralVision.imageFunction)
            + (supportsVideo ? [ClipstralVision.framesFunction, ClipstralVision.temporalFunction] : [])
    }

    private init(images: [Int: MLModel], frames: MLModel?, temporal: MLModel?) {
        self.images = images
        framesModel = frames
        temporalModel = temporal
    }

    /// The same encoder with only the functions named in `allowed` (for example the ones that passed a self-test).
    public func keeping(_ allowed: Set<String>) -> CoreMLClipstralVisionEncoder {
        let video = allowed.contains(ClipstralVision.framesFunction) && allowed.contains(ClipstralVision.temporalFunction)
        return CoreMLClipstralVisionEncoder(
            images: images.filter { allowed.contains(ClipstralVision.imageFunction($0.key)) },
            frames: video ? framesModel : nil, temporal: video ? temporalModel : nil)
    }

    /// Loads `functions` (default: all) of the package at `url` (.mlpackage or .mlmodelc).
    public static func load(model url: URL, functions: Set<String>? = nil,
                            computeUnits: MLComputeUnits = .cpuAndNeuralEngine) async throws -> CoreMLClipstralVisionEncoder
    {
        let compiled = url.pathExtension == "mlmodelc" ? url : try await compiledModelURL(url)
        var names: [(String, String)] = ClipstralVision.imageBuckets.map {
            (ClipstralVision.imageFunction($0), ClipstralVision.imageFunction($0))
        }
        names += [(ClipstralVision.framesFunction, ClipstralVision.framesFunction),
                  (ClipstralVision.temporalFunction, ClipstralVision.temporalFunction)]
        if let functions { names = names.filter { functions.contains($0.0) } }
        let models = try await loadFunctions(compiled, names, computeUnits: computeUnits)
        var images: [Int: MLModel] = [:]
        for bucket in ClipstralVision.imageBuckets {
            guard let model = models[ClipstralVision.imageFunction(bucket)] else { continue }
            try checkImage(model, patches: bucket)
            images[bucket] = model
        }
        if let frames = models[ClipstralVision.framesFunction] { try checkFrames(frames) }
        if let temporal = models[ClipstralVision.temporalFunction] { try checkTemporal(temporal) }
        return CoreMLClipstralVisionEncoder(images: images, frames: models[ClipstralVision.framesFunction],
                                            temporal: models[ClipstralVision.temporalFunction])
    }

    static let layout = "the Clipstral vision package layout"

    static func checkImage(_ model: MLModel, patches n: Int) throws {
        try checkSignature(model, name: ClipstralVision.imageFunction(n), inputs: [
            ("patches", [1, n, ClipstralVision.patchValues]), ("rope_cos", [n, 128]), ("rope_sin", [n, 128]),
            ("key_bias", [1, 1, 1, n]), ("pool_bias", [1, n / 4, 1]),
        ], output: "embedding", layout: layout)
    }

    static func checkFrames(_ model: MLModel) throws {
        let n = ClipstralVision.framePatches
        try checkSignature(model, name: ClipstralVision.framesFunction, inputs: [
            ("patches", [ClipstralVision.frames, n, ClipstralVision.patchValues]), ("rope_cos", [n, 128]),
            ("rope_sin", [n, 128]), ("key_bias", [1, 1, 1, n]),
        ], output: "tokens", layout: layout)
    }

    static func checkTemporal(_ model: MLModel) throws {
        let m = ClipstralVision.frames * ClipstralVision.frameTokens
        try checkSignature(model, name: ClipstralVision.temporalFunction, inputs: [
            ("tokens", [1, m, ClipstralVision.dimensions]), ("rope_cos", [m, 128]), ("rope_sin", [m, 128]),
            ("key_bias", [1, 1, 1, m]), ("pool_bias", [1, m, 1]),
        ], output: "embedding", layout: layout)
    }

    public func warm() async throws {
        for bucket in imageBuckets {
            // a 448-wide image with exactly `bucket` patches: 32 columns x bucket / 32 rows
            let image = ClipstralPixels(values: [Float](repeating: 0, count: 3 * 448 * bucket / 32 * 14),
                                        width: 448, height: bucket / 32 * 14)
            _ = try await embed(image: image)
        }
        if supportsVideo {
            let frame = ClipstralPixels(values: [Float](repeating: 0, count: 3 * 224 * 224), width: 224, height: 224)
            _ = try await embed(video: Array(repeating: frame, count: ClipstralVision.frames))
        }
    }

    public func embed(image: ClipstralPixels) async throws -> [Float] {
        guard image.width % 28 == 0, image.height % 28 == 0 else {
            throw RuntimeError.unsupported("\(image.width) x \(image.height) is not a multiple of 28 px")
        }
        let patches = image.patches
        guard let n = ClipstralVision.imageBucket(patches: patches, available: imageBuckets), let model = images[n] else {
            throw RuntimeError.unsupported("\(patches) image patches do not fit (at most \(maxImagePatches))")
        }
        let inputs = HalfInputs()
        ClipstralVision.fillPatches(image, into: try inputs.add("patches", [1, n, ClipstralVision.patchValues]), rows: n)
        let angles = ClipstralVision.visionAngles(gridRows: image.height / 14, columns: image.width / 14)
        ClipstralVision.fillRope(angles, cos: try inputs.add("rope_cos", [n, 128]), sin: try inputs.add("rope_sin", [n, 128]),
                                 rows: n)
        ClipstralVision.fillBias(valid: patches, count: n, into: try inputs.add("key_bias", [1, 1, 1, n]))
        ClipstralVision.fillBias(valid: patches / 4, count: n / 4, into: try inputs.add("pool_bias", [1, n / 4, 1]))
        let output = try await model.prediction(from: inputs.provider())
        return try Self.embedding(output, function: ClipstralVision.imageFunction(n))
    }

    public func embed(video frames: [ClipstralPixels]) async throws -> [Float] {
        guard let framesModel, let temporalModel else { throw RuntimeError.unsupported("this package has no video functions") }
        try ClipstralVision.validateClip(frames)
        let n = ClipstralVision.framePatches, count = ClipstralVision.frames, width = frames[0].width
        let height = frames[0].height
        let inputs = HalfInputs()
        let patches = try inputs.add("patches", [count, n, ClipstralVision.patchValues])
        for (t, frame) in frames.enumerated() {
            ClipstralVision.fillPatches(frame, into: patches + t * n * ClipstralVision.patchValues, rows: n)
        }
        let angles = ClipstralVision.visionAngles(gridRows: height / 14, columns: width / 14)
        ClipstralVision.fillRope(angles, cos: try inputs.add("rope_cos", [n, 128]), sin: try inputs.add("rope_sin", [n, 128]),
                                 rows: n)
        ClipstralVision.fillBias(valid: frames[0].patches, count: n, into: try inputs.add("key_bias", [1, 1, 1, n]))
        let tokens = try await framesModel.prediction(from: inputs.provider())
        guard let merged = tokens.featureValue(for: "tokens")?.multiArrayValue else {
            throw RuntimeError.model("frames16 returned no tokens")
        }

        let slots = count * ClipstralVision.frameTokens, valid = frames[0].patches / 4
        let temporal = HalfInputs()
        try Self.copyTokens(merged, into: try temporal.add("tokens", [1, slots, ClipstralVision.dimensions]))
        let rows = height / 28, columns = width / 28
        ClipstralVision.fillRope(ClipstralVision.temporalAngles(frames: count, rows: rows, columns: columns),
                                 cos: try temporal.add("rope_cos", [slots, 128]), sin: try temporal.add("rope_sin", [slots, 128]),
                                 rows: slots)
        ClipstralVision.fillTemporalBias(validPerFrame: valid, into: try temporal.add("key_bias", [1, 1, 1, slots]))
        ClipstralVision.fillTemporalBias(validPerFrame: valid, into: try temporal.add("pool_bias", [1, slots, 1]))
        let output = try await temporalModel.prediction(from: temporal.provider())
        return try Self.embedding(output, function: ClipstralVision.temporalFunction)
    }

    /// The frames16 output [16, 64, 1024] (any strides, fp16 or fp32) as contiguous fp16 rows.
    static func copyTokens(_ array: MLMultiArray, into out: UnsafeMutablePointer<Float16>) throws {
        let shape = array.shape.map(\.intValue), strides = array.strides.map(\.intValue)
        let frames = ClipstralVision.frames, slots = ClipstralVision.frameTokens, width = ClipstralVision.dimensions
        guard shape == [frames, slots, width] else {
            throw RuntimeError.model("frames16 tokens are \(shape), want [\(frames), \(slots), \(width)]")
        }
        for t in 0..<frames {
            for s in 0..<slots {
                let base = t * strides[0] + s * strides[1], dst = out + (t * slots + s) * width
                switch array.dataType {
                case .float16:
                    let src = array.dataPointer.assumingMemoryBound(to: Float16.self) + base
                    if strides[2] == 1 { dst.update(from: src, count: width) } else {
                        for c in 0..<width { dst[c] = src[c * strides[2]] }
                    }
                case .float32:
                    let src = array.dataPointer.assumingMemoryBound(to: Float.self) + base
                    for c in 0..<width { dst[c] = Float16(src[c * strides[2]]) }
                default:
                    throw RuntimeError.model("unexpected frames16 output type \(array.dataType.rawValue)")
                }
            }
        }
    }

    static func embedding(_ output: MLFeatureProvider, function: String) throws -> [Float] {
        guard let array = output.featureValue(for: "embedding")?.multiArrayValue else {
            throw RuntimeError.model("\(function) returned no embedding")
        }
        let vector = try rows(of: array, count: 1, width: ClipstralVision.dimensions)[0]
        guard vector.allSatisfy(\.isFinite) else { throw RuntimeError.model("\(function) returned a non-finite embedding") }
        return Vectors.l2Normalized(vector)
    }
}

// MARK: - fake

/// A deterministic stand-in with the real encoder's input checks: the vector depends on every pixel (and, for a
/// video, on frame order) and is L2-normalized.
public struct FakeClipstralVisionEncoder: PooledVisionEncoder {
    public let maxImagePatches: Int
    public let supportsVideo: Bool
    public var dimensions: Int { ClipstralVision.dimensions }

    public init(maxImagePatches: Int = 1024, supportsVideo: Bool = true) {
        self.maxImagePatches = maxImagePatches
        self.supportsVideo = supportsVideo
    }

    public func warm() async throws {}

    public func embed(image: ClipstralPixels) async throws -> [Float] {
        guard image.width % 28 == 0, image.height % 28 == 0 else {
            throw RuntimeError.unsupported("\(image.width) x \(image.height) is not a multiple of 28 px")
        }
        guard image.patches <= maxImagePatches else {
            throw RuntimeError.unsupported("\(image.patches) image patches do not fit (at most \(maxImagePatches))")
        }
        return Vectors.l2Normalized(Self.features(image, salt: 0))
    }

    public func embed(video frames: [ClipstralPixels]) async throws -> [Float] {
        guard supportsVideo else { throw RuntimeError.unsupported("this package has no video functions") }
        try ClipstralVision.validateClip(frames)
        var sum = [Float](repeating: 0, count: dimensions)
        for (t, frame) in frames.enumerated() {
            for (i, v) in Self.features(frame, salt: t + 1).enumerated() { sum[i] += v }
        }
        return Vectors.l2Normalized(sum)
    }

    static func features(_ image: ClipstralPixels, salt: Int) -> [Float] {
        var out = [Float](repeating: 0, count: ClipstralVision.dimensions)
        for (i, v) in image.values.enumerated() {
            let slot = ((i &* 2_654_435_761 &+ salt &* 40_503) % out.count + out.count) % out.count
            out[slot] += Foundation.sin(v * 0.37 + Float(i % 97) + Float(salt))
        }
        out[(image.width * 7 + image.height) % out.count] += 1
        return out
    }
}
