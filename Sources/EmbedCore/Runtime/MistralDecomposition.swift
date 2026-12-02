import Accelerate
@preconcurrency import CoreML
import Foundation

/// Raw little-endian bfloat16 token rows, memory-mapped. Widening bf16 to Float32 is exact.
struct MistralTokenTable: Sendable {
    private let data: Data

    init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url, options: .alwaysMapped))
    }

    init(data: Data) throws(RuntimeError) {
        guard data.count == MistralContract.vocabulary * MistralContract.hidden * 2 else {
            throw .model("invalid \(MistralContract.tokenTable) size \(data.count)")
        }
        self.data = data
    }

    func gatherFloat<C: Collection>(_ ids: C, into target: UnsafeMutablePointer<Float>) throws where C.Element == Int32 {
        let width = MistralContract.hidden
        try data.withUnsafeBytes { bytes in
            let base = bytes.baseAddress!
            for (offset, id) in ids.enumerated() {
                guard id >= 0, Int(id) < MistralContract.vocabulary else {
                    throw RuntimeError.model("token id \(id) is outside the mistral-multimodal-embed vocabulary")
                }
                let row = base + Int(id) * width * 2
                let out = target + offset * width
                for column in 0..<width {
                    let raw = UInt16(littleEndian: row.loadUnaligned(fromByteOffset: column * 2, as: UInt16.self))
                    out[column] = Float(bitPattern: UInt32(raw) << 16)
                }
            }
        }
    }
}

/// The host-side FP32 parts of the tower: token table, the per-layer input RMSNorm weights, the final norm and
/// the text projection.
struct MistralAssets: Sendable {
    let table: MistralTokenTable
    let inputNorms: [[Float]]
    let finalNorm: [Float]
    /// projection × hidden, row-major.
    let projection: [Float]

    init(table: MistralTokenTable, inputNorms: [[Float]], finalNorm: [Float], projection: [Float]) throws(RuntimeError) {
        let width = MistralContract.hidden
        guard inputNorms.count == MistralContract.layers, inputNorms.allSatisfy({ $0.count == width }),
              finalNorm.count == width, projection.count == MistralContract.projection * width,
              inputNorms.joined().allSatisfy(\.isFinite), finalNorm.allSatisfy(\.isFinite), projection.allSatisfy(\.isFinite)
        else { throw .model("invalid mistral-multimodal-embed host weights") }
        self.table = table
        self.inputNorms = inputNorms
        self.finalNorm = finalNorm
        self.projection = projection
    }

    static func load(from directory: URL) throws -> Self {
        func floats(_ name: String, count: Int) throws -> [Float] {
            let data = try SmallFile.read(directory.appendingPathComponent(name), limit: count * 4)
            guard data.count == count * 4 else { throw RuntimeError.model("invalid \(name) size \(data.count)") }
            return data.withUnsafeBytes { bytes in
                (0..<count).map { Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
            }
        }
        let width = MistralContract.hidden
        let norms = try floats(MistralContract.inputNorms, count: MistralContract.layers * width)
        return try Self(table: MistralTokenTable(contentsOf: directory.appendingPathComponent(MistralContract.tokenTable)),
                        inputNorms: (0..<MistralContract.layers).map { Array(norms[($0 * width)..<(($0 + 1) * width)]) },
                        finalNorm: floats(MistralContract.finalNorm, count: width),
                        projection: floats(MistralContract.projectionWeights, count: MistralContract.projection * width))
    }

    /// RMSNorm of `rows` rows of the residual times `weight`, in FP32.
    static func normalize(_ input: UnsafePointer<Float>, rows: Int, weight: UnsafePointer<Float>,
                          into output: UnsafeMutablePointer<Float>)
    {
        let width = MistralContract.hidden
        let count = vDSP_Length(width)
        for row in 0..<rows {
            let x = input + row * width
            let out = output + row * width
            var sum: Float = 0
            vDSP_svesq(x, 1, &sum, count)
            var inverse = 1 / (sum / Float(width) + MistralContract.epsilon).squareRoot()
            vDSP_vsmul(x, 1, &inverse, out, 1, count)
            vDSP_vmul(out, 1, weight, 1, out, 1, count)
        }
    }

    /// The final RMSNorm, the text projection and L2 normalization of the hidden state at the EOS row.
    func embedding(_ hidden: UnsafePointer<Float>) throws(RuntimeError) -> [Float] {
        let width = MistralContract.hidden
        var normalized = [Float](repeating: 0, count: width)
        var projected = [Float](repeating: 0, count: MistralContract.projection)
        finalNorm.withUnsafeBufferPointer { norm in
            normalized.withUnsafeMutableBufferPointer { out in
                Self.normalize(hidden, rows: 1, weight: norm.baseAddress!, into: out.baseAddress!)
            }
        }
        projection.withUnsafeBufferPointer { weights in
            vDSP_mmul(weights.baseAddress!, 1, normalized, 1, &projected, 1,
                      vDSP_Length(MistralContract.projection), 1, vDSP_Length(width))
        }
        guard projected.allSatisfy(\.isFinite) else { throw .model("nonfinite mistral-multimodal-embed embedding") }
        return Vectors.l2Normalized(projected)
    }
}

/// Rotary tables in the source model's float32 convention: Float32 inverse frequencies and Float32 phases
/// (position × frequency rounded to Float32), then the cosine and sine of that phase. The q/k rows of each head are
/// reordered to [even | odd] by the converter, so pairs are (i, i + 64).
struct MistralRotary: Sendable {
    static let frequencies = MistralContract.headWidth / 2
    static let inverse: [Float] = (0..<frequencies).map {
        1 / powf(1_000_000, Float(2 * $0) / Float(MistralContract.headWidth))
    }
    let cosine: [Float]
    let sine: [Float]

    init(rows: Int) {
        let width = Self.frequencies
        var phase = [Double](repeating: 0, count: rows * width)
        for row in 0..<rows {
            let position = Float(row)
            for frequency in 0..<width {
                phase[row * width + frequency] = Double(position * Self.inverse[frequency])
            }
        }
        var count = Int32(phase.count)
        var sin = [Double](repeating: 0, count: phase.count)
        var cos = sin
        vvsincos(&sin, &cos, phase, &count)
        sine = sin.map(Float.init)
        cosine = cos.map(Float.init)
    }
}

/// The greedy cover of key blocks 0..<blocks by windows, largest first.
enum MistralWindowPlan {
    struct Window: Equatable {
        let start: Int
        let blocks: Int
    }

    static func cover(blocks: Int, sizes: [Int]) -> [Window] {
        let sizes = sizes.sorted(by: >)
        precondition(sizes.last == 1, "a one-block window must be available")
        var windows: [Window] = []
        var start = 0
        while start < blocks {
            let size = sizes.first { start + $0 <= blocks }!
            windows.append(Window(start: start, blocks: size))
            start += size
        }
        return windows
    }

    /// Key positions relative to the query tile: -1 for keys before the tile, the row within the tile on the
    /// diagonal block, and `tileRows` (never visible) for keys at or past `length`. Every value is exact in FP16.
    static func keyPositions(window: Window, tile: Int, length: Int, into target: UnsafeMutablePointer<Float16>) {
        let rows = MistralContract.tileRows
        let tileStart = tile * rows
        for index in 0..<(window.blocks * rows) {
            let column = window.start * rows + index
            let relative = column >= length ? rows : min(max(column - tileStart, -1), rows)
            target[index] = Float16(relative)
        }
    }
}

/// Merges window results of one query tile with the log-sum-exp rule in FP32. Each window reports its output
/// normalized within the window, the row peak score and mass = sum(exp(score - peak)).
struct MistralAttentionMerge {
    let heads: Int
    let rows: Int
    let width: Int
    /// heads × rows × width, head-major.
    private(set) var output: [Float]
    /// heads × rows: log-sum-exp of every score merged so far.
    private(set) var logMass: [Float]
    private(set) var windows = 0
    private var part: [Float]
    private var top: [Float]
    private var first: [Float]
    private var second: [Float]

    init(heads: Int, rows: Int, width: Int) {
        self.heads = heads
        self.rows = rows
        self.width = width
        output = [Float](repeating: 0, count: heads * rows * width)
        logMass = [Float](repeating: -.infinity, count: heads * rows)
        part = logMass
        top = logMass
        first = logMass
        second = logMass
    }

    mutating func reset() {
        windows = 0
    }

    /// `out` is heads × rows × width; `peak` and `mass` are heads × rows.
    mutating func merge(out: UnsafePointer<Float>, peak: UnsafePointer<Float>, mass: UnsafePointer<Float>) {
        let count = heads * rows
        let n = vDSP_Length(count)
        var length = Int32(count)
        part.withUnsafeMutableBufferPointer { part in
            vvlogf(part.baseAddress!, mass, &length)
            vDSP_vadd(part.baseAddress!, 1, peak, 1, part.baseAddress!, 1, n)
        }
        defer { windows += 1 }
        if windows == 0 {
            output.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: out, count: count * width) }
            logMass = part
            return
        }
        // top = max(lse, part); a = exp(lse - top); b = exp(part - top).
        vDSP_vmax(logMass, 1, part, 1, &top, 1, n)
        vDSP_vsub(top, 1, logMass, 1, &first, 1, n)
        vDSP_vsub(top, 1, part, 1, &second, 1, n)
        vvexpf(&first, first, &length)
        vvexpf(&second, second, &length)
        // lse = top + log(a + b); α = a / (a + b), β = b / (a + b).
        var sum = [Float](repeating: 0, count: count)
        vDSP_vadd(first, 1, second, 1, &sum, 1, n)
        vDSP_vdiv(sum, 1, first, 1, &first, 1, n)
        vDSP_vdiv(sum, 1, second, 1, &second, 1, n)
        vvlogf(&sum, sum, &length)
        vDSP_vadd(top, 1, sum, 1, &logMass, 1, n)
        let columns = vDSP_Length(width)
        output.withUnsafeMutableBufferPointer { acc in
            for row in 0..<count {
                let target = acc.baseAddress! + row * width
                var alpha = first[row]
                var beta = second[row]
                vDSP_vsmsma(target, 1, &alpha, out + row * width, 1, &beta, target, 1, columns)
            }
        }
    }
}

enum MistralDecomposition {
    static let tileRows = MistralContract.tileRows
    static let hidden = MistralContract.hidden
    static let heads = MistralContract.heads
    static let headWidth = MistralContract.headWidth
    static let layers = MistralContract.layers
    private static let blockElements = heads * tileRows * headWidth
    /// The converter folds 1/sqrt(head width) into the q projection.
    private static let queryScale: Float = 1

    struct Profile: Sendable {
        let vector: [Float]
        let layers: [PPLXLayerTiming]
        let windowCalls: Int
        let preparationSeconds: Double
    }

    /// Storage for one admitted long request, reused across layers. Each window output slot has one writer (its
    /// prediction) and is read by the merge only after that prediction completes.
    private final class Workspace: @unchecked Sendable {
        let rows: Int
        let tiles: Int
        let rotary: MistralRotary
        let residual: UnsafeMutablePointer<Float>
        let keys: UnsafeMutablePointer<Float16>
        let values: UnsafeMutablePointer<Float16>
        let normalized: MLMultiArray
        let preQ: MLMultiArray
        let preK: MLMultiArray
        let preV: MLMultiArray
        let query: MLMultiArray
        let queryPositions: MLMultiArray
        var keyPositions: [Int: [MLMultiArray]] = [:]
        let windowOut: [MLMultiArray]
        let windowPeak: [MLMultiArray]
        let windowMass: [MLMultiArray]
        let postInput: MLMultiArray
        let postAttention: MLMultiArray
        let postA: MLMultiArray
        let postD: MLMultiArray
        var rowsScratch: [Float]
        var secondScratch: [Float]
        var headScratch: [Float]
        var rotaryScratch: [Float]
        var peakScratch: [Float]
        var massScratch: [Float]
        var merge: MistralAttentionMerge

        init(ids: ArraySlice<Int32>, table: MistralTokenTable, windowSizes: [Int]) throws {
            rows = ids.count
            tiles = (rows + tileRows - 1) / tileRows
            rotary = MistralRotary(rows: rows)
            residual = .allocate(capacity: rows * hidden)
            keys = .allocate(capacity: tiles * blockElements)
            values = .allocate(capacity: tiles * blockElements)
            keys.initialize(repeating: 0, count: tiles * blockElements)
            values.initialize(repeating: 0, count: tiles * blockElements)
            do {
                try table.gatherFloat(ids, into: residual)
                let hiddenShape = [1, tileRows, hidden]
                let headShape = [1, heads, tileRows, headWidth]
                let rowShape = [1, heads, tileRows, 1]
                normalized = try PPLXTensor.half(hiddenShape, zero: true)
                preQ = try PPLXTensor.half(hiddenShape)
                preK = try PPLXTensor.half(hiddenShape)
                preV = try PPLXTensor.half(hiddenShape)
                query = try PPLXTensor.half(headShape, zero: true)
                queryPositions = try PPLXTensor.half([1, 1, tileRows, 1])
                let positions = PPLXHostMath.halfPointer(queryPositions)
                for row in 0..<tileRows { positions[row] = Float16(row) }
                for blocks in windowSizes {
                    keyPositions[blocks] = try (0..<2).map { _ in try PPLXTensor.half([1, 1, 1, blocks * tileRows]) }
                }
                windowOut = try (0..<2).map { _ in try PPLXTensor.half(headShape) }
                windowPeak = try (0..<2).map { _ in try PPLXTensor.half(rowShape) }
                windowMass = try (0..<2).map { _ in try PPLXTensor.half(rowShape) }
                postInput = try PPLXTensor.half(hiddenShape, zero: true)
                postAttention = try PPLXTensor.half(hiddenShape, zero: true)
                postA = try PPLXTensor.half(hiddenShape)
                postD = try PPLXTensor.half(hiddenShape)
            } catch {
                residual.deallocate()
                keys.deallocate()
                values.deallocate()
                throw error
            }
            rowsScratch = [Float](repeating: 0, count: tileRows * hidden)
            secondScratch = [Float](repeating: 0, count: tileRows * hidden)
            headScratch = [Float](repeating: 0, count: tileRows * headWidth)
            rotaryScratch = [Float](repeating: 0, count: 6 * tileRows * MistralRotary.frequencies)
            peakScratch = [Float](repeating: 0, count: heads * tileRows)
            massScratch = [Float](repeating: 0, count: heads * tileRows)
            merge = MistralAttentionMerge(heads: heads, rows: tileRows, width: headWidth)
        }

        deinit {
            residual.deallocate()
            keys.deallocate()
            values.deallocate()
        }

        func rowCount(_ tile: Int) -> Int { min(MistralDecomposition.tileRows, rows - tile * MistralDecomposition.tileRows) }

        /// Normalized rows of the tile (FP32 RMSNorm × weight), narrowed to FP16; padding rows stay zero.
        func prepareNormalized(tile: Int, weight: [Float]) throws {
            let count = rowCount(tile)
            try rowsScratch.withUnsafeMutableBufferPointer { scratch in
                weight.withUnsafeBufferPointer { w in
                    MistralAssets.normalize(residual + tile * tileRows * hidden, rows: count, weight: w.baseAddress!,
                                            into: scratch.baseAddress!)
                }
                try PPLXHostMath.toHalf(scratch.baseAddress!, PPLXHostMath.halfPointer(normalized), count: count * hidden)
            }
            zeroTail(normalized, rows: count)
        }

        private func zeroTail(_ array: MLMultiArray, rows: Int) {
            if rows < tileRows {
                (PPLXHostMath.halfPointer(array) + rows * hidden).update(repeating: 0, count: (tileRows - rows) * hidden)
            }
        }

        /// Rotates q into the query tensor and k into the key store, and copies v into the value store.
        func collect(_ output: MLFeatureProvider, tile: Int) throws {
            let count = rowCount(tile)
            let start = tile * tileRows
            let block = tile * blockElements
            for (name, destination, scale) in [("q", PPLXHostMath.halfPointer(query), queryScale), ("k", keys + block, Float(1))] {
                let array = try PPLXTensor.output(output, name)
                try PPLXHostMath.withHalfOutput(array, shape: [1, tileRows, hidden]) { values, strides in
                    try rowsScratch.withUnsafeMutableBufferPointer {
                        try PPLXHostMath.toFloat(values, $0.baseAddress!, rows: count, columns: hidden, inputStride: strides[1])
                    }
                }
                try rotate(rows: count, start: start, scale: scale, destination: destination)
            }
            if count < tileRows {
                let q = PPLXHostMath.halfPointer(query)
                for head in 0..<heads {
                    (q + (head * tileRows + count) * headWidth).update(repeating: 0, count: (tileRows - count) * headWidth)
                }
            }
            let v = try PPLXTensor.output(output, "v")
            try PPLXHostMath.withHalfOutput(v, shape: [1, tileRows, hidden]) { input, strides in
                for head in 0..<heads {
                    try PPLXHostMath.copyHalf(input + head * headWidth, values + block + head * tileRows * headWidth,
                                              rows: count, columns: headWidth, inputStride: strides[1], outputStride: headWidth)
                }
            }
        }

        /// rowsScratch holds `rows` × hidden projections; writes rotated heads to destination[head][row][dim].
        private func rotate(rows: Int, start: Int, scale: Float, destination: UnsafeMutablePointer<Float16>) throws {
            let half = MistralRotary.frequencies
            let elements = rows * half
            let n = vDSP_Length(elements)
            let columns = vDSP_Length(half)
            let height = vDSP_Length(rows)
            let inputStride = vDSP_Length(hidden)
            var multiplier = scale
            try rotary.cosine.withUnsafeBufferPointer { cosine in
                try rotary.sine.withUnsafeBufferPointer { sine in
                    let c = cosine.baseAddress! + start * half
                    let s = sine.baseAddress! + start * half
                    try rowsScratch.withUnsafeBufferPointer { input in
                        try rotaryScratch.withUnsafeMutableBufferPointer { scratch in
                            let a = scratch.baseAddress!
                            let b = a + elements
                            let ac = b + elements
                            let bc = ac + elements
                            let bs = bc + elements
                            let sa = bs + elements
                            try headScratch.withUnsafeMutableBufferPointer { head in
                                for index in 0..<heads {
                                    let from = input.baseAddress! + index * headWidth
                                    vDSP_mmov(from, a, columns, height, inputStride, columns)
                                    vDSP_mmov(from + half, b, columns, height, inputStride, columns)
                                    vDSP_vmul(a, 1, c, 1, ac, 1, n)
                                    vDSP_vmul(b, 1, c, 1, bc, 1, n)
                                    vDSP_vmul(b, 1, s, 1, bs, 1, n)
                                    vDSP_vmul(a, 1, s, 1, sa, 1, n)
                                    vDSP_vsub(bs, 1, ac, 1, a, 1, n)
                                    vDSP_vadd(sa, 1, bc, 1, b, 1, n)
                                    if scale != 1 {
                                        vDSP_vsmul(a, 1, &multiplier, a, 1, n)
                                        vDSP_vsmul(b, 1, &multiplier, b, 1, n)
                                    }
                                    let rotated = head.baseAddress!
                                    vDSP_mmov(a, rotated, columns, height, columns, vDSP_Length(headWidth))
                                    vDSP_mmov(b, rotated + half, columns, height, columns, vDSP_Length(headWidth))
                                    try PPLXHostMath.toHalf(rotated, destination + index * tileRows * headWidth,
                                                            count: rows * headWidth)
                                }
                            }
                        }
                    }
                }
            }
        }

        func keyView(_ storage: UnsafeMutablePointer<Float16>, window: MistralWindowPlan.Window) throws -> MLMultiArray {
            let shape = [window.blocks, heads, tileRows, headWidth]
            let strides = [blockElements, tileRows * headWidth, headWidth, 1]
            do {
                return try MLMultiArray(dataPointer: storage + window.start * blockElements,
                                        shape: shape.map(NSNumber.init(value:)), dataType: .float16,
                                        strides: strides.map(NSNumber.init(value:)), deallocator: nil)
            } catch {
                throw RuntimeError.model("cannot wrap mistral key window \(shape): \(error.localizedDescription)")
            }
        }

        func mergeWindow(_ output: MLFeatureProvider, rows count: Int) throws {
            let out = try PPLXTensor.output(output, "out")
            let peak = try PPLXTensor.output(output, "peak")
            let mass = try PPLXTensor.output(output, "mass")
            // The merge reads heads × tileRows rows; only the first `count` rows of each head are valid.
            try PPLXHostMath.withHalfOutput(out, shape: [1, heads, tileRows, headWidth]) { input, strides in
                try secondScratch.withUnsafeMutableBufferPointer { scratch in
                    for head in 0..<heads {
                        try PPLXHostMath.toFloat(input + head * strides[1], scratch.baseAddress! + head * tileRows * headWidth,
                                                 rows: count, columns: headWidth, inputStride: strides[2])
                    }
                }
            }
            for (array, isPeak) in [(peak, true), (mass, false)] {
                try PPLXHostMath.withHalfOutput(array, shape: [1, heads, tileRows, 1]) { input, strides in
                    func convert(_ target: inout UnsafeMutableBufferPointer<Float>) throws {
                        for head in 0..<heads {
                            try PPLXHostMath.toFloat(input + head * strides[1], target.baseAddress! + head * tileRows,
                                                     rows: count, columns: 1, inputStride: strides[2])
                        }
                    }
                    if isPeak { try peakScratch.withUnsafeMutableBufferPointer(convert) }
                    else { try massScratch.withUnsafeMutableBufferPointer(convert) }
                }
            }
            secondScratch.withUnsafeBufferPointer { out in
                peakScratch.withUnsafeBufferPointer { peak in
                    massScratch.withUnsafeBufferPointer { mass in
                        merge.merge(out: out.baseAddress!, peak: peak.baseAddress!, mass: mass.baseAddress!)
                    }
                }
            }
        }

        /// The merged attention, row-major [row][head × width], and the residual rows as FP16 post inputs.
        func preparePost(tile: Int) throws {
            let count = rowCount(tile)
            try rowsScratch.withUnsafeMutableBufferPointer { scratch in
                merge.output.withUnsafeBufferPointer { merged in
                    for head in 0..<heads {
                        vDSP_mmov(merged.baseAddress! + head * tileRows * headWidth, scratch.baseAddress! + head * headWidth,
                                  vDSP_Length(headWidth), vDSP_Length(count), vDSP_Length(headWidth), vDSP_Length(hidden))
                    }
                }
                try PPLXHostMath.toHalf(scratch.baseAddress!, PPLXHostMath.halfPointer(postAttention), count: count * hidden)
            }
            try PPLXHostMath.toHalf(residual + tile * tileRows * hidden, PPLXHostMath.halfPointer(postInput), count: count * hidden)
            zeroTail(postAttention, rows: count)
            zeroTail(postInput, rows: count)
        }

        func update(_ output: MLFeatureProvider, tile: Int) throws {
            let count = rowCount(tile)
            let a = try PPLXTensor.output(output, "a")
            let d = try PPLXTensor.output(output, "d")
            let n = vDSP_Length(count * hidden)
            try rowsScratch.withUnsafeMutableBufferPointer { first in
                try secondScratch.withUnsafeMutableBufferPointer { second in
                    try PPLXHostMath.withHalfOutput(a, shape: [1, tileRows, hidden]) { values, strides in
                        try PPLXHostMath.toFloat(values, first.baseAddress!, rows: count, columns: hidden, inputStride: strides[1])
                    }
                    try PPLXHostMath.withHalfOutput(d, shape: [1, tileRows, hidden]) { values, strides in
                        try PPLXHostMath.toFloat(values, second.baseAddress!, rows: count, columns: hidden, inputStride: strides[1])
                    }
                    let out = residual + tile * tileRows * hidden
                    vDSP_vadd(first.baseAddress!, 1, second.baseAddress!, 1, first.baseAddress!, 1, n)
                    vDSP_vadd(first.baseAddress!, 1, out, 1, out, 1, n)
                }
            }
        }
    }

    /// Embeds one text through the first EOS with per-tile projections and key-window attention.
    /// `windowSizes` are the loaded window functions in key blocks and must include 1.
    static func run(_ ids: [Int32], runner: any PPLXPredicting, assets: MistralAssets, windowSizes: [Int])
        async throws -> Profile
    {
        guard let eos = ids.firstIndex(of: MistralContract.eos) else {
            throw RuntimeError.unsupported("mistral-multimodal-embed input must contain the </s> token")
        }
        guard windowSizes.contains(1) else { throw RuntimeError.model("no one-block mistral window function") }
        try Task.checkCancellation()
        let start = ContinuousClock.now
        let workspace = try Workspace(ids: ids[...eos], table: assets.table, windowSizes: windowSizes)
        let preparation = PPLXLayerTiming.seconds(start.duration(to: .now))
        let length = workspace.rows
        var timings: [PPLXLayerTiming] = []
        var windowCalls = 0

        for layer in 0..<layers {
            let layerStart = ContinuousClock.now
            var timing = PPLXLayerTiming()
            let last = layer == layers - 1
            for tile in 0..<workspace.tiles {
                try Task.checkCancellation()
                try workspace.prepareNormalized(tile: tile, weight: assets.inputNorms[layer])
                let preStart = ContinuousClock.now
                let projections = try await runner.predict("pre\(layer)", inputs: ["h": workspace.normalized],
                                                           outputs: ["q": workspace.preQ, "k": workspace.preK, "v": workspace.preV])
                timing.pre += PPLXLayerTiming.seconds(preStart.duration(to: .now))
                try workspace.collect(projections, tile: tile)
                // The last layer only needs keys and values before the EOS tile, and that tile's attention.
                if last && tile < workspace.tiles - 1 { continue }

                let rows = workspace.rowCount(tile)
                let plan = MistralWindowPlan.cover(blocks: tile + 1, sizes: windowSizes)
                workspace.merge.reset()
                func launch(_ index: Int) throws -> Task<MLFeatureProvider, any Error> {
                    let window = plan[index]
                    let slot = index % 2
                    let positions = workspace.keyPositions[window.blocks]![slot]
                    MistralWindowPlan.keyPositions(window: window, tile: tile, length: length,
                                                   into: PPLXHostMath.halfPointer(positions))
                    let inputs = try ["q": workspace.query, "k": workspace.keyView(workspace.keys, window: window),
                                      "v": workspace.keyView(workspace.values, window: window),
                                      "qpos": workspace.queryPositions, "kpos": positions]
                    let outputs = ["out": workspace.windowOut[slot], "peak": workspace.windowPeak[slot],
                                   "mass": workspace.windowMass[slot]]
                    let name = MistralContract.windowFunction(blocks: window.blocks)
                    return Task { try await runner.predict(name, inputs: inputs, outputs: outputs) }
                }
                let attentionStart = ContinuousClock.now
                var pending: Task<MLFeatureProvider, any Error>? = try launch(0)
                do {
                    for index in plan.indices {
                        let result = try await pending!.value
                        pending = index + 1 < plan.count ? try launch(index + 1) : nil
                        try workspace.mergeWindow(result, rows: rows)
                    }
                } catch {
                    pending?.cancel()
                    _ = try? await pending?.value
                    throw error
                }
                windowCalls += plan.count
                timing.attention += PPLXLayerTiming.seconds(attentionStart.duration(to: .now))

                try workspace.preparePost(tile: tile)
                let postStart = ContinuousClock.now
                let deltas = try await runner.predict("post\(layer)",
                                                      inputs: ["xs": workspace.postInput, "o": workspace.postAttention],
                                                      outputs: ["a": workspace.postA, "d": workspace.postD])
                timing.post += PPLXLayerTiming.seconds(postStart.duration(to: .now))
                try workspace.update(deltas, tile: tile)
            }
            let wall = PPLXLayerTiming.seconds(layerStart.duration(to: .now))
            timing.host = max(0, wall - timing.pre - timing.attention - timing.post)
            timings.append(timing)
        }
        let vector = try assets.embedding(workspace.residual + (length - 1) * hidden)
        return Profile(vector: vector, layers: timings, windowCalls: windowCalls, preparationSeconds: preparation)
    }
}

/// Texts (each through its first EOS) packed into one whole-tower embed_S call. Each text gets its own causal
/// block of the bias and its own rotary angles from position 0, as when it runs alone.
/// The inputs and output of one embed_S call. Reused from call to call: Core ML maps a buffer for the Neural Engine on
/// its first use, which cost 0.05-1.7 s per call when every call allocated new ones (MistralHardwareTests, M4).
final class MistralPackedBuffers: @unchecked Sendable {
    let length: Int
    let embeddings, normalized, bias, cosine, sine, pool, pooled: MLMultiArray

    init(length: Int) throws(RuntimeError) {
        let slots = MistralContract.slots(forLength: length), width = MistralContract.hidden
        let half = MistralRotary.frequencies
        self.length = length
        embeddings = try PPLXTensor.half([1, length, width])
        normalized = try PPLXTensor.half([1, length, width])
        bias = try PPLXTensor.half([1, 1, length, length])
        cosine = try PPLXTensor.half([length, half])
        sine = try PPLXTensor.half([length, half])
        pool = try PPLXTensor.half([slots, length])
        pooled = try PPLXTensor.contiguous([slots, width], dtype: .float32)
    }

    /// Every input zero (the bias is rewritten whole by each call).
    func clear() {
        for array in [embeddings, normalized, cosine, sine, pool] {
            array.withUnsafeMutableBytes { raw, _ in _ = raw.initializeMemory(as: UInt8.self, repeating: 0) }
        }
    }
}

/// Idle buffers by length, at most `maxIdle` of each; a call takes one (or makes one) and gives it back.
final class MistralPackedPool: @unchecked Sendable {
    private let lock = NSLock()
    private var idle: [Int: [MistralPackedBuffers]] = [:]
    let maxIdle: Int

    init(maxIdle: Int = 2) { self.maxIdle = maxIdle }

    func take(length: Int) throws(RuntimeError) -> MistralPackedBuffers {
        if let buffers = lock.withLock({ idle[length]?.popLast() }) { return buffers }
        return try MistralPackedBuffers(length: length)
    }

    func give(_ buffers: MistralPackedBuffers) {
        lock.withLock {
            if idle[buffers.length, default: []].count < maxIdle { idle[buffers.length, default: []].append(buffers) }
        }
    }
}

enum MistralPacked {
    static let masked: Float16 = -30_000

    static func embed(_ sequences: [ArraySlice<Int32>], length: Int, runner: any PPLXPredicting, assets: MistralAssets,
                      rotary: MistralRotary, buffers reuse: MistralPackedPool? = nil) async throws -> [[Float]]
    {
        let slots = MistralContract.slots(forLength: length)
        let width = MistralContract.hidden
        let half = MistralRotary.frequencies
        guard MistralContract.packedLengths.contains(length), !sequences.isEmpty, sequences.count <= slots,
              sequences.allSatisfy({ !$0.isEmpty && $0.last == MistralContract.eos }),
              sequences.reduce(0, { $0 + $1.count }) <= length, rotary.cosine.count >= length * half
        else { throw RuntimeError.model("mistral packing needs 1...\(slots) texts ending in </s> within \(length) rows") }
        try Task.checkCancellation()
        let buffers = try reuse?.take(length: length) ?? MistralPackedBuffers(length: length)
        buffers.clear()
        defer { reuse?.give(buffers) }
        let embeddings = buffers.embeddings, normalized = buffers.normalized, bias = buffers.bias
        let cosine = buffers.cosine, sine = buffers.sine, pool = buffers.pool
        var ranges: [Range<Int>] = []
        var used = 0
        let capacity = sequences.map(\.count).max()! * width
        var floats = [Float](repeating: 0, count: capacity)
        var norms = floats
        for sequence in sequences {
            let rows = sequence.count
            try floats.withUnsafeMutableBufferPointer { buffer in
                try norms.withUnsafeMutableBufferPointer { normalizedRows in
                    try assets.table.gatherFloat(sequence, into: buffer.baseAddress!)
                    try PPLXHostMath.toHalf(buffer.baseAddress!, PPLXHostMath.halfPointer(embeddings) + used * width, count: rows * width)
                    // The first layer's input norm in FP32, as on the tiled path.
                    assets.inputNorms[0].withUnsafeBufferPointer { weight in
                        MistralAssets.normalize(buffer.baseAddress!, rows: rows, weight: weight.baseAddress!,
                                                into: normalizedRows.baseAddress!)
                    }
                    try PPLXHostMath.toHalf(normalizedRows.baseAddress!, PPLXHostMath.halfPointer(normalized) + used * width,
                                            count: rows * width)
                }
            }
            try rotary.cosine.withUnsafeBufferPointer {
                try PPLXHostMath.toHalf($0.baseAddress!, PPLXHostMath.halfPointer(cosine) + used * half, count: rows * half)
            }
            try rotary.sine.withUnsafeBufferPointer {
                try PPLXHostMath.toHalf($0.baseAddress!, PPLXHostMath.halfPointer(sine) + used * half, count: rows * half)
            }
            ranges.append(used..<(used + rows))
            used += rows
        }
        let mask = PPLXHostMath.halfPointer(bias)
        mask.update(repeating: masked, count: length * length)
        for range in ranges {
            for row in range {
                (mask + row * length + range.lowerBound).update(repeating: 0, count: row - range.lowerBound + 1)
            }
        }
        for row in used..<length { mask[row * length + row] = 0 }
        let selection = PPLXHostMath.halfPointer(pool)
        for (slot, range) in ranges.enumerated() { selection[slot * length + range.upperBound - 1] = 1 }

        let pooled = buffers.pooled
        let output = try await runner.predict("embed_\(length)", inputs: [
            "inputs_embeds": embeddings, "h0": normalized, "bias": bias, "cos": cosine, "sin": sine, "pool": pool,
        ], outputs: ["pooled": pooled])
        try Task.checkCancellation()
        let result = try PPLXTensor.output(output, "pooled")
        let strides = result.strides.map(\.intValue)
        guard result.dataType == .float32, result.shape.map(\.intValue) == [slots, width], strides.count == 2,
              strides[1] == 1, strides[0] >= width
        else { throw RuntimeError.model("mistral pooled output must be fp32 [\(slots), \(width)] with contiguous rows") }
        return try result.withUnsafeBufferPointer(ofType: Float.self) { buffer in
            guard buffer.count >= (ranges.count - 1) * strides[0] + width else {
                throw RuntimeError.model("mistral pooled output storage is too short")
            }
            return try ranges.indices.map { try assets.embedding(buffer.baseAddress! + $0 * strides[0]) }
        }
    }
}
