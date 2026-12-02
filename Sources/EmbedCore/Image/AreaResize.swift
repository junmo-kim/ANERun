// OpenCV's cv::resize(src, dst, (w, h), interpolation=INTER_AREA) for a float32 image with 3 interleaved channels,
// the resize of Mistral's keep_ratio transform (image_transforms._cv2_resize on the [0, 1] float tensor).
// Ported from modules/imgproc/src/resize.cpp (opencv-python-headless 5.1.0, arm64), including where its NEON
// kernels and the compiler fuse a multiply-add, so the result is bit-exact on that build:
//   same size            plain copy
//   both scales >= 1     integer scales (|scale - round(scale)| < DBL_EPSILON on both axes): block mean
//                        (resizeAreaFast_, sum of the block in groups of four, times 1/area); otherwise
//                        exact area weights (computeResizeAreaTab + ResizeArea_Invoker)
//   any scale < 1        INTER_LINEAR's separable kernel with "area" coefficients (resizeGeneric_ with
//                        HResizeLinear / VResizeLinear; the area_mode branch of hal::resize)
// The scales are computed as OpenCV does: inv_scale = dsize / ssize, scale = 1 / inv_scale, in double.
import Foundation

/// Float pixel values read by the resize kernels.
protocol AreaSource {
    subscript(_ index: Int) -> Float { get }
}

struct FloatPixels: AreaSource {
    let values: UnsafeBufferPointer<Float>
    subscript(_ index: Int) -> Float { values[index] }
}

/// uint8 pixels read as `Float(v) / 255` (torch's `uint8.float().div(255)`), through a table.
struct BytePixels: AreaSource {
    let bytes: UnsafeBufferPointer<UInt8>
    let table: UnsafeBufferPointer<Float>
    subscript(_ index: Int) -> Float { table[Int(bytes[index])] }
}

public enum AreaResize {
    static let channels = 3
    /// `Float(v) / 255` for every byte value.
    static let unitTable: [Float] = (0..<256).map { Float($0) / 255 }

    /// `src` is `height` rows of `width` RGB float pixels; returns `toHeight` rows of `toWidth` pixels.
    public static func resize(_ src: [Float], width: Int, height: Int, toWidth: Int, toHeight: Int) -> [Float] {
        precondition(src.count == width * height * channels)
        if width == toWidth && height == toHeight { return src }
        return src.withUnsafeBufferPointer {
            run(FloatPixels(values: $0), width: width, height: height, toWidth: toWidth, toHeight: toHeight)
        }
    }

    /// The same on uint8 RGB pixels converted to [0, 1] floats as they are read (no full-size float copy).
    public static func resize(bytes src: [UInt8], width: Int, height: Int, toWidth: Int, toHeight: Int) -> [Float] {
        precondition(src.count == width * height * channels)
        return src.withUnsafeBufferPointer { bytes in
            unitTable.withUnsafeBufferPointer { table in
                let pixels = BytePixels(bytes: bytes, table: table)
                if width == toWidth && height == toHeight { return (0..<bytes.count).map { pixels[$0] } }
                return run(pixels, width: width, height: height, toWidth: toWidth, toHeight: toHeight)
            }
        }
    }

    static func run<S: AreaSource>(_ s: S, width: Int, height: Int, toWidth: Int, toHeight: Int) -> [Float] {
        precondition(width > 0 && height > 0 && toWidth > 0 && toHeight > 0)
        let invScaleX = Double(toWidth) / Double(width), invScaleY = Double(toHeight) / Double(height)
        let scaleX = 1 / invScaleX, scaleY = 1 / invScaleY
        let iscaleX = Int(scaleX.rounded(.toNearestOrEven)), iscaleY = Int(scaleY.rounded(.toNearestOrEven))
        let fast = abs(scaleX - Double(iscaleX)) < Double.ulpOfOne && abs(scaleY - Double(iscaleY)) < Double.ulpOfOne
        if scaleX >= 1 && scaleY >= 1 {
            if fast {
                return blockMean(s, width: width, toWidth: toWidth, toHeight: toHeight, sx: iscaleX, sy: iscaleY)
            }
            return area(s, width: width, height: height, toWidth: toWidth, toHeight: toHeight,
                        scaleX: scaleX, scaleY: scaleY)
        }
        return linear(s, width: width, height: height, toWidth: toWidth, toHeight: toHeight,
                      scaleX: scaleX, scaleY: scaleY, invScaleX: invScaleX, invScaleY: invScaleY)
    }

    // MARK: - integer scale (resizeAreaFast_<float, float>; no NEON kernel for 3 channels)

    static func blockMean<S: AreaSource>(_ src: S, width: Int, toWidth: Int, toHeight: Int, sx: Int,
                          sy: Int) -> [Float]
    {
        let cn = channels, area = sx * sy, scale = 1 / Float(area), srcStep = width * cn
        var ofs = [Int]()
        for y in 0..<sy { for x in 0..<sx { ofs.append(y * srcStep + x * cn) } }
        var dst = [Float](repeating: 0, count: toWidth * toHeight * cn)
        for dy in 0..<toHeight {
            let row = dy * sy * srcStep
            for dx in 0..<(toWidth * cn) {
                let base = row + sx * (dx / cn) * cn + dx % cn
                var sum: Float = 0
                var k = 0
                while k <= area - 4 {  // CV_ENABLE_UNROLLED
                    sum += src[base + ofs[k]] + src[base + ofs[k + 1]] + src[base + ofs[k + 2]] + src[base + ofs[k + 3]]
                    k += 4
                }
                while k < area {
                    sum += src[base + ofs[k]]
                    k += 1
                }
                dst[dy * toWidth * cn + dx] = sum * scale
            }
        }
        return dst
    }

    // MARK: - fractional downscale (computeResizeAreaTab + ResizeArea_Invoker<float, float>)

    struct Decimate {
        var si: Int
        var di: Int
        var alpha: Float
    }

    static func areaTable(source: Int, destination: Int, cn: Int, scale: Double) -> [Decimate] {
        var tab = [Decimate]()
        for dx in 0..<destination {
            let fsx1 = Double(dx) * scale
            let fsx2 = fsx1 + scale
            let cellWidth = min(scale, Double(source) - fsx1)
            var sx1 = Int(fsx1.rounded(.up))
            var sx2 = Int(fsx2.rounded(.down))
            sx2 = min(sx2, source - 1)
            sx1 = min(sx1, sx2)
            if Double(sx1) - fsx1 > 1e-3 {
                tab.append(Decimate(si: (sx1 - 1) * cn, di: dx * cn, alpha: Float((Double(sx1) - fsx1) / cellWidth)))
            }
            if sx1 < sx2 {
                for sx in sx1..<sx2 { tab.append(Decimate(si: sx * cn, di: dx * cn, alpha: Float(1.0 / cellWidth))) }
            }
            if fsx2 - Double(sx2) > 1e-3 {
                tab.append(Decimate(si: sx2 * cn, di: dx * cn,
                                    alpha: Float(min(min(fsx2 - Double(sx2), 1), cellWidth) / cellWidth)))
            }
        }
        return tab
    }

    static func area<S: AreaSource>(_ src: S, width: Int, height: Int, toWidth: Int, toHeight: Int,
                     scaleX: Double, scaleY: Double) -> [Float]
    {
        let cn = channels, rowWidth = toWidth * cn, srcStep = width * cn
        let xtab = areaTable(source: width, destination: toWidth, cn: cn, scale: scaleX)
        let ytab = areaTable(source: height, destination: toHeight, cn: 1, scale: scaleY)
        var dst = [Float](repeating: 0, count: rowWidth * toHeight)
        var buf = [Float](repeating: 0, count: rowWidth)
        var sum = [Float](repeating: 0, count: rowWidth)
        // inter_area::muladd: NEON (4 lanes, multiply then add) while dx + 4 < width, then a fused scalar tail
        var vectorEnd = 0
        while vectorEnd + 4 < rowWidth { vectorEnd += 4 }
        var j = 0
        while j < ytab.count {
            let dy = ytab[j].di
            var first = true
            while j < ytab.count && ytab[j].di == dy {
                let beta = ytab[j].alpha
                let row = ytab[j].si * srcStep
                for i in 0..<rowWidth { buf[i] = 0 }
                for entry in xtab {
                    let s = row + entry.si, d = entry.di
                    // WT t0 = buf[dxn] + S[sxn]*alpha (contracted to a fused multiply-add)
                    buf[d] = buf[d].addingProduct(src[s], entry.alpha)
                    buf[d + 1] = buf[d + 1].addingProduct(src[s + 1], entry.alpha)
                    buf[d + 2] = buf[d + 2].addingProduct(src[s + 2], entry.alpha)
                }
                if first {
                    for i in 0..<rowWidth { sum[i] = beta * buf[i] }
                    first = false
                } else {
                    for i in 0..<vectorEnd { sum[i] = sum[i] + beta * buf[i] }
                    for i in vectorEnd..<rowWidth { sum[i] = sum[i].addingProduct(beta, buf[i]) }
                }
                j += 1
            }
            for i in 0..<rowWidth { dst[dy * rowWidth + i] = sum[i] }
        }
        return dst
    }

    // MARK: - upscale on either axis (resizeGeneric_, linear kernel, area-mode coefficients)

    static func linear<S: AreaSource>(_ src: S, width: Int, height: Int, toWidth: Int, toHeight: Int,
                       scaleX: Double, scaleY: Double, invScaleX: Double, invScaleY: Double) -> [Float]
    {
        let cn = channels, rowWidth = toWidth * cn, srcStep = width * cn
        var xofs = [Int](repeating: 0, count: rowWidth)
        var alpha = [Float](repeating: 0, count: rowWidth * 2)
        var xmax = toWidth
        for dx in 0..<toWidth {
            var sx = Int((Double(dx) * scaleX).rounded(.down))
            var fx = Float(Double(dx + 1).addingProduct(-Double(sx + 1), invScaleX))  // contracted to fmsub
            fx = fx <= 0 ? 0 : fx - fx.rounded(.down)
            if sx < 0 { fx = 0; sx = 0 }
            if sx + 1 >= width {
                xmax = min(xmax, dx)
                if sx >= width - 1 { fx = 0; sx = width - 1 }
            }
            for k in 0..<cn {
                xofs[dx * cn + k] = sx * cn + k
                alpha[(dx * cn + k) * 2] = 1 - fx
                alpha[(dx * cn + k) * 2 + 1] = fx
            }
        }
        xmax *= cn
        let simdEnd = xmax & ~3  // HResizeLinearVec_X4: 4 lanes, multiply, multiply, add
        func horizontal(_ sy: Int, into row: inout [Float]) {
            let s = sy * srcStep
            for dx in 0..<xmax {
                let sx = s + xofs[dx], a0 = alpha[dx * 2], a1 = alpha[dx * 2 + 1]
                if dx < simdEnd {
                    row[dx] = src[sx] * a0 + src[sx + cn] * a1
                } else {
                    row[dx] = (src[sx + cn] * a1).addingProduct(src[sx], a0)
                }
            }
            for dx in xmax..<rowWidth { row[dx] = src[s + xofs[dx]] }
        }
        var row0 = [Float](repeating: 0, count: rowWidth), row1 = row0
        var dst = [Float](repeating: 0, count: rowWidth * toHeight)
        for dy in 0..<toHeight {
            let sy = Int((Double(dy) * scaleY).rounded(.down))
            var fy = Float(Double(dy + 1).addingProduct(-Double(sy + 1), invScaleY))
            fy = fy <= 0 ? 0 : fy - fy.rounded(.down)
            let b0 = 1 - fy, b1 = fy
            horizontal(min(max(sy, 0), height - 1), into: &row0)
            horizontal(min(max(sy + 1, 0), height - 1), into: &row1)
            // VResizeLinear: v_muladd(S0, b0, S1 * b1), the scalar tail contracted the same way
            for x in 0..<rowWidth { dst[dy * rowWidth + x] = (row1[x] * b1).addingProduct(row0[x], b0) }
        }
        return dst
    }
}
