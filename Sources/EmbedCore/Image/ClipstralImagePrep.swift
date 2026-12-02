// Image preprocessing of Mistral Multimodal Embed (Clipstral): the publisher's default transform, keep_ratio at
// 448 px with use_cv2_resize (image_processing_mistral_contrastive.py, image_transforms.py at the pinned revision):
//   1. RGB uint8 -> float [0, 1] (`uint8.float().div(255)`, the same as `to_tensor` on a PIL image)
//   2. _KeepRatioResize: scale = size / max(h, w); each side round(side * scale) (Python round, ties to even), at
//      least 1, then rounded UP to a multiple of 28 (patch 14 x merge 2); cv2.resize(INTER_AREA) on the float image
//      (AreaResize, bit-exact with opencv-python 5.1.0)
//   3. Normalize: (x - mean) / std per channel, float32
// Decoding reuses ImagePrep.decode (PIL-exact JPEG, ImageIO otherwise, EXIF orientation applied). Video frames
// take the same transform at 224 px.
import Foundation

/// A normalized image ready for the Clipstral vision tower.
public struct ClipstralPixels: Sendable, Equatable {
    /// Channel-major [3][height][width] (the torch tensor's layout), normalized.
    public let values: [Float]
    public let width: Int
    public let height: Int

    public init(values: [Float], width: Int, height: Int) {
        precondition(values.count == 3 * width * height)
        self.values = values
        self.width = width
        self.height = height
    }

    /// 14 x 14 patches.
    public var patches: Int { (width / ClipstralImagePrep.patch) * (height / ClipstralImagePrep.patch) }
}

public enum ClipstralImagePrep {
    public static let imageSize = 448
    public static let frameSize = 224
    public static let patch = 14
    public static let gridUnit = 28
    public static let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    public static let std: [Float] = [0.26862954, 0.26130258, 0.27577711]

    /// (height, width) after _KeepRatioResize.
    public static func targetSize(height: Int, width: Int, size: Int = imageSize) -> (Int, Int) {
        precondition(height > 0 && width > 0 && size > 0)
        let scale = Double(size) / Double(max(height, width))
        func side(_ n: Int) -> Int {
            let scaled = max(Int((Double(n) * scale).rounded(.toNearestOrEven)), 1)
            return ((scaled - 1) / gridUnit + 1) * gridUnit
        }
        return (side(height), side(width))
    }

    /// Decode (PIL-compatible, EXIF orientation applied) and preprocess an encoded image.
    public static func prepare(_ data: Data, size: Int = imageSize) throws -> ClipstralPixels {
        let (rgb, width, height) = try ImagePrep.decode(data)
        return prepare(rgb: rgb, width: width, height: height, size: size)
    }

    /// Preprocess interleaved RGB uint8 pixels.
    public static func prepare(rgb: [UInt8], width: Int, height: Int, size: Int = imageSize) -> ClipstralPixels {
        let (toHeight, toWidth) = targetSize(height: height, width: width, size: size)
        let resized = AreaResize.resize(bytes: rgb, width: width, height: height, toWidth: toWidth, toHeight: toHeight)
        return normalize(resized, width: toWidth, height: toHeight)
    }

    /// Interleaved [0, 1] RGB floats -> channel-major normalized values.
    static func normalize(_ hwc: [Float], width: Int, height: Int) -> ClipstralPixels {
        let plane = width * height
        var chw = [Float](repeating: 0, count: 3 * plane)
        for c in 0..<3 {
            let m = mean[c], s = std[c]
            for p in 0..<plane { chw[c * plane + p] = (hwc[p * 3 + c] - m) / s }
        }
        return ClipstralPixels(values: chw, width: width, height: height)
    }
}
