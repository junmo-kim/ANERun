/// Fixed facts of the mistral-multimodal-embed text package (the text tower of
/// mistralai/Mistral-Multimodal-Embed-1B, "Clipstral"). tools/convert/clipstral.py builds the same shapes.
public enum MistralContract {
    public static let bos: Int32 = 1
    public static let eos: Int32 = 2
    public static let vocabulary = 131_072
    public static let hidden = 1792
    public static let heads = 14
    public static let headWidth = 128
    public static let layers = 14
    public static let projection = 1024
    public static let epsilon: Float = 1e-5
    /// Query rows of each pre, post and window call, and keys per stored block.
    public static let tileRows = 2048
    /// Key blocks of each window function, largest first in the host's greedy cover.
    public static let windowBlocks = [4, 1]
    /// Row counts of the whole-tower packed functions embed_S.
    public static let packedLengths = [64, 256, 512, 1024, 2048]
    /// Every function is in this multifunction package, so identical weights are stored once.
    public static let textPackage = "MistralText"

    /// Texts per packed call, as for the EmbeddingGemma 2 buckets.
    public static func slots(forLength length: Int) -> Int { max(8, length / 32) }

    /// Warm latency in ms of one full call of each packed function on an M4 (MistralHardwareTests).
    /// Only the ratios matter to the planner.
    public static let packedCosts: [Int: Double] = [64: 20, 256: 48, 512: 100, 1024: 250, 2048: 680]

    static let tokenTable = "embeddings.bf16"
    static let finalNorm = "final_norm.f32"
    static let inputNorms = "input_norms.f32"
    static let projectionWeights = "projection.f32"

    static func windowFunction(blocks: Int) -> String { "attn_Q\(tileRows)_K\(blocks * tileRows)" }

    static var assetSizes: [(String, Int)] {
        [
            (tokenTable, vocabulary * hidden * 2),
            (finalNorm, hidden * 4),
            (inputNorms, layers * hidden * 4),
            (projectionWeights, projection * hidden * 4),
        ]
    }
}
