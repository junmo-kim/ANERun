/// The `vision` section of a mistral-multimodal-embed manifest: ClipstralVision.mlpackage (image and video functions,
/// tools/convert/clipstral_vision.py) with its self-test, installed in the same directory as the text package.
/// Its files are listed in the manifest's `files` like the text package's.
public enum ClipstralVisionContract {
    public static let package = "ClipstralVision"
    public static let selfTestFiles = [ClipstralVisionSelfTest.jsonFile, "vision-selftest.bin"]

    /// Function name -> (inputs, outputs) as name, shape and Core ML dtype ("float16" / "float32").
    static var functions: [String: (inputs: [(String, [Int], String)], outputs: [(String, [Int], String)])] {
        let half = "float16", single = "float32", width = ClipstralVision.dimensions, values = ClipstralVision.patchValues
        var result: [String: (inputs: [(String, [Int], String)], outputs: [(String, [Int], String)])] = [:]
        for n in ClipstralVision.imageBuckets {
            result[ClipstralVision.imageFunction(n)] = (
                [("patches", [1, n, values], half), ("rope_cos", [n, 128], half), ("rope_sin", [n, 128], half),
                 ("key_bias", [1, 1, 1, n], half), ("pool_bias", [1, n / 4, 1], half)],
                [("embedding", [1, width], single)])
        }
        let n = ClipstralVision.framePatches, frames = ClipstralVision.frames
        result[ClipstralVision.framesFunction] = (
            [("patches", [frames, n, values], half), ("rope_cos", [n, 128], half), ("rope_sin", [n, 128], half),
             ("key_bias", [1, 1, 1, n], half)],
            [("tokens", [frames, ClipstralVision.frameTokens, width], half)])
        let m = frames * ClipstralVision.frameTokens
        result[ClipstralVision.temporalFunction] = (
            [("tokens", [1, m, width], half), ("rope_cos", [m, 128], half), ("rope_sin", [m, 128], half),
             ("key_bias", [1, 1, 1, m], half), ("pool_bias", [1, m, 1], half)],
            [("embedding", [1, width], single)])
        return result
    }

    /// Checks the section against the functions and constants this build runs.
    static func check(_ section: JSONValue, revision: String) throws(ServiceError) {
        guard let object = section.objectValue, object["package"]?.stringValue == package,
              object["source"]?["revision"]?.stringValue?.lowercased() == revision.lowercased(),
              object["frames"]?.intValue == ClipstralVision.frames,
              object["dimensions"]?.intValue == ClipstralVision.dimensions,
              let buckets = object["image_buckets"]?.arrayValue,
              Set(buckets.compactMap(\.intValue)) == Set(ClipstralVision.imageBuckets), buckets.count == ClipstralVision.imageBuckets.count
        else { throw invalid("expected the \(package) package of the same source revision, 16 frames and image buckets "
                             + "\(ClipstralVision.imageBuckets.sorted())") }
        guard let declared = object["functions"]?.objectValue, Set(declared.keys) == Set(functions.keys),
              declared.pairs.count == functions.count
        else { throw invalid("functions must be exactly \(functions.keys.sorted().joined(separator: ", "))") }
        for (name, expected) in functions {
            for (direction, tensors) in [("inputs", expected.inputs), ("outputs", expected.outputs)] {
                guard let list = declared[name]?[direction]?.arrayValue, list.count == tensors.count else {
                    throw invalid("\(name) \(direction) must contain \(tensors.count) tensors")
                }
                for (tensorName, shape, dtype) in tensors {
                    guard let tensor = list.first(where: { $0["name"]?.stringValue == tensorName }),
                          tensor["dtype"]?.stringValue == dtype,
                          tensor["shape"]?.arrayValue?.compactMap(\.intValue) == shape
                    else { throw invalid("\(name) \(direction) tensor \(tensorName) must be \(dtype) \(shape)") }
                }
            }
        }
    }

    static func invalid(_ message: String) -> ServiceError {
        ServiceError(.unavailable, "invalid_manifest", "manifest.json vision: \(message)")
    }
}
