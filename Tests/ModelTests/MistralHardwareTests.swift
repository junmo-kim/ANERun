import Darwin
import Foundation
import Testing

@testable import EmbedCore

/// mistral-multimodal-embed on the Neural Engine against FP32 Hugging Face references given as token ids.
@Suite("mistral-multimodal-embed on the Neural Engine", .serialized,
       .enabled(if: MistralHardwareData.enabled, "needs ANEEMBED_TEST_MODEL_DIR and ANERUN_MISTRAL_REFERENCE, without CI"))
struct MistralHardwareTests {
    private struct Reference: Decodable {
        let id: String
        let ids: [Int32]
        let embedding: [Float]?
    }

    private func record(_ line: String) {
        FileHandle.standardOutput.write(Data((line + "\n").utf8))
    }

    @Test func matchesFP32ReferencesAtEveryLength() async throws {
        defer {
            var usage = rusage()
            if getrusage(RUSAGE_SELF, &usage) == 0 {
                record(String(format: "MISTRAL MEMORY max_rss_bytes=%lld peak_footprint_mib=%.1f",
                              usage.ru_maxrss, Memory.peakFootprintMB))
            }
        }
        let (path, reference) = try #require(MistralHardwareData.paths)
        let cap = MistralHardwareData.maxTokens
        let selected = try Config(flags: ["model-dir": path, "max-tokens": String(cap)], environment: [:])
            .selectingModel(for: "test mistral")
        let loadStart = ContinuousClock.now
        let (service, report) = try await ModelLoader.load(selected)
        record(String(format: "MISTRAL READY %.3fs", PPLXLayerTiming.seconds(loadStart.duration(to: .now))))
        let runtime = try #require(service.runtime as? MistralTextRuntime)
        let suite = try #require(report.selfTest)
        for result in suite.results {
            record("MISTRAL SELFTEST \(result.function) \(result.kind) pass=\(result.passed) cos=\(result.cosine) \(result.error ?? "")")
        }
        #expect(suite.failed.isEmpty)
        #expect(service.maxTokens == cap)
        let cases = try JSONDecoder().decode([Reference].self, from: Data(contentsOf: reference))
        let selectedIDs = MistralHardwareData.cases
        for sample in cases where selectedIDs.isEmpty || selectedIDs.contains(sample.id) {
            guard sample.ids.count <= cap else { continue }
            // The first run compiles nothing new; the second is the warm latency.
            var seconds: [Double] = []
            var vector: [Float] = []
            var windows = 0
            var breakdown = ""
            for _ in 0..<MistralHardwareData.repeats {
                let start = ContinuousClock.now
                if sample.ids.count <= MistralContract.packedRows {
                    vector = try #require(try await runtime.embed(tokenized: [sample.ids]).first)
                } else {
                    let profile = try await runtime.profile(sample.ids)
                    vector = profile.vector
                    windows = profile.windowCalls
                    let sum = { (key: KeyPath<PPLXLayerTiming, Double>) in profile.layers.reduce(0) { $0 + $1[keyPath: key] } }
                    breakdown = String(format: "pre=%.3f attention=%.3f post=%.3f host=%.3f prep=%.3f",
                                       sum(\.pre), sum(\.attention), sum(\.post), sum(\.host), profile.preparationSeconds)
                }
                seconds.append(PPLXLayerTiming.seconds(start.duration(to: .now)))
            }
            #expect(vector.count == 1024 && vector.allSatisfy(\.isFinite))
            let route = sample.ids.count <= MistralContract.packedRows ? "packed" : "tiled"
            let timing = seconds.map { String(format: "%.3f", $0) }.joined(separator: ",")
            if let expected = sample.embedding {
                let cosine = Vectors.cosine(vector, expected)
                record(String(format: "MISTRAL CASE %@ n=%d route=%@ cos=%.7f seconds=[%@] windows=%d %@",
                              sample.id, sample.ids.count, route, cosine, timing, windows, breakdown))
                #expect(cosine >= 0.9999, "\(sample.id): cosine \(cosine)")
            } else {
                record(String(format: "MISTRAL TIMING %@ n=%d route=%@ seconds=[%@] windows=%d %@",
                              sample.id, sample.ids.count, route, timing, windows, breakdown))
            }
        }
    }
}

private enum MistralHardwareData {
    static var paths: (String, URL)? {
        let env = ProcessInfo.processInfo.environment
        guard env["CI"] == nil, let dir = env["ANEEMBED_TEST_MODEL_DIR"],
              let ref = env["ANERUN_MISTRAL_REFERENCE"], FileManager.default.fileExists(atPath: ref)
        else { return nil }
        return (dir, URL(fileURLWithPath: ref))
    }

    static var enabled: Bool { paths != nil }

    static var maxTokens: Int { Int(ProcessInfo.processInfo.environment["ANERUN_MISTRAL_MAX_TOKENS"] ?? "") ?? 131_072 }

    static var repeats: Int { Int(ProcessInfo.processInfo.environment["ANERUN_MISTRAL_REPEATS"] ?? "") ?? 2 }

    static var cases: Set<String> {
        Set((ProcessInfo.processInfo.environment["ANERUN_MISTRAL_CASES"] ?? "").split(separator: ",").map(String.init))
    }
}
