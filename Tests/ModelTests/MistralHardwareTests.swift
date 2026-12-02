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
        /// Cases of one group are embedded together in one request (batch throughput).
        let group: String?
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
        if MistralHardwareData.warm {
            // What serve and models warm do after the load.
            let warmStart = ContinuousClock.now
            try await service.runtime.warm()
            record(String(format: "MISTRAL WARM %.3fs", PPLXLayerTiming.seconds(warmStart.duration(to: .now))))
        }
        let cases = try JSONDecoder().decode([Reference].self, from: Data(contentsOf: reference))
        let selectedIDs = MistralHardwareData.cases
        let packedLimit = runtime.info.bucketLengths.filter(MistralContract.packedLengths.contains).max() ?? 0
        for sample in cases where (selectedIDs.isEmpty || selectedIDs.contains(sample.id)) && sample.group == nil {
            guard sample.ids.count <= cap else { continue }
            // The first run compiles nothing new; the second is the warm latency.
            var seconds: [Double] = []
            var vector: [Float] = []
            var windows = 0
            var breakdown = ""
            for _ in 0..<MistralHardwareData.repeats {
                let start = ContinuousClock.now
                if sample.ids.count <= packedLimit && !MistralHardwareData.forceTiled {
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
            let route = sample.ids.count <= packedLimit && !MistralHardwareData.forceTiled ? "packed" : "tiled"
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
        let groups = Dictionary(grouping: cases.filter { $0.group != nil && (selectedIDs.isEmpty || selectedIDs.contains($0.group!)) },
                                by: { $0.group! })
        for (name, members) in groups.sorted(by: { $0.key < $1.key }) {
            var seconds: [Double] = []
            var vectors: [[Float]] = []
            for _ in 0..<MistralHardwareData.repeats {
                let start = ContinuousClock.now
                if MistralHardwareData.forceTiled {
                    vectors = []
                    for member in members { vectors.append(try await runtime.profile(member.ids).vector) }
                } else {
                    vectors = try await runtime.embed(tokenized: members.map(\.ids))
                }
                seconds.append(PPLXLayerTiming.seconds(start.duration(to: .now)))
            }
            let cosines = zip(vectors, members).compactMap { vector, member in member.embedding.map { Vectors.cosine(vector, $0) } }
            let minimum = cosines.min() ?? .nan
            record(String(format: "MISTRAL BATCH %@ texts=%d tokens=%d route=%@ seconds=[%@] min_cos=%.7f", name, members.count,
                          members.reduce(0) { $0 + $1.ids.count }, MistralHardwareData.forceTiled ? "tiled" : "planned",
                          seconds.map { String(format: "%.3f", $0) }.joined(separator: ","), minimum))
            #expect(cosines.allSatisfy { $0 >= 0.9999 }, "\(name): minimum cosine \(minimum)")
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

    /// Time the tiled path even where a packed function would serve (the route before packed buckets).
    static var forceTiled: Bool { ProcessInfo.processInfo.environment["ANERUN_MISTRAL_FORCE_TILED"] == "1" }

    static var repeats: Int { Int(ProcessInfo.processInfo.environment["ANERUN_MISTRAL_REPEATS"] ?? "") ?? 2 }

    /// Run the runtime's warm-up after the load (ANERUN_MISTRAL_WARM=0 measures the first calls without it).
    static var warm: Bool { ProcessInfo.processInfo.environment["ANERUN_MISTRAL_WARM"] != "0" }

    static var cases: Set<String> {
        Set((ProcessInfo.processInfo.environment["ANERUN_MISTRAL_CASES"] ?? "").split(separator: ",").map(String.init))
    }
}
