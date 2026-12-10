#if canImport(CoreAI)
import CoreAI
#endif
import DecisionRuntime
import EmbedCore
import Foundation

/// Install-time check of a decision package's answers. A few requests that together run every compiled function are
/// compared with the original checkpoint run in FP32 on the CPU, and with the answers of the Neural Engine
/// architectures the package was verified on. The Neural Engine compiler can return wrong numbers without an error,
/// and a package may be installed on an architecture nobody has checked, so this decides whether it is activated.
enum DecisionSelfTest {
    /// Largest accepted difference from the FP32 reference in any candidate probability. The packages measured so far
    /// differ by at most 0.0059; FP16 defects that were fixed in GLiDE 0.3.3 and 0.3.4 differed by 0.019 to 0.023.
    static let referenceTolerance = 0.01
    /// Largest difference from the verified architectures' answers that still counts as the same result. On the M4 and
    /// the M5 Ultra, repeated requests and the two architectures gave bit-identical probabilities; this only absorbs
    /// rounding in the stored decimal digits.
    static let verifiedTolerance = 0.000001
    static let issueURL = "https://github.com/junmo-kim/ANERun/issues/new"

    /// Probabilities per question name and candidate key.
    typealias Distributions = [String: [String: Double]]

    struct Golden: Decodable {
        let format: String
        let model: String
        let manifestSHA256: String
        let verified: [String]
        let cases: [Case]

        enum CodingKeys: String, CodingKey {
            case format, model, cases, verified
            case manifestSHA256 = "manifest_sha256"
        }
    }

    struct Case: Decodable {
        let id: String
        let request: String
        let reference: Distributions
        let verified: Distributions
    }

    enum Verdict: String {
        case matchesVerified = "matches_verified"
        case withinReference = "within_reference"
        case failed
        case noReference = "no_reference"
    }

    struct Outcome {
        var verdict: Verdict
        var cases = 0
        var referenceDifference = 0.0
        var verifiedDifference = 0.0
        var sameAnswers = true
        var failures: [String] = []
    }

    struct Report {
        let model: String
        let architecture: String
        let verifiedArchitecture: Bool
        let outcome: Outcome
        let seconds: Double

        var json: JSONValue {
            var row: JSONObject = ["verdict": .string(outcome.verdict.rawValue), "architecture": .string(architecture),
                                   "verified_architecture": .bool(verifiedArchitecture)]
            if outcome.verdict != .noReference {
                row["cases"] = .int(outcome.cases)
                row["largest_reference_difference"] = .number(outcome.referenceDifference)
                row["largest_verified_difference"] = .number(outcome.verifiedDifference)
                row["seconds"] = .number((seconds * 10).rounded() / 10)
            }
            if !verifiedArchitecture, outcome.verdict != .noReference { row["report_url"] = .string(reportURL) }
            return .object(row)
        }

        /// A prefilled chip report. Opening it sends nothing; the user reviews and submits it on GitHub.
        var reportURL: String {
            let os = ProcessInfo.processInfo.operatingSystemVersion
            let fields: [(String, String)] = [
                ("template", "chip-report.yml"),
                ("title", "Chip report: \(model) on \(architecture) (\(outcome.verdict.rawValue))"),
                ("model", model), ("architecture", architecture), ("chip", Bench.chipName),
                ("macos", "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion) (\(operatingSystemBuild))"),
                ("anerun", aneembedVersion), ("verdict", outcome.verdict.rawValue),
                ("reference_difference", String(format: "%.6f", outcome.referenceDifference)),
                ("verified_difference", String(format: "%.6f", outcome.verifiedDifference)),
            ]
            var components = URLComponents(string: issueURL)!
            components.queryItems = fields.map { URLQueryItem(name: $0.0, value: $0.1) }
            return components.url!.absoluteString
        }
    }

    static func golden(manifestSHA256: String) -> Golden? {
        for json in DecisionGoldens.all {
            guard let golden = try? JSONDecoder().decode(Golden.self, from: Data(json.utf8)) else { continue }
            if golden.manifestSHA256 == manifestSHA256 { return golden }
        }
        return nil
    }

    /// Choice and score answers give their candidate probabilities; a yes/no answer gives the probability of yes.
    static func distributions(_ response: DecisionResponse) -> Distributions {
        var result: Distributions = [:]
        for (name, answer) in response.answers {
            if answer.type == .noul, let yes = answer.noul {
                result[name] = ["yes": yes]
            } else if let probabilities = answer.probabilities {
                result[name] = probabilities
            }
        }
        return result
    }

    static func answer(_ distribution: [String: Double]) -> String? {
        if distribution.count == 1, let yes = distribution["yes"] { return yes >= 0.5 ? "yes" : "no" }
        return distribution.max { $0.value < $1.value || ($0.value == $1.value && $0.key > $1.key) }?.key
    }

    /// The largest absolute difference over every candidate of every question; a missing question or key counts as 1.
    static func difference(_ actual: Distributions, _ expected: Distributions) -> Double {
        var largest = 0.0
        for name in Set(actual.keys).union(expected.keys) {
            guard let a = actual[name], let e = expected[name] else { return 1 }
            for key in Set(a.keys).union(e.keys) {
                guard let x = a[key], let y = e[key] else { return 1 }
                largest = max(largest, abs(x - y))
            }
        }
        return largest
    }

    /// Folds each case's answers into one verdict.
    static func judge(_ results: [(id: String, actual: Distributions, golden: Case)]) -> Outcome {
        var outcome = Outcome(verdict: .failed)
        for (id, actual, golden) in results {
            outcome.cases += 1
            let reference = difference(actual, golden.reference)
            outcome.referenceDifference = max(outcome.referenceDifference, reference)
            outcome.verifiedDifference = max(outcome.verifiedDifference, difference(actual, golden.verified))
            let same = golden.reference.allSatisfy { name, expected in
                actual[name].map(answer) == answer(expected)
            }
            if !same { outcome.sameAnswers = false }
            if !same || reference > referenceTolerance { outcome.failures.append(id) }
        }
        if outcome.cases > 0, outcome.verifiedDifference <= verifiedTolerance {
            outcome.verdict = .matchesVerified
        } else if outcome.cases > 0, outcome.failures.isEmpty {
            outcome.verdict = .withinReference
        }
        return outcome
    }
}

#if canImport(CoreAI)
@available(macOS 27.0, *)
extension DecisionSelfTest {
    /// Runs the self-test of the package installed at `directory` with an engine that is already prepared.
    static func run(_ directory: URL, engine: DecisionEngine) async throws(ServiceError) -> Report {
        let start = ContinuousClock.now
        let model: String
        let architecture: String
        let inventory: Data
        let verified: [String]
        do {
            let descriptor = try SmallFile.read(directory.appendingPathComponent("model.json"), limit: DownloadLimit.manifestBytes)
            let header = try JSONSerialization.jsonObject(with: descriptor) as? [String: Any]
            architecture = header?["architecture"] as? String ?? AIModel.deviceArchitectureName
            var file = directory.appendingPathComponent(PortableDecision.inventoryName)
            if !FileManager.default.fileExists(atPath: file.path) { file = directory.appendingPathComponent(DecisionDownload.inventory) }
            inventory = try SmallFile.read(file, limit: DownloadLimit.manifestBytes)
            let index = try JSONSerialization.jsonObject(with: inventory) as? [String: Any]
            model = index?["model"] as? String ?? ""
            verified = (index?["architectures"] as? [String]) ?? [(index?["architecture"] as? String) ?? ""]
        } catch {
            throw ServiceError(.invalidInput, "invalid_bundle", "cannot read the decision package for its self-test: \(error)")
        }
        let isVerified = verified.contains(architecture)
        guard let golden = golden(manifestSHA256: SHA256Hasher.hex(inventory)) else {
            return Report(model: model, architecture: architecture, verifiedArchitecture: isVerified,
                          outcome: Outcome(verdict: .noReference), seconds: 0)
        }
        let router = DecisionRouter(engine: engine, model: golden.model)
        var results: [(id: String, actual: Distributions, golden: Case)] = []
        for item in golden.cases {
            let data = try await router.decide(Data(item.request.utf8))
            let response: DecisionResponse
            do { response = try JSONDecoder().decode(DecisionResponse.self, from: data) }
            catch { throw ServiceError(.internal, "invalid_response", "self-test case \(item.id): \(error)") }
            results.append((item.id, distributions(response), item))
        }
        let report = Report(model: golden.model, architecture: architecture, verifiedArchitecture: isVerified,
                            outcome: judge(results), seconds: start.duration(to: .now) / .seconds(1))
        return report
    }
}
#endif
