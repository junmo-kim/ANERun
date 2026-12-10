import Foundation
import Testing
@testable import EmbedCore
@testable import anerun

struct DecisionSelfTestTests {
    typealias Case = DecisionSelfTest.Case

    static let reference: DecisionSelfTest.Distributions = ["action": ["refund": 0.90, "replace": 0.10], "damaged": ["yes": 0.80]]
    static let verified: DecisionSelfTest.Distributions = ["action": ["refund": 0.905, "replace": 0.095], "damaged": ["yes": 0.795]]

    static func golden(_ id: String = "c1") -> Case {
        Case(id: id, request: "{}", reference: reference, verified: verified)
    }

    @Test func sameAsTheVerifiedArchitecturesMatches() {
        let outcome = DecisionSelfTest.judge([("c1", Self.verified, Self.golden())])
        #expect(outcome.verdict == .matchesVerified)
        #expect(abs(outcome.referenceDifference - 0.005) < 1e-12)
        #expect(outcome.verifiedDifference == 0)
    }

    @Test func differentFromTheVerifiedButCloseToTheReferenceIsWithinReference() {
        let actual: DecisionSelfTest.Distributions = ["action": ["refund": 0.895, "replace": 0.105], "damaged": ["yes": 0.80]]
        let outcome = DecisionSelfTest.judge([("c1", actual, Self.golden())])
        #expect(outcome.verdict == .withinReference)
        #expect(outcome.failures.isEmpty)
    }

    @Test func aLargerDifferenceThanTheToleranceFails() {
        let actual: DecisionSelfTest.Distributions = ["action": ["refund": 0.88, "replace": 0.12], "damaged": ["yes": 0.80]]
        let outcome = DecisionSelfTest.judge([("c1", Self.verified, Self.golden("c1")), ("c2", actual, Self.golden("c2"))])
        #expect(outcome.verdict == .failed)
        #expect(outcome.failures == ["c2"])
    }

    /// A different answer fails even when every probability is within the tolerance.
    @Test func aDifferentAnswerFails() {
        let golden = Case(id: "tie", request: "{}", reference: ["damaged": ["yes": 0.502]], verified: ["damaged": ["yes": 0.502]])
        let outcome = DecisionSelfTest.judge([("tie", ["damaged": ["yes": 0.497]], golden)])
        #expect(outcome.verdict == .failed)
        #expect(!outcome.sameAnswers)
    }

    @Test func aMissingQuestionOrCandidateCountsAsTheLargestDifference() {
        #expect(DecisionSelfTest.difference(["action": ["refund": 1]], Self.reference) == 1)
        #expect(DecisionSelfTest.difference(["action": ["refund": 0.9], "damaged": ["yes": 0.8]], Self.reference) == 1)
        #expect(DecisionSelfTest.judge([]).verdict == .failed)
    }

    @Test func answersAreTheMostProbableCandidateOrYesFromOneHalf() {
        #expect(DecisionSelfTest.answer(["0": 0.2, "1": 0.5, "2": 0.3]) == "1")
        #expect(DecisionSelfTest.answer(["yes": 0.5]) == "yes")
        #expect(DecisionSelfTest.answer(["yes": 0.49]) == "no")
    }

    @Test func theReportLinkPrefillsTheChipReportForm() throws {
        var outcome = DecisionSelfTest.Outcome(verdict: .withinReference)
        outcome.cases = 6
        outcome.referenceDifference = 0.0042
        let report = DecisionSelfTest.Report(model: "valen-0.8b", architecture: "h15p", verifiedArchitecture: false,
                                             outcome: outcome, seconds: 12.34)
        let url = try #require(URLComponents(string: report.reportURL))
        let fields = Dictionary(uniqueKeysWithValues: (url.queryItems ?? []).map { ($0.name, $0.value ?? "") })
        #expect(url.host == "github.com" && url.path == "/junmo-kim/ANERun/issues/new")
        #expect(fields["template"] == "chip-report.yml")
        #expect(fields["model"] == "valen-0.8b" && fields["architecture"] == "h15p" && fields["verdict"] == "within_reference")
        #expect(fields["reference_difference"] == "0.004200")
        #expect(report.json.objectValue?["report_url"]?.stringValue == report.reportURL)
        let known = DecisionSelfTest.Report(model: "valen-0.8b", architecture: "h16g", verifiedArchitecture: true,
                                            outcome: outcome, seconds: 1)
        #expect(known.json.objectValue?["report_url"] == nil)
    }

    /// Every bundled reference belongs to a pinned package, names its model and covers at least one case.
    @Test func everyGoldenBelongsToAPinnedPackage() throws {
        let pinned = Dictionary(DecisionDownload.pins.flatMap { model, sources in
            sources.map { architecture, source in (source.manifestSHA256 ?? "", (model.rawValue, Set([architecture]))) }
        }, uniquingKeysWith: { ($0.0, $0.1.union($1.1)) })
        for json in DecisionGoldens.all {
            let golden = try JSONDecoder().decode(DecisionSelfTest.Golden.self, from: Data(json.utf8))
            #expect(golden.format == "anerun-decision-selftest/1")
            let pin = try #require(pinned[golden.manifestSHA256], "\(golden.model)")
            #expect(pin.0 == golden.model)
            #expect(Set(golden.verified) == pin.1)
            #expect(!golden.cases.isEmpty)
            #expect(DecisionSelfTest.golden(manifestSHA256: golden.manifestSHA256)?.model == golden.model)
        }
    }
}
