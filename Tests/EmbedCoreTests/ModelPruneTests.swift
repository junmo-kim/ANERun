import Foundation
import Testing
@testable import EmbedCore
@testable import anerun

struct ModelPruneTests {
    let fm = FileManager.default

    func write(_ root: URL, _ path: String, _ data: Data = Data([1])) throws {
        let url = root.appendingPathComponent(path)
        try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }

    func key(_ byte: UInt8) -> (hex: String, bytes: Data) {
        let bytes = Data(repeating: byte, count: 32)
        return (bytes.map { String(format: "%02x", $0) }.joined(), bytes)
    }

    /// Builds a data directory, a keep bundle and a cache with used, unused and foreign entries.
    func fixture() throws -> (root: URL, data: URL, cache: URL, keep: URL) {
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let data = root.appendingPathComponent("data"), cache = root.appendingPathComponent("cache"),
            keep = root.appendingPathComponent("keep")
        let active = String(repeating: "a", count: 40), old = String(repeating: "b", count: 40)
        try write(data, "models/embeddinggemma-2/current", Data("\(active)\n".utf8))
        try write(data, "models/embeddinggemma-2/\(active)/model.bin")
        try write(data, "models/embeddinggemma-2/\(old)/model.bin", Data(count: 1000))
        try write(data, "models/embeddinggemma-2/notes/readme.txt")
        try write(data, "models/glide-2b/current", Data("local-aa\n".utf8))
        try write(data, "models/glide-2b/local-aa/stage0.h16g.aimodelc/main.hash", key(1).bytes)
        try write(data, "models/glide-2b/local-bb/stage0.h16g.aimodelc/main.hash", key(2).bytes)
        try write(keep, "stage0.h16g.aimodelc/main.hash", key(3).bytes)
        for byte: UInt8 in [1, 2, 3, 4] { try write(cache, "BUILD/anerun/\(key(byte).hex)/V/model.aimodelx/main", Data(count: 10)) }
        try write(cache, "OLD/anerun/\(key(1).hex)/V/model.aimodelx/main")
        try write(cache, "BUILD/python/\(key(9).hex)/V/model.aimodelx/main")
        return (root, data, cache, keep)
    }

    @Test func listsOnlyUnusedRevisionsAndKeys() throws {
        let (root, data, cache, keep) = try fixture()
        defer { try? fm.removeItem(at: root) }
        let plan = try ModelPrune.plan(dataDirectory: data, cacheBuilds: cache, build: "BUILD", process: "anerun",
                                       keep: [keep], now: Date().addingTimeInterval(2 * 86_400), lock: { _ in true })
        // Paths can come back with or without /private; compare the part below the fixture root.
        let removed = Set(plan.items.map { "\($0.kind) \($0.path.path.components(separatedBy: "/\(root.lastPathComponent)/").last!)" })
        #expect(removed == [
            "revision data/models/embeddinggemma-2/\(String(repeating: "b", count: 40))",
            "revision data/models/glide-2b/local-bb",
            "cache_key cache/BUILD/anerun/\(key(2).hex)",
            "cache_key cache/BUILD/anerun/\(key(4).hex)",
            "cache_build cache/OLD/anerun",
        ])
        #expect(plan.keptKeys == 2)
        #expect(plan.keptRevisions.contains { $0.lastPathComponent == "notes" })
        #expect(plan.items.first { $0.kind == "revision" && $0.path.lastPathComponent.hasPrefix("b") }?.bytes == 1000)
    }

    @Test func runningInstallSkipsItsModelAndTheCache() throws {
        let (root, data, cache, keep) = try fixture()
        defer { try? fm.removeItem(at: root) }
        let busy = ModelStore(dataDirectory: data, model: .decision(.glide2B)).modelsDirectory.path
        let plan = try ModelPrune.plan(dataDirectory: data, cacheBuilds: cache, build: "BUILD", process: "anerun",
                                       keep: [keep], lock: { $0.modelsDirectory.path != busy })
        #expect(plan.items.map(\.kind) == ["revision"])
        #expect(plan.skipped.count == 2)
    }

    @Test func recentUnreferencedKeysStay() throws {
        let (root, data, cache, keep) = try fixture()
        defer { try? fm.removeItem(at: root) }
        // Another data directory's install may be writing a fresh key right now.
        let plan = try ModelPrune.plan(dataDirectory: data, cacheBuilds: cache, build: "BUILD", process: "anerun",
                                       keep: [keep], lock: { _ in true })
        #expect(!plan.items.contains { $0.kind == "cache_key" })
        #expect(plan.keptRecentKeys == 2)
    }

    @Test(arguments: [(String(repeating: "c", count: 40), true), ("local-0f", true), ("local-", false),
                      (String(repeating: "g", count: 40), false), ("notes", false)])
    func installerNames(_ name: String, _ expected: Bool) {
        #expect(ModelPrune.isInstallerName(name) == expected)
    }
}
