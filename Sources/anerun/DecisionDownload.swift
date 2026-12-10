import DecisionRuntime
import EmbedCore
import Foundation

enum DecisionDownload {
    static let inventory = "decision-manifest.json"
    // Add a source only after the exact published revision has passed qualification on this architecture.
    static let pins: [ModelID: [String: ModelSource]] = [
        .decision(.valen4B): [
            "h16g": ModelSource(
                repository: "junmo-k/valen-4b-ane", revision: "7c1bf221c4070984ab3482ef1d47d7999cebc4f8",
                manifestSHA256: "fa6c5f5124e9f78643b55c459e6fc095cf9380ccfc8e5f4a9b271779ad2ec932"),
            "h17d": ModelSource(
                repository: "junmo-k/valen-4b-ane", revision: "7c1bf221c4070984ab3482ef1d47d7999cebc4f8",
                manifestSHA256: "fa6c5f5124e9f78643b55c459e6fc095cf9380ccfc8e5f4a9b271779ad2ec932"),
        ],
        .decision(.valen2B): [
            "h16g": ModelSource(
                repository: "junmo-k/valen-2b-ane", revision: "c069808adf56b260d76fd91cc878a5c6f0eada18",
                manifestSHA256: "f143b1e5a2c61ca51c5a94b89818f79f70c5d93e7a2e7845cf188375d4172734"),
            "h17d": ModelSource(
                repository: "junmo-k/valen-2b-ane", revision: "c069808adf56b260d76fd91cc878a5c6f0eada18",
                manifestSHA256: "f143b1e5a2c61ca51c5a94b89818f79f70c5d93e7a2e7845cf188375d4172734"),
        ],
        .decision(.valen08B): [
            "h16g": ModelSource(
                repository: "junmo-k/valen-0.8b-ane", revision: "a1f96736af5d61342a0a0554c2b91960e748683c",
                manifestSHA256: "2fc83dc4039f94a8fcd12365575f137b547216311107d8f071f6c247d9e97463"),
            "h17d": ModelSource(
                repository: "junmo-k/valen-0.8b-ane", revision: "a1f96736af5d61342a0a0554c2b91960e748683c",
                manifestSHA256: "2fc83dc4039f94a8fcd12365575f137b547216311107d8f071f6c247d9e97463"),
        ],
        .decision(.glide08B): [
            "h16g": ModelSource(
                repository: "junmo-k/glide-0.8b-ane", revision: "3f557a34efb1e89545dd9e16d42cdd9e23b0d247",
                manifestSHA256: "09094383126314a1b59800f08940f0fc1ebe8c69a142f0b9b0812a578d73643d"),
            "h17d": ModelSource(
                repository: "junmo-k/glide-0.8b-ane", revision: "3f557a34efb1e89545dd9e16d42cdd9e23b0d247",
                manifestSHA256: "09094383126314a1b59800f08940f0fc1ebe8c69a142f0b9b0812a578d73643d"),
        ],
        .decision(.glide2B): [
            "h16g": ModelSource(
                repository: "junmo-k/glide-2b-ane", revision: "1d003dd19a096c701cad77f7ae5cdfea8afd172a",
                manifestSHA256: "b00024b890c0ca19f689c65fbf0851a50bc57036a38494109909bf9fdbb3fec9"),
            "h17d": ModelSource(
                repository: "junmo-k/glide-2b-ane", revision: "1d003dd19a096c701cad77f7ae5cdfea8afd172a",
                manifestSHA256: "b00024b890c0ca19f689c65fbf0851a50bc57036a38494109909bf9fdbb3fec9"),
        ],
        .decision(.glide9B): ["h17d": ModelSource(
            repository: "junmo-k/glide-9b-ane", revision: "0f53aae30f8234c9f89a043c9d334f482a69618f",
            manifestSHA256: "b3683e662990b72ed4c269d2476131457e4d8c3bcd19cdfc69d566c23e3fc9cb")],
        .decision(.elephant1): ["h17d": ModelSource(
            repository: "junmo-k/elephant-1-ane", revision: "24addcc73080d278cbe1f9833eea58db4487da64",
            manifestSHA256: "298bd3b5411b87a3fee7d6d30384978667d8ca7b984fc4f0a44b5fbe82c90e1f")],
    ]

    static func source(model: ModelID, architecture: String, repo: String?, revision: String?) throws(ServiceError) -> ModelSource {
        let source: ModelSource
        if repo == nil && revision == nil {
            guard let pin = pins[model]?[architecture], pin.manifestSHA256?.count == 64 else {
                throw ServiceError(.unavailable, "unpublished_model", "no qualified package for \(model.rawValue) on \(architecture)",
                                   hint: "run anerun models install --model \(model.rawValue) --from DIR with a matching packed bundle")
            }
            source = pin
        } else {
            guard let repo, let revision else {
                throw .badRequest("invalid_model_source", "supply both --repo OWNER/NAME and --revision FULL_COMMIT")
            }
            if let pin = pins[model]?[architecture], pin.repository == repo, pin.revision == revision.lowercased() {
                source = pin
            } else {
                source = ModelSource(repository: repo, revision: revision.lowercased())
            }
        }
        try source.validate()
        guard source.revision.utf8.count == 40, source.revision.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
            throw .badRequest("invalid_revision", "supply a full 40-character hexadecimal HF commit")
        }
        return source
    }

    static func install(_ source: ModelSource, model: ModelID, architecture: String, store: ModelStore,
                        fetch: (String, URL, Int?) async throws(ServiceError) -> Data,
                        prepare: (URL) async throws -> Void) async throws(ServiceError) -> URL {
        try await installInventory(revision: source.revision, pin: source.manifestSHA256, model: model,
                                   architecture: architecture, store: store, fetch: fetch, prepare: prepare)
    }

    static func installInventory(revision: String, pin: String?, model: ModelID, architecture: String, store: ModelStore,
                                 fetch: (String, URL, Int?) async throws(ServiceError) -> Data,
                                 compile: PortableDecision.Compiler = PortableDecision.compile,
                                 nativeAudit: PortableDecision.NativeAudit = PortableDecision.verifyForActivation,
                        recovery: PortableRecovery = .live,
                                 prepare: (URL) async throws -> Void) async throws(ServiceError) -> URL {
        let target = try store.directory(for: revision)
        let lock = try ModelsCommand.lock(store)
        defer { lock.release() }
        let scratch = ModelInstaller.stagingDirectory(for: target)
        let fm = FileManager.default
        do {
            ModelInstaller.removeStaleStaging(for: target)
            try fm.createDirectory(at: scratch, withIntermediateDirectories: false)
            defer { try? fm.removeItem(at: scratch) }
            let bytes: Data
            if let digest = pin,
               let cached = [inventory, PortableDecision.inventoryName].lazy.compactMap({
                   try? SmallFile.read(target.appendingPathComponent($0), limit: DownloadLimit.manifestBytes)
               }).first,
               SHA256Hasher.hex(cached) == digest {
                bytes = cached
            } else {
                bytes = try await fetch(inventory, scratch, nil)
            }
            let package = try DecisionPackage(bytes, pin: pin, model: model, architecture: architecture)
            return try await DecisionInstall.publish(target, store: store, matches: package.installed, stage: { stage in
                try fm.createDirectory(at: stage, withIntermediateDirectories: false)
                try bytes.write(to: stage.appendingPathComponent(inventory))
                for path in package.directories {
                    try fm.createDirectory(at: stage.appendingPathComponent(path), withIntermediateDirectories: true)
                }
                for file in package.manifest.files {
                    try Task.checkCancellation()
                    _ = try await fetch(file.path, stage, file.size)
                }
                guard package.matches(stage) else {
                    throw ServiceError(.invalidInput, "invalid_bundle", "decision bundle identity, architecture or file checksums differ from inventory")
                }
                if package.portable {
                    try PortableDecision.derive(in: stage, package: package, compile: compile)
                }
            }, prepare: { directory in
                func load() async throws {
                    do { try await prepare(directory) }
                    catch let load as CompiledFunctionLoadFailure where package.portable {
                        try await recovery.recover(load, directory: directory, scratch: scratch, package: package, fetch: fetch)
                    }
                    catch let error as CompiledFunctionLoadFailure {
                        throw ServiceError(.unavailable, "prepare_failed", "cannot prepare packed model: \(error)")
                    }
                }
                func audit() async throws -> PortableDecision.StaleSpecialization? {
                    do { try await nativeAudit(directory); return nil }
                    catch let stale as PortableDecision.StaleSpecialization { return stale }
                    catch let error as ServiceError where error.reason == "prepare_failed" { throw error }
                    catch { throw ServiceError(.invalidInput, "native_identity_failed", "native cache audit: \(error)") }
                }
                try await load()
                guard package.portable, let stale = try await audit() else { return }
                // Core AI keys its cache by function name, so an unchanged name with new package bytes loads the
                // earlier revision's specialization. Drop exactly those entries and specialize from this package.
                try PortableDecision.removeStale(stale)
                try await load()
                if let again = try await audit() {
                    throw ServiceError(.invalidInput, "native_identity_failed", "native cache audit: \(again)")
                }
            })
        } catch let error as ServiceError {
            throw error
        } catch {
            throw ServiceError(.unavailable, "install_failed", "decision download failed: \(error)")
        }
    }
}

struct DecisionPackage {
    private struct Header: Decodable {
        let architecture: String?
        let format: String?
        let architectures: [String]?
        let directories: [String]?
    }

    let portable: Bool
    let bytes: Data
    let model: ModelID
    let architecture: String
    let manifest: Manifest
    let directories: [String]
    private var expectedEntries: Set<String>

    init(_ bytes: Data, pin: String?, model: ModelID, architecture: String) throws {
        self.bytes = bytes
        self.model = model
        self.architecture = architecture
        if let pin, SHA256Hasher.hex(bytes) != pin {
            throw ServiceError(.invalidInput, "pinned_manifest_mismatch", "decision-manifest.json differs from the pinned SHA-256")
        }
        manifest = try Manifest.parse(bytes)
        let header = try JSONDecoder().decode(Header.self, from: bytes)
        guard header.format == nil || header.format == "portable-v1" else {
            throw ServiceError(.invalidInput, "invalid_manifest", "unsupported decision inventory format")
        }
        portable = header.format == "portable-v1"
        let supported = portable ? (header.architectures ?? []) : [header.architecture ?? ""]
        guard supported.contains(architecture) else {
            throw ServiceError(.invalidInput, "incompatible_architecture", "package supports \(supported.joined(separator: ", ")), device is \(architecture)",
                               hint: "use anerun models install --model \(model.rawValue) --from DIR with a matching bundle")
        }
        guard manifest.model == model.rawValue, manifest.files.contains(where: { $0.path == "model.json" }) else {
            throw ServiceError(.invalidInput, "model_mismatch", "expected a decision package for \(model.rawValue) with model.json")
        }
        directories = header.directories ?? []
        expectedEntries = [DecisionDownload.inventory]
        var occupied = Set<String>()
        for path in manifest.files.map(\.path) + directories {
            let parts = path.split(separator: "/")
            guard Manifest.isValidPath(path), parts.first?.lowercased() != DecisionDownload.inventory,
                  !parts.contains(where: { $0.hasPrefix(".") }), occupied.insert(path.lowercased()).inserted else {
                throw ServiceError(.invalidInput, "invalid_manifest", "reserved or duplicate path: \(path)")
            }
            var prefix = ""
            for part in parts {
                prefix += (prefix.isEmpty ? "" : "/") + part
                expectedEntries.insert(prefix)
            }
        }
    }

    func installed(_ directory: URL) -> Bool {
        if portable { return PortableDecision.matches(directory, package: self) }
        return matches(directory)
    }

    func matches(_ directory: URL) -> Bool {
        guard let entries = try? FileManager.default.subpathsOfDirectory(atPath: directory.path), Set(entries) == expectedEntries,
              (try? SmallFile.read(directory.appendingPathComponent(DecisionDownload.inventory), limit: DownloadLimit.manifestBytes)) == bytes,
              (try? ModelID.identify(in: directory, expected: model)) == model,
              let descriptor = try? SmallFile.read(directory.appendingPathComponent("model.json"), limit: DownloadLimit.manifestBytes),
              let header = try? JSONDecoder().decode(Header.self, from: descriptor),
              header.architecture == (portable ? nil : architecture) else { return false }
        for path in directories {
            let url = directory.appendingPathComponent(path)
            guard (try? url.resourceValues(forKeys: [.fileResourceTypeKey]).fileResourceType) == .directory else { return false }
        }
        return manifest.files.allSatisfy { Manifest.fileProblem($0, in: directory, hash: true) == nil }
    }
}
