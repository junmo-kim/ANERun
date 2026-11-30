import EmbedCore
import Foundation

/// `anerun models prune`: lists, and with `--apply` removes, installs and Core AI specializations nothing uses.
///
/// A revision is kept when any `current` pointer in the data directory names it, or when its name is not one an
/// installer writes. A native cache key is kept when a kept revision, or a `--keep` bundle, contains an AOT asset
/// whose `main.hash` is that key. Keys changed within `recent` are kept as well: the cache is shared by every data
/// directory, so an install elsewhere may be writing them. Caches for other OS builds are stale and always listed.
enum ModelPrune {
    struct Item: Equatable {
        var kind: String  // "revision", "cache_key" or "cache_build"
        var path: URL
        var bytes: Int64
    }

    struct Plan {
        var items: [Item] = []
        var keptRevisions: [URL] = []
        var keptKeys = 0
        var keptRecentKeys = 0
        var skipped: [String] = []
        var bytes: Int64 { items.reduce(0) { $0 + $1.bytes } }
    }

    /// Plans the removals. `lock` returns false when a model's installer is running; its namespace and the cache are skipped.
    static func plan(dataDirectory: URL, cacheBuilds: URL, build: String, process: String, keep: [URL],
                     now: Date = Date(), recent: TimeInterval = 86_400, lock: (ModelStore) -> Bool) throws -> Plan {
        let fm = FileManager.default
        var plan = Plan()
        let models = dataDirectory.appendingPathComponent("models", isDirectory: true)
        var kept: [URL] = []
        var everyLockHeld = true

        // The legacy EG2 layout keeps revisions directly under models/ next to its own current pointer.
        let namespaces = (try? fm.contentsOfDirectory(at: models, includingPropertiesForKeys: nil)) ?? []
        var groups: [(store: ModelStore, directory: URL)] = [(ModelStore(dataDirectory: dataDirectory), models)]
        for url in namespaces.sorted(by: { $0.path < $1.path }) where isDirectory(url) {
            if let id = ModelID(rawValue: url.lastPathComponent) {
                groups.append((ModelStore(dataDirectory: dataDirectory, model: id), url))
            }
        }
        for (store, directory) in groups {
            guard isDirectory(directory) else { continue }
            let named = pointer(directory.appendingPathComponent("current"))
            let children = (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
            let revisions = children.filter { isDirectory($0) && ModelID(rawValue: $0.lastPathComponent) == nil }
            guard lock(store) else {
                plan.skipped.append("\(directory.path): an installation is running")
                everyLockHeld = false
                kept += revisions
                continue
            }
            for revision in revisions.sorted(by: { $0.path < $1.path }) {
                let name = revision.lastPathComponent
                if name == named || !isInstallerName(name) {
                    kept.append(revision)
                } else {
                    plan.items.append(Item(kind: "revision", path: revision, bytes: size(revision)))
                }
            }
        }
        plan.keptRevisions = kept

        guard everyLockHeld else {
            plan.skipped.append("\(cacheBuilds.path): skipped while an installation is running")
            return plan
        }
        var referenced = Set<String>()
        for root in kept + keep {
            for asset in (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
            where asset.pathExtension == "aimodelc" {
                if let key = try? PortableDecision.hexKey(asset) { referenced.insert(key) }
            }
        }
        for buildDirectory in ((try? fm.contentsOfDirectory(at: cacheBuilds, includingPropertiesForKeys: nil)) ?? [])
            .sorted(by: { $0.path < $1.path }) where isDirectory(buildDirectory) {
            let cache = buildDirectory.appendingPathComponent(process, isDirectory: true)
            guard isDirectory(cache) else { continue }
            if buildDirectory.lastPathComponent != build {
                plan.items.append(Item(kind: "cache_build", path: cache, bytes: size(cache)))
                continue
            }
            for key in ((try? fm.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil)) ?? [])
                .sorted(by: { $0.path < $1.path }) where isDirectory(key) {
                if referenced.contains(key.lastPathComponent.lowercased()) {
                    plan.keptKeys += 1
                } else if let changed = modified(key), now.timeIntervalSince(changed) < recent {
                    plan.keptRecentKeys += 1
                } else {
                    plan.items.append(Item(kind: "cache_key", path: key, bytes: size(key)))
                }
            }
        }
        return plan
    }

    /// Names an installer creates: a pinned 40-hex commit or a `local-` content id.
    static func isInstallerName(_ name: String) -> Bool {
        let hex = { (text: Substring) in !text.isEmpty && text.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } }
        if name.utf8.count == 40 { return hex(Substring(name)) }
        if name.hasPrefix("local-") { return hex(name.dropFirst(6)) }
        return false
    }

    static func pointer(_ url: URL) -> String? {
        guard let data = try? SmallFile.read(url, limit: ModelLayout.stateLimit) else { return nil }
        let name = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? nil : name
    }

    static func modified(_ url: URL) -> Date? {
        var info = stat()
        guard lstat(url.path, &info) == 0 else { return nil }
        return Date(timeIntervalSince1970: TimeInterval(info.st_mtimespec.tv_sec))
    }

    static func isDirectory(_ url: URL) -> Bool {
        var info = stat()
        return lstat(url.path, &info) == 0 && (info.st_mode & S_IFMT) == S_IFDIR
    }

    /// Logical size; APFS clones can share blocks, so `df` may reclaim less.
    static func size(_ url: URL) -> Int64 {
        var total: Int64 = 0
        guard let walk = FileManager.default.enumerator(at: url, includingPropertiesForKeys: nil) else { return 0 }
        for case let file as URL in walk {
            var info = stat()
            if lstat(file.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG { total += Int64(info.st_size) }
        }
        return total
    }

    static func report(_ plan: Plan, applied: Bool) -> JSONValue {
        func gb(_ bytes: Int64) -> JSONValue { .number((Double(bytes) / 1e9 * 100).rounded() / 100) }
        let rows: [JSONValue] = plan.items.map { ["kind": .string($0.kind), "path": .string($0.path.path), "gb": gb($0.bytes)] }
        return ["applied": .bool(applied), "remove": .array(rows), "logical_gb": gb(plan.bytes),
                "kept_revisions": .array(plan.keptRevisions.map { .string($0.path) }),
                "kept_cache_keys": .number(Double(plan.keptKeys)),
                "kept_recent_cache_keys": .number(Double(plan.keptRecentKeys)),
                "skipped": .array(plan.skipped.map { .string($0) }),
                "note": "logical size; APFS clones can share blocks, so the space returned can be smaller"]
    }
}
