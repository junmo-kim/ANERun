#if ANERUN_REQUIRE_COREAI && !canImport(CoreAI)
#error("The release binary requires the CoreAI SDK")
#endif

#if canImport(CoreAI)
import CoreAI
#endif
import DecisionRuntime
import EmbedCore
import Foundation

struct DecideCommand: Command {
    let spec = ArgumentSpec(values: ["format"], flags: ["stdin"])

    func run(_ arguments: ParsedArguments, config: Config, format: OutputFormat) async throws(ServiceError) -> ExitCode {
        throw .badRequest("unsupported_model", "decide requires a decision model", param: "model")
    }
}

enum DecisionCommands {
    static func run(_ command: String, arguments: ParsedArguments, config: Config, model: ModelID,
                    format: OutputFormat) async throws(ServiceError) -> ExitCode {
        if command.hasPrefix("models "), arguments.positionals.count != 1 {
            throw .badRequest("invalid_arguments", "models takes one action")
        }
        if command == "models path" {
            Output.data(config.modelDirectory.path)
            return .success
        }
        guard !config.useFakeRuntime else {
            throw .badRequest("fake_runtime", "decision models require CoreAI", param: "runtime")
        }
        #if canImport(CoreAI)
        if #available(macOS 27.0, *) {
            switch command {
            case "models install":
                let store = ModelStore(dataDirectory: config.dataDirectory, model: model)
                let target: URL
                let selfTest = SelfTestRecord()
                let prepareForInstall = { (directory: URL) async throws in try await Self.prepareForInstall(directory, record: selfTest) }
                if let from = arguments.value("from") {
                    guard !from.isEmpty, arguments.value("repo") == nil, arguments.value("revision") == nil else {
                        throw .badRequest("invalid_model_source", "supply --from DIR without --repo or --revision")
                    }
                    let source = URL(fileURLWithPath: (from as NSString).expandingTildeInPath).standardizedFileURL.resolvingSymlinksInPath()
                    target = try await DecisionInstall.install(source, model: model, store: store, architecture: AIModel.deviceArchitectureName, prepare: prepareForInstall)
                } else {
                    let architecture = AIModel.deviceArchitectureName
                    let source = try DecisionDownload.source(model: model, architecture: architecture,
                                                             repo: arguments.value("repo"), revision: arguments.value("revision"))
                    target = try await DecisionDownload.install(source, model: model, architecture: architecture, store: store,
                                                                fetch: ModelDownloader(source: source).fetch, prepare: prepareForInstall)
                }
                var row: JSONObject = ["model": .string(model.rawValue), "model_dir": .string(target.path), "prepared": true]
                if let report = selfTest.report { row["selftest"] = report.json }
                Output.data(.object(row), format: format)
            case "models verify":
                let engine = DecisionEngine(bundleURL: config.modelDirectory)
                try await prepare(engine, config.modelDirectory)
                let report = try await checked(DecisionSelfTest.run(config.modelDirectory, engine: engine))
                Output.data(["model_dir": .string(config.modelDirectory.path), "prepared": true, "selftest": report.json], format: format)
            case "models warm":
                try await prepare(DecisionEngine(bundleURL: config.modelDirectory), config.modelDirectory)
                Output.data(["model_dir": .string(config.modelDirectory.path), "prepared": true], format: format)
            case "serve":
                if case let .decision(profile) = model, profile.isValen {
                    do { try DecisionEngine.validateManifest(at: config.modelDirectory) }
                    catch { throw ServiceError(.invalidInput, "invalid_bundle", "Valen manifest: \(error)") }
                }
                let timeout = config.int("idle-timeout")
                let engine = DecisionEngine(bundleURL: config.modelDirectory, idleTimeout: timeout > 0 ? .seconds(timeout) : nil)
                let server = HTTPServer(host: config.host, port: config.port, maxBody: config.maxBodyBytes,
                                        maxConnections: config.maxConnections,
                                        router: DecisionRouter(engine: engine, model: config.modelName))
                try server.start()
                return await server.wait()
            case "decide":
                guard arguments.has("stdin"), arguments.positionals.isEmpty else {
                    throw .badRequest("missing_input", "use decide --stdin with one JSON request")
                }
                let router = DecisionRouter(engine: DecisionEngine(bundleURL: config.modelDirectory), model: config.modelName)
                let data = try await router.decide(readStandardInput())
                if format == .json {
                    Output.write(data + Data([10]), to: .standardOutput)
                } else {
                    do { Output.data(try JSONValue.parse(data), format: format) }
                    catch { throw ServiceError(.internal, "invalid_response", error.description) }
                }
            default:
                throw model.unsupportedEmbedding
            }
            return .success
        }
        #endif
        throw ServiceError(.unavailable, "coreai_unavailable", "decision models require macOS 27 and a build with CoreAI")
    }

    #if canImport(CoreAI)
    final class SelfTestRecord: @unchecked Sendable {
        var report: DecisionSelfTest.Report?
    }

    /// Prepares the staged package and runs its self-test before the installer activates it.
    @available(macOS 27.0, *)
    static func prepareForInstall(_ directory: URL, record: SelfTestRecord) async throws {
        let engine = try await prepareCompiled(directory)
        record.report = try await checked(DecisionSelfTest.run(directory, engine: engine))
    }

    /// Loads every compiled function once. A load failure is rethrown as is so that the installer can recover it.
    @available(macOS 27.0, *)
    @discardableResult
    static func prepareCompiled(_ directory: URL) async throws -> DecisionEngine {
        let engine = DecisionEngine(bundleURL: directory)
        do { try await engine.prepare() }
        catch let failure as CompiledFunctionLoadFailure { throw failure }
        catch { throw ServiceError(.unavailable, "prepare_failed", "cannot prepare \(directory.path): \(error)") }
        return engine
    }

    @available(macOS 27.0, *)
    static func prepare(_ engine: DecisionEngine, _ directory: URL) async throws(ServiceError) {
        do { try await engine.prepare() }
        catch { throw ServiceError(.unavailable, "prepare_failed", "cannot prepare \(directory.path): \(error)") }
    }

    /// Logs the self-test result and refuses a package whose answers differ from the reference.
    static func checked(_ report: DecisionSelfTest.Report) throws(ServiceError) -> DecisionSelfTest.Report {
        let outcome = report.outcome
        switch outcome.verdict {
        case .noReference:
            Log.info("self-test: no reference answers for this package; its probabilities were not checked")
        case .matchesVerified, .withinReference:
            Log.info("self-test: \(outcome.verdict.rawValue) on \(report.architecture), \(outcome.cases) cases, "
                + "largest difference \(String(format: "%.4f", outcome.referenceDifference)) from the reference")
        case .failed:
            break
        }
        if !report.verifiedArchitecture, outcome.verdict != .noReference {
            Log.info("\(report.model) has not been verified on the \(report.architecture) Neural Engine before. "
                + "Please share the result so it can be listed: \(report.reportURL)")
        }
        if outcome.verdict == .failed {
            throw ServiceError(.unavailable, "selftest_failed",
                               "\(report.model) on \(report.architecture) differs from the reference in \(outcome.failures.joined(separator: ", ")) "
                               + "(largest difference \(String(format: "%.4f", outcome.referenceDifference)))",
                               hint: report.verifiedArchitecture ? nil : "report it at \(report.reportURL)")
        }
        return report
    }
    #endif
}

#if canImport(CoreAI)
@available(macOS 27.0, *)
struct DecisionRouter: HTTPRouting {
    let engine: DecisionEngine
    let model: String

    func decide(_ data: Data) async throws(ServiceError) -> Data {
        struct Request: Decodable {
            enum CodingKeys: String, CodingKey {
                case model, state, questions, image, truncate
            }

            let model: String?
            let state: String
            let questions: [DecisionQuestion]
            let image: Data?
            let truncate: Bool

            init(from decoder: Decoder) throws {
                let values = try decoder.container(keyedBy: CodingKeys.self)
                model = try values.decodeIfPresent(String.self, forKey: .model)
                state = try values.decode(String.self, forKey: .state)
                questions = try values.decode([DecisionQuestion].self, forKey: .questions)
                image = try values.decodeIfPresent(Data.self, forKey: .image)
                truncate = values.contains(.truncate) ? try values.decode(Bool.self, forKey: .truncate) : true
            }
        }
        let request: Request
        do { request = try JSONDecoder().decode(Request.self, from: data) }
        catch {
            throw .badRequest("invalid_decision_request",
                              "expected state, questions, optional base64 image and optional boolean truncate: \(error)")
        }
        if let requested = request.model, requested != model {
            throw .badRequest("model_mismatch", "requested \(requested), this server serves \(model)", param: "model")
        }
        do {
            let answer = try await engine.decide(.init(state: request.state, questions: request.questions,
                                                       image: request.image, truncate: request.truncate))
            return try JSONEncoder().encode(answer.reportingModel(model))
        } catch let error as DecisionError where error.isInputError {
            throw ServiceError(.invalidInput, "invalid_decision_input", error.description)
        } catch {
            throw ServiceError(.unavailable, "decision_failed", "\(error)")
        }
    }

    func handle(_ request: consuming HTTPRequest) async -> HTTPResponse {
        switch (request.method, request.path) {
        case ("GET", "/health"), ("HEAD", "/health"):
            return .json(200, ["status": "ok", "loaded": .bool(await engine.isLoaded)])
        case ("GET", "/v1/models"), ("GET", "/models"):
            return .json(200, ["object": "list", "data": [["object": "model", "id": .string(model)]]])
        case ("POST", "/v1/decisions"):
            do { return .json(200, raw: try await decide(request.takeBody())) }
            catch {
                if error.httpStatus >= 500 { Log.info(error.description) }
                return .openAIError(error.publicFacing)
            }
        case (_, "/health"), (_, "/v1/models"), (_, "/models"), (_, "/v1/decisions"):
            return .json(405, ServiceError.badRequest("method_not_allowed", "unsupported method on \(request.path)").openAIBody)
        default:
            return .openAIError(ServiceError(.notFound, "not_found", "no decision route for \(request.method) \(request.path)"))
        }
    }
}
#endif
