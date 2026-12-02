import CoreGraphics
import Foundation
import ImageIO
import Testing

@testable import EmbedCore

/// mistral-multimodal-embed images and videos through the service, the OpenAI endpoint, MCP tools and QUERY, on the
/// fake runtime (FakeClipstralVisionEncoder) with real decoding and preprocessing.
@Suite("mistral-multimodal-embed images and videos (fake runtime)", .timeLimit(.minutes(3)))
struct ClipstralServiceTests {
    static func service(limits: ServiceLimits = ServiceLimits(), vision: (any PooledVisionEncoder)? = FakeClipstralVisionEncoder())
        -> EmbeddingService
    {
        let runtime = vision == nil ? FakeRuntime.make(maxTokens: 2048, modelID: .pplx)
            : FakeRuntime.make(maxTokens: 2048, modelID: .mistralMultimodalEmbed)
        return EmbeddingService(tokenizer: ByteTokenizer(modelID: .mistralMultimodalEmbed), runtime: runtime, limits: limits,
                                modelName: "mistral-multimodal-embed", modelID: .mistralMultimodalEmbed)
    }

    static func png(width: Int, height: Int) -> Data {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) { pixels[i * 4] = UInt8(i % 251); pixels[i * 4 + 1] = 90; pixels[i * 4 + 3] = 255 }
        let data = NSMutableData()
        pixels.withUnsafeMutableBytes { raw in
            let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                    bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            let destination = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(destination, context.makeImage()!, nil)
            CGImageDestinationFinalize(destination)
        }
        return data as Data
    }

    static func clip() async throws -> Data {
        let url = try await ClipstralVideoTests.writeClip(frames: 20, width: 96, height: 64)
        defer { try? FileManager.default.removeItem(at: url) }
        return try Data(contentsOf: url)
    }

    static func router(_ service: EmbeddingService) -> Router {
        Router(state: ServerState(.ready(service)), modelName: "mistral-multimodal-embed", modelID: .mistralMultimodalEmbed)
    }

    static func call(_ router: Router, _ method: String, _ path: String, _ body: Data, type: String = "application/json")
        async -> (Int, JSONValue)
    {
        let parts = path.split(separator: "?", maxSplits: 1)
        var query: [(name: String, value: String)] = []
        for pair in parts.count > 1 ? parts[1].split(separator: "&") : [] {
            let item = pair.split(separator: "=", maxSplits: 1)
            query.append((name: String(item[0]), value: item.count > 1 ? String(item[1]) : ""))
        }
        let response = await router.handle(HTTPRequest(method: method, path: String(parts[0]), query: query,
                                                       headers: [("Content-Type", type)], body: body))
        return (response.status, (try? JSONValue.parse(response.body)) ?? .null)
    }

    func at(_ value: JSONValue?, _ index: Int) -> JSONValue? {
        value?.arrayValue.flatMap { index < $0.count ? $0[index] : nil }
    }

    static func item(_ type: String, _ url: String) -> JSONValue {
        let link: JSONValue = ["url": .string(url)]
        let part = JSONObject([(key: "type", value: .string(type)), (key: type, value: link)])
        return ["content": [.object(part)]]
    }

    @Test func imagesUseTheKeepRatioTransformAndCountMergedTokens() async throws {
        let service = Self.service()
        #expect(service.maxImageTokens == 256 && service.maxVideoFrames == 16)
        let wide = Self.png(width: 900, height: 450), square = Self.png(width: 40, height: 40)
        let result = try await service.embedImages([wide, square])
        // 900 x 450 -> 448 x 224 (32 x 16 patches); 40 x 40 -> 448 x 448 (32 x 32 patches)
        #expect(result.tokenCounts == [128, 256])
        #expect(result.vectors.allSatisfy { $0.count == 1024 && abs($0.reduce(0) { $0 + $1 * $1 } - 1) < 1e-4 })
        let alone = try await service.embedImages([square])
        #expect(alone.vectors[0] == result.vectors[1])
        do {
            _ = try await service.embedImages([wide, Data([1, 2, 3])])
            Issue.record("accepted an undecodable image")
        } catch {
            #expect(error.reason == "image_decode_failed")
        }
    }

    @Test func videosGiveOneVectorOfSixteenFrames() async throws {
        let service = Self.service()
        let clip = try await Self.clip()
        let result = try await service.embedVideos([clip])
        // 96 x 64 -> 224 x 168 at 224 px: 16 x 12 patches, 48 merged tokens per frame
        #expect(result.tokenCounts == [16 * 48])
        #expect(result.vectors[0].count == 1024)
        var limits = ServiceLimits()
        limits.maxVideoBytes = clip.count - 1
        await #expect(throws: ServiceError.self) { try await Self.service(limits: limits).embedVideos([clip]) }
        do {
            _ = try await service.embedVideos([Data("not a video".utf8)])
            Issue.record("accepted a non-video")
        } catch {
            #expect(error.reason == "video_decode_failed")
        }
        do {
            _ = try await Self.service(vision: FakeClipstralVisionEncoder(supportsVideo: false)).embedVideos([clip])
        } catch {
            #expect(error.reason == "videos_unavailable")
        }
    }

    @Test func openAIEndpointTakesImageAndVideoItems() async throws {
        let router = Self.router(Self.service())
        let png = Self.png(width: 64, height: 32), clip = try await Self.clip()
        let image = Self.item("image_url", "data:image/png;base64," + png.base64EncodedString())
        let video = Self.item("video_url", "data:video/mp4;base64," + clip.base64EncodedString())
        let (status, body) = await Self.call(router, "POST", "/v1/embeddings", JSONValue.object(["input": [image, image]]).jsonData())
        #expect(status == 200 && body["data"]?.arrayValue?.count == 2 && body["usage"]?["prompt_tokens"] == 256)
        let (videoStatus, videoBody) = await Self.call(router, "POST", "/v1/embeddings",
                                                       JSONValue.object(["input": [video]]).jsonData())
        #expect(videoStatus == 200 && at(videoBody["data"], 0)?["embedding"]?.arrayValue?.count == 1024)
        #expect(videoBody["usage"]?["prompt_tokens"] == 768)
        for (input, reason) in [
            ([image, video], "mixed_media"),
            ([Self.item("video_url", "https://example.com/a.mp4")], "invalid_video_url"),
            ([Self.item("video_url", "data:image/png;base64,AAAA")], "invalid_video_url"),
            ([["content": [["type": "video_url", "video_url": ["url": "data:video/mp4;base64,AAAA"]],
                           ["type": "video_url", "video_url": ["url": "data:video/mp4;base64,AAAA"]]]]], "invalid_video_item"),
        ] as [([JSONValue], String)] {
            let (code, error) = await Self.call(router, "POST", "/v1/embeddings", JSONValue.object(["input": .array(input)]).jsonData())
            #expect(code == 400 && error["error"]?["code"]?.stringValue == reason, "\(reason): \(error)")
        }
        var limits = ServiceLimits()
        limits.maxVideoBytes = 1000
        let (tooLarge, error) = await Self.call(Self.router(Self.service(limits: limits)), "POST", "/v1/embeddings",
                                                JSONValue.object(["input": [video]]).jsonData())
        #expect(tooLarge == 413 && error["error"]?["code"] == "video_too_large")
        // EmbeddingGemma 2 keeps its contract: a video item is not an image item.
        do {
            _ = try EmbeddingsRequest.parse(JSONValue.object(["input": [video]]).jsonData(), modelID: .embeddingGemma2)
            Issue.record("embeddinggemma-2 accepted a video item")
        } catch {
            #expect(error.reason == "invalid_image_item")
        }
    }

    @Test func modelsReportImagesAndSixteenFrameVideos() async throws {
        let (_, body) = await Self.call(Self.router(Self.service()), "GET", "/v1/models", Data())
        let model = try #require(at(body["data"], 0))
        #expect(model["image_preprocessing"] == "clipstral-keep-ratio-448")
        #expect(model["max_image_tokens"] == 256 && model["max_images"] == 8)
        #expect(model["video"] == true && model["video_frames"] == 16 && model["max_videos"] == 8)
        #expect(model["max_video_bytes"] == .int(48 << 20))
        let (_, textOnly) = await Self.call(Self.router(Self.service(vision: nil)), "GET", "/v1/models", Data())
        #expect(at(textOnly["data"], 0)?["video"] == false && at(textOnly["data"], 0)?["max_images"] == 0)
    }

    @Test func toolsEmbedImagesVideosAndCompareAcrossModalities() async throws {
        let service = Self.service()
        let names = Tools.definitions(for: .mistralMultimodalEmbed).compactMap { $0["name"]?.stringValue }
        #expect(names == ["embed_text", "embed_image", "embed_video", "similarity"])
        #expect(!Tools.definitions(for: .embeddingGemma2).contains { $0["name"] == "embed_video" })
        let clip = try await Self.clip(), png = Self.png(width: 50, height: 70)
        let stdio = ToolContext(service: service, allowPaths: true), http = ToolContext(service: service, allowPaths: false)
        let video = try JSONValue.parse(try await Tools.call("embed_video", arguments: ["data": .string(clip.base64EncodedString())], context: http).jsonData())
        #expect(at(video["data"], 0)?["embedding"]?.arrayValue?.count == 1024 && video["dimensions"] == 1024)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("clipstral-\(UUID().uuidString).\(ClipstralVideo.fileExtension(of: clip))")
        try clip.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        let fromPath = try JSONValue.parse(try await Tools.call("embed_video", arguments: ["path": .string(file.path)], context: stdio).jsonData())
        #expect(at(fromPath["data"], 0)?["embedding"] == at(video["data"], 0)?["embedding"])
        do {
            _ = try await Tools.call("embed_video", arguments: ["path": .string(file.path)], context: http)
            Issue.record("read a path over HTTP")
        } catch {
            #expect(error.reason == "path_not_allowed")
        }
        let similarity = try await Tools.call("similarity", arguments: [
            "a": "a grey square", "b_video": .string(clip.base64EncodedString()),
        ], context: http)
        #expect(similarity["cosine"]?.doubleValue != nil && at(similarity["tokens"], 1) == 768)
        let images = try await Tools.call("similarity", arguments: [
            "a_image": .string(png.base64EncodedString()), "b_video_path": .string(file.path),
        ], context: stdio)
        #expect(images["dimensions"] == 1024)
        // QUERY /embed_video takes the raw bytes as the body.
        let (status, body) = await Self.call(Self.router(service), "QUERY", "/embed_video?format=json", clip, type: "video/mp4")
        #expect(status == 200 && at(body["data"], 0)?["embedding"] == at(video["data"], 0)?["embedding"])
        let (gemma, error) = await Self.call(
            Router(state: ServerState(.ready(EmbeddingService(tokenizer: ByteTokenizer(), runtime: FakeRuntime.make(maxTokens: 2048)))),
                   modelName: "embeddinggemma-2"),
            "QUERY", "/embed_video?format=json", clip, type: "video/mp4")
        #expect(gemma == 400 && error["reason"] == "videos_unsupported")
    }
}
