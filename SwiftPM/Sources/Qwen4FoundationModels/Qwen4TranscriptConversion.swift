import CoreGraphics
import CoreImage
import Foundation
import FoundationModels
import ImageIO
import Qwen4HybridKit
import UniformTypeIdentifiers

/// Converts a `FoundationModels.LanguageModelExecutorGenerationRequest` into Qwen4's exact
/// ChatML prompt string (deterministic sorted JSON keys so `Qwen4HybridSession.generateServerTurn`
/// hits 100% KV/GDN prefix reuse across multi-turn agent tool loops) plus extracted image bytes.
@available(macOS 27.2, iOS 27.2, *)
public struct Qwen4TranscriptConversion: Sendable {
    public let promptText: String
    public let toolsJSON: String?
    public let images: [Data]
    public let effort: String
    public let startsInsideThink: Bool
    public let expectsStructuredJSON: Bool

    static func make(
        _ request: LanguageModelExecutorGenerationRequest,
        store: Qwen4SessionStore,
        reasoningEffort: String
    ) async throws -> Qwen4TranscriptConversion {
        let expectsStructured = request.schema != nil
        // Disable tools when guided structured output is requested (matches FoundationModels contract).
        let toolsJSON: String?
        if !expectsStructured, !request.enabledToolDefinitions.isEmpty {
            let toolObjects = try request.enabledToolDefinitions.map { try Self.toolSpecObject($0) }
            toolsJSON = try Self.deterministicJSONString(toolObjects)
        } else {
            toolsJSON = nil
        }

        var messages: [[String: Any]] = []
        var images: [Data] = []
        var lastTurnID: String?
        var lastWasReply = false
        var pendingReasoning = ""

        for entry in request.transcript {
            switch entry {
            case .instructions(let instructions):
                let text = Self.plainText(of: instructions.segments, separator: "\n")
                if !text.isEmpty {
                    messages.append(["role": "system", "content": text])
                }
                lastTurnID = nil
                lastWasReply = false
                pendingReasoning = ""

            case .prompt(let prompt):
                let (userText, promptImages) = try Self.extractUserSegments(
                    prompt.segments, format: prompt.responseFormat, entry: entry)
                images.append(contentsOf: promptImages)
                messages.append(["role": "user", "content": userText])
                lastTurnID = nil
                lastWasReply = false
                pendingReasoning = ""

            case .reasoning(let reasoning):
                let thought = Self.plainText(of: reasoning.segments)
                if !thought.isEmpty {
                    pendingReasoning = pendingReasoning.isEmpty ? thought : (pendingReasoning + "\n" + thought)
                }

            case .response(let response):
                let text = Self.plainText(of: response.segments)
                var matched: Qwen4TurnRecord?
                for key in Self.replyKeys(text) where matched == nil {
                    matched = await store.turn(forKey: key)
                }
                if let turn = matched {
                    messages.append(Self.assistantDict(from: turn))
                    lastTurnID = turn.id
                } else {
                    var dict: [String: Any] = ["role": "assistant", "content": text]
                    if !pendingReasoning.isEmpty {
                        dict["reasoning_content"] = pendingReasoning
                    }
                    messages.append(dict)
                    lastTurnID = nil
                }
                pendingReasoning = ""
                lastWasReply = true

            case .toolCalls(let calls):
                let ids = calls.map(\.id)
                if let firstID = ids.first, let turn = await store.turn(forKey: firstID) {
                    if lastTurnID != turn.id {
                        messages.append(Self.assistantDict(from: turn))
                    }
                    lastTurnID = turn.id
                } else {
                    let callDicts: [[String: Any]] = calls.map { call in
                        [
                            "id": call.id,
                            "type": "function",
                            "function": [
                                "name": call.toolName,
                                "arguments": call.arguments.jsonString,
                            ],
                        ]
                    }
                    if lastWasReply, lastTurnID == nil,
                        var last = messages.last,
                        (last["role"] as? String) == "assistant",
                        last["tool_calls"] == nil
                    {
                        last["tool_calls"] = callDicts
                        messages[messages.count - 1] = last
                    } else {
                        var dict: [String: Any] = [
                            "role": "assistant",
                            "content": "",
                            "tool_calls": callDicts,
                        ]
                        if !pendingReasoning.isEmpty {
                            dict["reasoning_content"] = pendingReasoning
                        }
                        messages.append(dict)
                    }
                    lastTurnID = nil
                }
                pendingReasoning = ""
                lastWasReply = false

            case .toolOutput(let output):
                messages.append([
                    "role": "tool",
                    "tool_call_id": output.id,
                    "content": Self.plainText(of: output.segments),
                ])
                lastTurnID = nil
                lastWasReply = false
                pendingReasoning = ""

            case .data:
                continue

            @unknown default:
                continue
            }
        }

        // When a structured schema is requested on the request itself (and not already injected via prompt format),
        // append a strict JSON-only schema instruction to the last user message.
        if let schema = request.schema {
            let schemaJSON = try Self.normalizedSchemaJSON(schema)
            let suffix =
                "\n\nRespond with ONLY a single valid JSON object (no markdown fences, no extra text) "
                + "matching this JSON schema:\n\(schemaJSON)"
            if var last = messages.last, (last["role"] as? String) == "user",
                let existing = last["content"] as? String,
                !existing.contains(schemaJSON)
            {
                last["content"] = existing + suffix
                messages[messages.count - 1] = last
            } else if messages.isEmpty || (messages.last?["role"] as? String) != "user" {
                messages.append(["role": "user", "content": suffix.trimmingCharacters(in: .whitespacesAndNewlines)])
            }
        }

        let messagesJSON = try Self.deterministicJSONString(messages)
        let effort = Qwen4ChatTemplate.normalizedEffort(
            enabled: reasoningEffort != "off",
            requested: reasoningEffort
        )
        guard
            let promptText = Qwen4ChatTemplate.render(
                messagesJSON: messagesJSON,
                toolsJSON: toolsJSON,
                effort: effort,
                preserveThinking: true,
                addGenerationPrompt: true
            )
        else {
            throw Qwen4EngineError.loadFailed("Failed to render Qwen4 ChatML transcript.")
        }

        return Qwen4TranscriptConversion(
            promptText: promptText,
            toolsJSON: toolsJSON,
            images: images,
            effort: effort,
            startsInsideThink: effort != "off",
            expectsStructuredJSON: expectsStructured
        )
    }

    /// Pure testable helper that renders normalized OpenAI-style messages + tools JSON into Qwen4 ChatML.
    public static func renderChatML(
        messagesJSON: String,
        toolsJSON: String? = nil,
        reasoningEffort: String = "medium"
    ) -> String? {
        let effort = Qwen4ChatTemplate.normalizedEffort(
            enabled: reasoningEffort != "off",
            requested: reasoningEffort
        )
        return Qwen4ChatTemplate.render(
            messagesJSON: messagesJSON,
            toolsJSON: toolsJSON,
            effort: effort,
            preserveThinking: true,
            addGenerationPrompt: true
        )
    }

    static func replyKeys(_ text: String) -> [String] {
        var keys = ["reply:" + text]
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.first == "{" || trimmed.first == "[",
            let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)),
            let data = try? JSONSerialization.data(
                withJSONObject: obj, options: [.sortedKeys, .withoutEscapingSlashes])
        {
            keys.append("json:" + String(decoding: data, as: UTF8.self))
        }
        return keys
    }

    private static func assistantDict(from turn: Qwen4TurnRecord) -> [String: Any] {
        var dict: [String: Any] = ["role": "assistant", "content": turn.content]
        if !turn.reasoning.isEmpty {
            dict["reasoning_content"] = turn.reasoning
        }
        if !turn.toolCalls.isEmpty {
            dict["tool_calls"] = turn.toolCalls.map { tc -> [String: Any] in
                [
                    "id": tc.id,
                    "type": "function",
                    "function": [
                        "name": tc.name,
                        "arguments": tc.argumentsJSON,
                    ],
                ]
            }
        }
        return dict
    }

    private static func extractUserSegments(
        _ segments: [Transcript.Segment],
        format: Transcript.ResponseFormat?,
        entry: Transcript.Entry
    ) throws -> (String, [Data]) {
        var parts: [String] = []
        var images: [Data] = []
        for segment in segments {
            switch segment {
            case .text(let t):
                parts.append(t.content)
            case .structure(let s):
                parts.append(s.content.jsonString)
            case .attachment(let attachment):
                switch attachment.content {
                case .image(let image):
                    if let data = Self.encodeImageData(image) {
                        images.append(data)
                        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                    }
                case .data(let dataAttachment):
                    if dataAttachment.contentType.conforms(to: .image) {
                        images.append(dataAttachment.content)
                        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                    } else {
                        throw LanguageModelError.unsupportedTranscriptContent(
                            .init(
                                unsupportedContent: [entry],
                                debugDescription:
                                    "Qwen4-35B-A3B supports text and image attachments, not \(dataAttachment.contentType.identifier)."
                            ))
                    }
                @unknown default:
                    throw LanguageModelError.unsupportedTranscriptContent(
                        .init(
                            unsupportedContent: [entry],
                            debugDescription: "Unsupported attachment kind for Qwen4-35B-A3B."
                        ))
                }
            @unknown default:
                continue
            }
        }
        if let format, case .schema(let schema) = format.kind {
            let schemaJSON = try Self.normalizedSchemaJSON(schema)
            parts.append(
                "\n\nRespond with ONLY a single valid JSON object (no markdown fences, no extra text) "
                + "matching this JSON schema:\n\(schemaJSON)")
        }
        return (parts.joined(), images)
    }

    private static func encodeImageData(_ image: Transcript.ImageAttachment) -> Data? {
        if let url = image.url, url.isFileURL, image.orientation == .up,
            let raw = try? Data(contentsOf: url)
        {
            return raw
        }
        var cg = image.cgImage
        if image.orientation != .up {
            let ci = image.ciImage.oriented(image.orientation)
            if let upright = CIContext().createCGImage(ci, from: ci.extent) {
                cg = upright
            }
        }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cg, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }

    private static func plainText(of segments: [Transcript.Segment], separator: String = "") -> String {
        segments.compactMap { seg -> String? in
            switch seg {
            case .text(let t): return t.content
            case .structure(let s): return s.content.jsonString
            default: return nil
            }
        }.joined(separator: separator)
    }

    private static func toolSpecObject(_ def: Transcript.ToolDefinition) throws -> [String: Any] {
        let paramsData = try JSONEncoder().encode(def.parameters)
        let paramsObj = (try? JSONSerialization.jsonObject(with: paramsData)) ?? [String: Any]()
        return [
            "type": "function",
            "function": [
                "name": def.name,
                "description": def.description,
                "parameters": paramsObj,
            ],
        ]
    }

    static func normalizedSchemaJSON(_ schema: GenerationSchema) throws -> String {
        let data = try JSONEncoder().encode(schema)
        let obj = try JSONSerialization.jsonObject(with: data)
        return try deterministicJSONString(obj)
    }

    private static func deterministicJSONString(_ obj: Any) throws -> String {
        let data = try JSONSerialization.data(
            withJSONObject: obj, options: [.sortedKeys, .withoutEscapingSlashes])
        return String(decoding: data, as: UTF8.self)
    }
}
