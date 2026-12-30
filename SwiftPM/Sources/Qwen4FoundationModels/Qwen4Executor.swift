import Foundation
import FoundationModels
import Qwen4HybridKit

/// `FoundationModels.LanguageModelExecutor` backed by `Qwen4Engine` (CoreAI ANE + Metal 4 NAX).
@available(macOS 27.2, iOS 27.2, *)
public struct Qwen4Executor: LanguageModelExecutor {
    public typealias Model = Qwen4LanguageModel

    public struct Configuration: Hashable, Sendable {
        public var engine: Qwen4Configuration
        /// Fallback completion token cap when `GenerationOptions.maximumResponseTokens` is nil.
        public var maximumResponseTokens: Int

        public init(engine: Qwen4Configuration, maximumResponseTokens: Int = 2_048) {
            self.engine = engine
            self.maximumResponseTokens = maximumResponseTokens
        }
    }

    let configuration: Configuration

    public init(configuration: Configuration) throws {
        self.configuration = configuration
    }

    public func prewarm(model: Qwen4LanguageModel, transcript: Transcript) {
        let engineConfig = configuration.engine
        Task {
            _ = try? await Qwen4SessionStore.shared.engine(for: engineConfig)
        }
    }

    public nonisolated(nonsending) func respond(
        to request: LanguageModelExecutorGenerationRequest,
        model: Qwen4LanguageModel,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let store = Qwen4SessionStore.shared
        let engineConfig = configuration.engine
        let conversion = try await Qwen4TranscriptConversion.make(
            request,
            store: store,
            reasoningEffort: engineConfig.reasoningEffort
        )
        let sampling = Self.sampling(from: request.generationOptions)
        let maxNewTokens = request.generationOptions.maximumResponseTokens ?? configuration.maximumResponseTokens

        let turnResult: Qwen4TurnResult
        let finalReasoning: String
        let finalText: String
        let finalCalls: [Qwen4ParsedToolCall]

        do {
            (turnResult, finalReasoning, finalText, finalCalls) = try await store.withEngine(
                for: engineConfig
            ) { engine in
                let box = StreamStateBox(
                    parser: Qwen4StreamParser(
                        toolsJSON: conversion.toolsJSON,
                        startsInsideThink: conversion.startsInsideThink),
                    bufferStructuredText: conversion.expectsStructuredJSON
                )

                let res = try await engine.generateTurn(
                    promptText: conversion.promptText,
                    images: conversion.images,
                    maxNewTokens: maxNewTokens,
                    sampling: sampling,
                    stopSequences: ["<|im_end|>"],
                    thinkingBudget: engineConfig.defaultThinkingBudget,
                    enableMTP: engineConfig.enableMTP,
                    onDelta: { delta in
                        let pending = box.push(delta)
                        if !pending.isEmpty {
                            Task {
                                await Self.forward(pending, to: channel)
                            }
                        }
                    }
                )

                let truncated = !res.hitEog && !res.stoppedBySeq
                let tailEvents = box.finish(truncated: truncated)
                await Self.forward(tailEvents, to: channel)

                let snapshot = box.snapshot()
                if conversion.expectsStructuredJSON {
                    let cleaned = Qwen4StreamParser.extractJSONObject(from: snapshot.text)
                    await channel.send(
                        .response(action: .appendText(cleaned, tokenCount: max(1, res.completionTokens))))
                    return (res, snapshot.reasoning, cleaned, [])
                }
                return (res, snapshot.reasoning, snapshot.text, snapshot.calls)
            }
        } catch let err as Qwen4EngineError {
            switch err {
            case .contextSizeExceeded(let promptTokens, let limit):
                throw LanguageModelError.contextSizeExceeded(
                    .init(
                        contextSize: limit,
                        tokenCount: promptTokens,
                        debugDescription:
                            "Conversation is \(promptTokens) tokens, past Qwen4's \(limit)-token context limit."
                    ))
            case .cancelled:
                throw CancellationError()
            default:
                throw err
            }
        }

        // Remember the exact generated turn so multi-turn transcripts preserve KV/GDN prefix reuse.
        let turnID = UUID().uuidString
        let record = Qwen4TurnRecord(
            id: turnID,
            reasoning: finalReasoning,
            content: finalText,
            toolCalls: finalCalls.map { ($0.id, $0.name, $0.argumentsJSON) }
        )
        var keys = finalCalls.map(\.id)
        if !finalText.isEmpty {
            keys.append(contentsOf: Qwen4TranscriptConversion.replyKeys(finalText))
        }
        await store.remember(turn: record, keys: keys)
        await store.record(timings: turnResult)

        let input = LanguageModelExecutorGenerationChannel.Usage.Input(
            totalTokenCount: turnResult.promptTokens,
            cachedTokenCount: turnResult.reusedTokens
        )
        let output = LanguageModelExecutorGenerationChannel.Usage.Output(
            totalTokenCount: turnResult.completionTokens,
            reasoningTokenCount: max(0, finalReasoning.count / 4)
        )
        if finalCalls.isEmpty {
            await channel.send(.response(action: .updateUsage(input: input, output: output)))
        } else {
            await channel.send(.toolCalls(action: .updateUsage(input: input, output: output)))
        }
    }

    private static func forward(
        _ events: [Qwen4StreamEvent],
        to channel: LanguageModelExecutorGenerationChannel
    ) async {
        for event in events {
            switch event {
            case .reasoning(let text):
                await channel.send(.reasoning(action: .appendText(text, tokenCount: 1)))
            case .text(let text):
                await channel.send(.response(action: .appendText(text, tokenCount: 1)))
            case .toolCallDelta(_, let id, let name, let argsDelta):
                let callID = id ?? "call_\(UUID().uuidString.prefix(8).lowercased())"
                await channel.send(
                    .toolCalls(
                        action: .toolCall(
                            id: callID,
                            name: name ?? "",
                            action: .appendArguments(argsDelta, tokenCount: 1)
                        )))
            }
        }
    }

    static func sampling(from options: GenerationOptions) -> SamplingParams {
        var params = SamplingParams()
        if let temp = options.temperature {
            params.temperature = Float(max(0, min(temp, 2.0)))
        }
        if let sampling = options.samplingMode {
            switch sampling.kind {
            case .greedy:
                params.temperature = 0
            case .randomTopK(let k, let seed):
                params.topK = Int32(max(1, min(k, 256)))
                if let seed { params.seed = seed }
                if params.temperature <= 0 { params.temperature = 0.7 }
            case .randomProbabilityThreshold(let p, let seed):
                params.topP = Float(max(0.01, min(p, 1.0)))
                if let seed { params.seed = seed }
                if params.temperature <= 0 { params.temperature = 0.7 }
            @unknown default:
                break
            }
        }
        return params
    }
}

/// Thread-safe accumulator bridging synchronous `onDelta` callbacks from `Qwen4Engine` to
/// `LanguageModelExecutorGenerationChannel`, preserving call IDs/names across deltas.
private final class StreamStateBox: @unchecked Sendable {
    private let lock = NSLock()
    private var parser: Qwen4StreamParser
    private let bufferStructuredText: Bool
    private var callMetaByIndex: [Int: (id: String, name: String)] = [:]

    init(parser: Qwen4StreamParser, bufferStructuredText: Bool) {
        self.parser = parser
        self.bufferStructuredText = bufferStructuredText
    }

    func push(_ delta: String) -> [Qwen4StreamEvent] {
        lock.lock()
        defer { lock.unlock() }
        return normalize(parser.push(delta))
    }

    func finish(truncated: Bool) -> [Qwen4StreamEvent] {
        lock.lock()
        defer { lock.unlock() }
        return normalize(parser.finish(truncated: truncated))
    }

    func snapshot() -> (reasoning: String, text: String, calls: [Qwen4ParsedToolCall]) {
        lock.lock()
        defer { lock.unlock() }
        return (parser.accumulatedReasoning, parser.accumulatedText, parser.completeCalls)
    }

    private func normalize(_ raw: [Qwen4StreamEvent]) -> [Qwen4StreamEvent] {
        var out: [Qwen4StreamEvent] = []
        for event in raw {
            switch event {
            case .reasoning:
                out.append(event)
            case .text:
                // When returning schema-constrained JSON, buffer text so fences can be stripped cleanly.
                if !bufferStructuredText {
                    out.append(event)
                }
            case .toolCallDelta(let idx, let id, let name, let argsDelta):
                let existing = callMetaByIndex[idx]
                let resolvedID = id ?? existing?.id ?? "call_\(UUID().uuidString.prefix(8).lowercased())"
                let resolvedName = name ?? existing?.name ?? ""
                callMetaByIndex[idx] = (resolvedID, resolvedName)
                out.append(
                    .toolCallDelta(
                        index: idx,
                        id: resolvedID,
                        name: resolvedName,
                        argumentsDelta: argsDelta
                    ))
            }
        }
        return out
    }
}
