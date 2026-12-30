import Foundation
import Qwen4HybridKit

/// Events produced incrementally from raw Qwen4 model token deltas.
public enum Qwen4StreamEvent: Sendable, Equatable {
    case reasoning(String)
    case text(String)
    case toolCallDelta(index: Int, id: String?, name: String?, argumentsDelta: String)
}

/// Incremental state machine that splits Qwen4's `<think>…</think>` reasoning block from visible
/// assistant content and delegates post-thinking output to `Qwen4ToolStreamDecoder` for
/// schema-aware XML/JSON `<tool_call>` parsing.
public struct Qwen4StreamParser: Sendable {
    private enum ThinkPhase {
        case initial
        case insideThink
        case outsideThink
    }

    private var phase: ThinkPhase
    private var pending = ""
    private var toolDecoder: Qwen4ToolStreamDecoder
    public private(set) var accumulatedReasoning = ""
    public private(set) var accumulatedText = ""

    /// Creates a parser for one generation turn.
    /// - Parameters:
    ///   - toolsJSON: Optional OpenAI-style JSON array of tool specs for schema-aware argument coercion.
    ///   - startsInsideThink: `true` when Qwen4's generation prompt already opened `<think>` (i.e. reasoning effort != `"off"`).
    public init(toolsJSON: String? = nil, startsInsideThink: Bool = true) {
        self.phase = startsInsideThink ? .insideThink : .initial
        self.toolDecoder = Qwen4ToolStreamDecoder(toolsJSON: toolsJSON)
    }

    public var completeCalls: [Qwen4ParsedToolCall] {
        toolDecoder.completeCalls
    }

    public var wasToolCallCutOff: Bool {
        toolDecoder.wasCutOff
    }

    public mutating func push(_ delta: String) -> [Qwen4StreamEvent] {
        guard !delta.isEmpty else { return [] }
        var events: [Qwen4StreamEvent] = []
        pending += delta

        while !pending.isEmpty {
            switch phase {
            case .initial:
                if let startRange = pending.range(of: "<think>") {
                    let before = String(pending[..<startRange.lowerBound])
                    if !before.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        emitPostThink(before, into: &events)
                    }
                    pending.removeSubrange(..<startRange.upperBound)
                    phase = .insideThink
                    continue
                }
                let trimmed = pending.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty {
                    // Hold leading whitespace until we know whether `<think>` opens.
                    return events
                }
                if "<think>".hasPrefix(trimmed) {
                    return events
                }
                phase = .outsideThink
                let flush = pending
                pending = ""
                emitPostThink(flush, into: &events)

            case .insideThink:
                if let endRange = pending.range(of: "</think>") {
                    let thought = String(pending[..<endRange.lowerBound])
                    if !thought.isEmpty {
                        accumulatedReasoning += thought
                        events.append(.reasoning(thought))
                    }
                    pending.removeSubrange(..<endRange.upperBound)
                    // Strip a single leading newline immediately after `</think>`.
                    if pending.hasPrefix("\n") {
                        pending.removeFirst()
                    }
                    phase = .outsideThink
                    continue
                }
                let hold = Self.partialSuffixLength(pending, tag: "</think>")
                let safeCount = pending.count - hold
                if safeCount > 0 {
                    let splitIndex = pending.index(pending.startIndex, offsetBy: safeCount)
                    let thought = String(pending[..<splitIndex])
                    pending.removeSubrange(..<splitIndex)
                    accumulatedReasoning += thought
                    events.append(.reasoning(thought))
                }
                return events

            case .outsideThink:
                let chunk = pending
                pending = ""
                emitPostThink(chunk, into: &events)
            }
        }
        return events
    }

    public mutating func finish(truncated: Bool = false) -> [Qwen4StreamEvent] {
        var events: [Qwen4StreamEvent] = []
        if !pending.isEmpty {
            let tail = pending
            pending = ""
            switch phase {
            case .insideThink:
                accumulatedReasoning += tail
                events.append(.reasoning(tail))
            case .initial, .outsideThink:
                emitPostThink(tail, into: &events)
            }
        }
        let (content, deltas) = toolDecoder.finish(truncated: truncated)
        if !content.isEmpty {
            accumulatedText += content
            events.append(.text(content))
        }
        for d in deltas {
            events.append(
                .toolCallDelta(
                    index: d.index, id: d.id, name: d.name, argumentsDelta: d.argumentsDelta))
        }
        return events
    }

    private mutating func emitPostThink(_ text: String, into events: inout [Qwen4StreamEvent]) {
        guard !text.isEmpty else { return }
        let (content, deltas) = toolDecoder.push(text)
        if !content.isEmpty {
            accumulatedText += content
            events.append(.text(content))
        }
        for d in deltas {
            events.append(
                .toolCallDelta(
                    index: d.index, id: d.id, name: d.name, argumentsDelta: d.argumentsDelta))
        }
    }

    private static func partialSuffixLength(_ text: String, tag: String) -> Int {
        let maxLen = min(text.count, tag.count - 1)
        guard maxLen > 0 else { return 0 }
        for len in stride(from: maxLen, through: 1, by: -1) {
            if text.hasSuffix(String(tag.prefix(len))) {
                return len
            }
        }
        return 0
    }

    /// Strips optional markdown code fences around a JSON object/array returned for a schema-constrained turn.
    public static func extractJSONObject(from raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("```") {
            var lines = trimmed.components(separatedBy: "\n")
            if !lines.isEmpty { lines.removeFirst() }
            if let last = lines.last, last.trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                lines.removeLast()
            }
            let unfenced = lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !unfenced.isEmpty { return unfenced }
        }
        if let firstBrace = trimmed.firstIndex(of: "{"), let lastBrace = trimmed.lastIndex(of: "}"),
            firstBrace <= lastBrace
        {
            return String(trimmed[firstBrace...lastBrace])
        }
        return trimmed
    }
}
