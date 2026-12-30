import Foundation
import Qwen4FoundationModels
import Qwen4HybridKit
import Testing

@Suite("Qwen4FoundationModels bridge")
struct Qwen4FoundationModelsTests {
    @Test func streamParserSplitsThinkingContentAndXMLToolCall() {
        let toolsJSON = """
            [{"type":"function","function":{"name":"run_python","description":"Run Python","parameters":{"type":"object","properties":{"code":{"type":"string"},"timeout":{"type":"integer"}},"required":["code"]}}}]
            """
        var parser = Qwen4StreamParser(toolsJSON: toolsJSON, startsInsideThink: true)
        let chunks = [
            "Let me ",
            "calculate primes.</thi",
            "nk>\nHere is the script:",
            "<tool_call>\n<function=run_python>\n<parameter=code>\nprint(2+2)\n</parameter>\n",
            "<parameter=timeout>\n15\n</parameter>\n</function>\n</tool_call>",
        ]
        var events: [Qwen4StreamEvent] = []
        for c in chunks {
            events.append(contentsOf: parser.push(c))
        }
        events.append(contentsOf: parser.finish(truncated: false))

        #expect(parser.accumulatedReasoning == "Let me calculate primes.")
        #expect(parser.accumulatedText.contains("Here is the script:"))
        #expect(parser.completeCalls.count == 1)
        #expect(parser.completeCalls.first?.name == "run_python")
        let args = parser.completeCalls.first?.argumentsJSON ?? ""
        #expect(args.contains("print(2+2)"))
        #expect(args.contains("\"timeout\": 15") || args.contains("\"timeout\":15"))
        #expect(events.contains { if case .reasoning = $0 { return true }; return false })
        #expect(events.contains { if case .toolCallDelta = $0 { return true }; return false })
    }

    @Test func streamParserHandlesNoThinkMode() {
        var parser = Qwen4StreamParser(toolsJSON: nil, startsInsideThink: false)
        var events = parser.push("Direct answer 42.")
        events.append(contentsOf: parser.finish(truncated: false))
        #expect(parser.accumulatedReasoning.isEmpty)
        #expect(parser.accumulatedText == "Direct answer 42.")
        #expect(parser.completeCalls.isEmpty)
    }

    @Test func extractJSONObjectStripsMarkdownFences() {
        let fenced = """
            ```json
            {"answer": "ok", "sources": ["note-1"]}
            ```
            """
        #expect(Qwen4StreamParser.extractJSONObject(from: fenced) == #"{"answer": "ok", "sources": ["note-1"]}"#)
    }

    @available(macOS 27.2, iOS 27.2, *)
    @Test func chatMLRenderingIsDeterministicAcrossMultiTurnPrefix() {
        let tools = #"[{"function":{"description":"Search notes","name":"search_notes","parameters":{"properties":{"query":{"type":"string"}},"required":["query"],"type":"object"}},"type":"function"}]"#
        let turn1 = #"[{"content":"You are helpful.","role":"system"},{"content":"When is launch?","role":"user"}]"#
        let turn2 = """
            [
              {"content":"You are helpful.","role":"system"},
              {"content":"When is launch?","role":"user"},
              {"content":"","reasoning_content":"Check notes.","role":"assistant","tool_calls":[{"function":{"arguments":"{\\"query\\":\\"launch\\"}","name":"search_notes"},"id":"call_1","type":"function"}]},
              {"content":"Launch is June 10.","role":"tool","tool_call_id":"call_1"}
            ]
            """
        let p1 = Qwen4TranscriptConversion.renderChatML(
            messagesJSON: turn1, toolsJSON: tools, reasoningEffort: "medium")
        let p2 = Qwen4TranscriptConversion.renderChatML(
            messagesJSON: turn2, toolsJSON: tools, reasoningEffort: "medium")
        #expect(p1 != nil)
        #expect(p2 != nil)
        if let p1, let p2 {
            // Strip the generation prompt tail from turn 1; turn 2 must start with the exact same prefix!
            let generationTail = "<|im_start|>assistant\n<think>"
            let prefix1 = p1.hasSuffix(generationTail) ? String(p1.dropLast(generationTail.count)) : p1
            #expect(p2.hasPrefix(prefix1))
        }
    }

    @Test func hardwareInfoReportsCurrentMachine() {
        let hw = Qwen4HardwareInfo.current()
        #expect(!hw.chipName.isEmpty)
        #expect(hw.physicalRamGB > 0)
    }
}
