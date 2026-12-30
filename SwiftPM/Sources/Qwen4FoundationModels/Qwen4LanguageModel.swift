import Foundation
import FoundationModels
import Qwen4HybridKit
import UniformTypeIdentifiers

/// Qwen4-35B-A3B on Apple Silicon (CoreAI ANE + Metal 4 NAX + NVMe SSD MoE) exposed as a
/// native `FoundationModels.LanguageModel` for `LanguageModelSession` and `OnDeviceAgents`.
@available(macOS 27.2, iOS 27.2, *)
public struct Qwen4LanguageModel: LanguageModel {
    public typealias Executor = Qwen4Executor

    public var executorConfiguration: Qwen4Executor.Configuration

    public init(
        configuration: Qwen4Configuration = Qwen4Configuration(),
        maximumResponseTokens: Int = 2_048
    ) {
        self.executorConfiguration = Qwen4Executor.Configuration(
            engine: configuration,
            maximumResponseTokens: maximumResponseTokens
        )
    }

    public var capabilities: LanguageModelCapabilities {
        if executorConfiguration.engine.enableVision {
            LanguageModelCapabilities([.toolCalling, .guidedGeneration, .reasoning, .vision])
        } else {
            LanguageModelCapabilities([.toolCalling, .guidedGeneration, .reasoning])
        }
    }

    public nonisolated(nonsending) func supportsDataAttachmentType(_ type: UTType) async throws -> Bool {
        executorConfiguration.engine.enableVision && type.conforms(to: .image)
    }

    /// Loads the CoreAI + Metal 4 hybrid engine now instead of lazily on the first request.
    public func load(onStatus: (@Sendable (String) -> Void)? = nil) async throws {
        _ = try await Qwen4SessionStore.shared.engine(
            for: executorConfiguration.engine, onStatus: onStatus)
    }

    /// Unloads the engine and releases wired/mapped SLRU memory back to the OS.
    public func unload() async {
        await Qwen4SessionStore.shared.unload(executorConfiguration.engine)
    }

    public func isLoaded() async -> Bool {
        await Qwen4SessionStore.shared.isLoaded(for: executorConfiguration.engine)
    }

    public func lastTimings() async -> Qwen4TurnResult? {
        await Qwen4SessionStore.shared.lastTimings()
    }
}
