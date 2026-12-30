import CoreAI
import Foundation

// MARK: - Public Hardware Profile

/// Hardware capability summary for running Qwen4-35B-A3B on Apple Silicon.
public struct Qwen4HardwareInfo: Sendable, Equatable {
    public let chipName: String
    public let archRaw: String
    public let isSupported: Bool
    public let isMac: Bool
    public let hasMetalNax: Bool
    public let physicalRamGB: Double
    public let gpuEngineLabel: String
    public let recommendedContextTokens: Int
    public let recommendedExpertCacheMiB: Int
    public let recommendedQuantization: Qwen4Quantization
    public let unsupportedReason: String?

    public static func current() -> Qwen4HardwareInfo {
        #if targetEnvironment(simulator)
        return Qwen4HardwareInfo(
            chipName: "iOS Simulator",
            archRaw: "simulator",
            isSupported: false,
            isMac: false,
            hasMetalNax: false,
            physicalRamGB: Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0,
            gpuEngineLabel: "Unavailable",
            recommendedContextTokens: 0,
            recommendedExpertCacheMiB: 0,
            recommendedQuantization: .iq2_s,
            unsupportedReason: "Qwen4-35B-A3B requires CoreAI ANE and Metal 4 on a physical device or Apple Silicon Mac."
        )
        #else
        let hw = HardwareProfile.current()
        let recCtx: Int = hw.isMac ? (hw.physicalRamGB >= 32 ? 65_536 : 32_768) : 32_768
        let recQuant: Qwen4Quantization =
            hw.isMac && hw.physicalRamGB >= 48 ? .q4_k_s
            : (hw.isMac && hw.physicalRamGB >= 32 ? .iq3_xxs : .iq2_s)
        let reason: String? =
            hw.isSupported
            ? nil
            : "\(hw.displayName) (\(String(format: "%.0f", hw.physicalRamGB)) GB RAM) is not supported for Qwen4-35B-A3B CoreAI/Metal 4 execution."
        return Qwen4HardwareInfo(
            chipName: hw.displayName,
            archRaw: hw.archRaw,
            isSupported: hw.isSupported,
            isMac: hw.isMac,
            hasMetalNax: hw.hasMetalNax,
            physicalRamGB: hw.physicalRamGB,
            gpuEngineLabel: hw.gpuEngineLabel,
            recommendedContextTokens: recCtx,
            recommendedExpertCacheMiB: hybridDefaultExpertCapMiB,
            recommendedQuantization: recQuant,
            unsupportedReason: reason
        )
        #endif
    }
}

// MARK: - Quantization & Configuration

/// Routed MoE quantization tier for Qwen4-35B-A3B.
public enum Qwen4Quantization: String, CaseIterable, Sendable, Hashable {
    case iq2_s
    case iq3_xxs
    case q4_k_s

    public var displayName: String {
        switch self {
        case .iq2_s: "IQ2_S (2.75 bpw)"
        case .iq3_xxs: "IQ3_XXS (3.2 bpw)"
        case .q4_k_s: "Q4_K_S (4.5 bpw)"
        }
    }

    /// Approximate total on-disk footprint (MoE GGUF + IQ4_NL Engram PLE + Q4_K MTP5 + CoreAI ANE).
    public var approxDownloadBytes: Int64 {
        switch self {
        case .iq2_s: 28_400_000_000
        case .iq3_xxs: 30_800_000_000
        case .q4_k_s: 36_200_000_000
        }
    }

    var internalTier: ModelPrecisionTier {
        switch self {
        case .iq2_s: .iq2_s
        case .iq3_xxs: .iq3_xxs
        case .q4_k_s: .q4_k_s
        }
    }
}

/// Configuration for a `Qwen4Engine` instance.
public struct Qwen4Configuration: Hashable, Sendable {
    public var weightsDirectory: URL
    public var quantization: Qwen4Quantization
    public var contextLimit: Int
    /// Optional override for the Metal SLRU expert cache size in MiB (`nil` uses `HardwareProfile` default).
    public var expertCacheMiB: Int?
    public var enableMTP: Bool
    public var enableVision: Bool
    /// Default reasoning budget in tokens (`0` disables `<think>` forcing, `> 0` caps thinking tokens).
    public var defaultThinkingBudget: Int
    /// Reasoning effort passed to Qwen4's ChatML system header (`"off"`, `"low"`, `"medium"`, `"high"`).
    public var reasoningEffort: String

    public init(
        weightsDirectory: URL = Qwen4Configuration.defaultWeightsDirectory,
        quantization: Qwen4Quantization = .iq2_s,
        contextLimit: Int = 32_768,
        expertCacheMiB: Int? = nil,
        enableMTP: Bool = true,
        enableVision: Bool = true,
        defaultThinkingBudget: Int = 0,
        reasoningEffort: String = "medium"
    ) {
        self.weightsDirectory = weightsDirectory
        self.quantization = quantization
        self.contextLimit = contextLimit
        self.expertCacheMiB = expertCacheMiB
        self.enableMTP = enableMTP
        self.enableVision = enableVision
        self.defaultThinkingBudget = defaultThinkingBudget
        self.reasoningEffort = reasoningEffort
    }

    public static var defaultWeightsDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "Qwen4Hybrid", directoryHint: .isDirectory)
    }
}

// MARK: - Turn Result & Errors

/// Performance and completion metrics from a single `Qwen4Engine.generateTurn` call.
public struct Qwen4TurnResult: Sendable {
    public let fullText: String
    public let promptTokens: Int
    public let prefilledTokens: Int
    public let reusedTokens: Int
    public let completionTokens: Int
    public let prefillSeconds: Double
    public let prefillTps: Double
    public let decodeSeconds: Double
    public let decodeTps: Double
    public let decodeCycles: Int
    public let mtpTokPerCyc: Double
    public let slruHitPct: Double
    public let ctxUsed: Int
    public let hitEog: Bool
    public let stoppedBySeq: Bool
    public let loopStoppedPeriod: Int
}

public enum Qwen4EngineError: Error, LocalizedError, Sendable {
    case unsupportedHardware(String)
    case weightsNotDownloaded(URL)
    case contextSizeExceeded(promptTokens: Int, contextLimit: Int)
    case loadFailed(String)
    case downloadFailed(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .unsupportedHardware(let reason):
            reason
        case .weightsNotDownloaded(let dir):
            "Qwen4-35B-A3B weights are not downloaded in \(dir.path)."
        case .contextSizeExceeded(let promptTokens, let limit):
            "Prompt is \(promptTokens) tokens, exceeding Qwen4's \(limit)-token context limit."
        case .loadFailed(let detail):
            "Failed to load Qwen4-35B-A3B: \(detail)"
        case .downloadFailed(let detail):
            "Failed to download Qwen4-35B-A3B weights: \(detail)"
        case .cancelled:
            "Qwen4-35B-A3B operation was cancelled."
        }
    }
}

// MARK: - Public ChatML Template & Tool-Call Stream Bridge

/// Public delta emitted by `Qwen4ToolStreamDecoder`.
public struct Qwen4ParsedToolDelta: Sendable {
    public let index: Int
    public let id: String?
    public let name: String?
    public let argumentsDelta: String
}

/// Public completed tool call parsed by `Qwen4ToolStreamDecoder`.
public struct Qwen4ParsedToolCall: Sendable {
    public let id: String
    public let name: String
    public let argumentsJSON: String
}

/// Public facade over `Qwen4Template` ChatML formatting and incremental XML/JSON tool-call decoding.
public enum Qwen4ChatTemplate {
    /// Renders an OpenAI-style JSON array of `messages` and optional `tools` into Qwen4's exact
    /// ChatML prompt string (deterministic key ordering for exact KV/GDN prefix reuse).
    public static func render(
        messagesJSON: String,
        toolsJSON: String?,
        effort: String = "medium",
        preserveThinking: Bool = true,
        addGenerationPrompt: Bool = true
    ) -> String? {
        guard let msgObj = OrderedJSON.parse(messagesJSON), let messages = msgObj.arrayValue else {
            return nil
        }
        let tools: [OrderedJSON]? = toolsJSON.flatMap { OrderedJSON.parse($0)?.arrayValue }
        return Qwen4Template.render(
            messages: messages,
            tools: tools,
            effort: effort,
            preserveThinking: preserveThinking,
            addGenerationPrompt: addGenerationPrompt
        )
    }

    public static func normalizedEffort(enabled: Bool, requested: String?) -> String {
        Qwen4Template.effort(enabled: enabled, requested: requested)
    }
}

/// Public incremental parser that splits assistant text (after `</think>`) into visible text
/// and schema-coerced tool-call deltas.
public struct Qwen4ToolStreamDecoder: Sendable {
    private var inner: Qwen4ToolCallStream

    public init(toolsJSON: String?) {
        let parsedTools = toolsJSON.flatMap { OrderedJSON.parse($0)?.arrayValue }
        self.inner = Qwen4ToolCallStream(tools: parsedTools)
    }

    public var accumulatedContent: String { inner.content }
    public var wasCutOff: Bool { inner.cutOff }

    public var completeCalls: [Qwen4ParsedToolCall] {
        inner.completeCalls.map {
            Qwen4ParsedToolCall(id: $0.id, name: $0.name, argumentsJSON: $0.arguments)
        }
    }

    public mutating func push(_ text: String) -> (content: String, deltas: [Qwen4ParsedToolDelta]) {
        let (content, deltas) = inner.push(text)
        return (
            content,
            deltas.map {
                Qwen4ParsedToolDelta(
                    index: $0.index, id: $0.id, name: $0.name, argumentsDelta: $0.argumentsDelta)
            }
        )
    }

    public mutating func finish(truncated: Bool = false) -> (content: String, deltas: [Qwen4ParsedToolDelta]) {
        let (content, deltas) = inner.finish(truncated: truncated)
        return (
            content,
            deltas.map {
                Qwen4ParsedToolDelta(
                    index: $0.index, id: $0.id, name: $0.name, argumentsDelta: $0.argumentsDelta)
            }
        )
    }
}

// MARK: - Public Engine Actor

/// Serialized actor wrapping `Qwen4HybridSession` (CoreAI ANE + Metal 4 NAX + NVMe SSD MoE).
public actor Qwen4Engine {
    public let configuration: Qwen4Configuration
    private var session: Qwen4HybridSession?

    public init(configuration: Qwen4Configuration) {
        self.configuration = configuration
    }

    public var isLoaded: Bool { session != nil }

    /// Loads the hybrid engine into memory (first launch triggers CoreAI ANE compilation ~15–30s).
    public func load(onStatus: (@Sendable (String) -> Void)? = nil) async throws {
        if session != nil { return }
        let hw = Qwen4HardwareInfo.current()
        guard hw.isSupported else {
            throw Qwen4EngineError.unsupportedHardware(hw.unsupportedReason ?? "Unsupported hardware")
        }

        let dir = configuration.weightsDirectory
        ModelWeightsManager.setOverrideWeightsDirectory(dir)
        let ready = await MainActor.run {
            let mgr = ModelWeightsManager()
            if mgr.selectedPrecisionTier != configuration.quantization.internalTier {
                mgr.selectedPrecisionTier = configuration.quantization.internalTier
            }
            mgr.refreshLocalStatus()
            return mgr.allRequiredReady
        }
        guard ready else {
            throw Qwen4EngineError.weightsNotDownloaded(dir)
        }

        let cacheMiB = configuration.expertCacheMiB ?? hw.recommendedExpertCacheMiB
        let profile = HardwareProfile.current()
        do {
            let loaded = try await Qwen4HybridSession(
                moeCacheMiB: cacheMiB,
                maxCtx: configuration.contextLimit,
                aneLayers: profile.defaultAneGdnLayers,
                kvCacheFormat: .fp16,
                gpuDecodeShared: profile.defaultGpuDecodeShared,
                pinExpertCache: false,
                preemptPrefetchMode: profile.defaultPreemptPrefetchMode,
                onProgress: { line in onStatus?(line) },
                onCacheRecompileNotice: { notice in onStatus?(notice) },
                onCacheStageProgress: { step, total, label in
                    onStatus?("Compiling CoreAI (\(step)/\(total)): \(label)")
                }
            )
            self.session = loaded
        } catch is CancellationError {
            throw Qwen4EngineError.cancelled
        } catch {
            throw Qwen4EngineError.loadFailed(error.localizedDescription)
        }
    }

    public func unload() async {
        if let s = session {
            await s.unlockSlab()
        }
        session = nil
    }

    public func resetConversation() async {
        await session?.resetConversation()
    }

    public func countTokens(_ text: String) async -> Int {
        guard let session else { return max(1, text.count / 4) }
        return await session.countTokens(text)
    }

    /// Releases mlock'd SLRU pages back to XNU (call on background or memory pressure).
    public func unlockSlab() async {
        await session?.unlockSlab()
    }

    /// Trims coldest SLRU expert cache entries to recover memory on iOS.
    @discardableResult
    public func trimMemory(targetAvailMB: Double = 700.0, minKeepFrac: Double = 0.25) async -> Double {
        guard let session else { return 0 }
        return await session.trimColdSlru(targetAvailMB: targetAvailMB, minKeepFrac: minKeepFrac, pressureLevel: 2)
    }

    /// Runs one prompt/completion turn using `generateServerTurn`'s exact KV/GDN prefix reuse.
    public func generateTurn(
        promptText: String,
        images: [Data] = [],
        maxNewTokens: Int,
        sampling: SamplingParams = SamplingParams(),
        stopSequences: [String] = [],
        thinkingBudget: Int? = nil,
        enableMTP: Bool? = nil,
        onDelta: @escaping @Sendable (String) -> Void
    ) async throws -> Qwen4TurnResult {
        if session == nil {
            try await load()
        }
        guard let session else {
            throw Qwen4EngineError.loadFailed("Session failed to initialize.")
        }
        let cancelledFlag = CancelFlag()
        do {
            let res = try await withTaskCancellationHandler {
                try await session.generateServerTurn(
                    promptText: promptText,
                    images: configuration.enableVision ? images : [],
                    maxNewTokens: maxNewTokens,
                    stopSequences: stopSequences,
                    enableMtp: enableMTP ?? configuration.enableMTP,
                    thinkingBudget: thinkingBudget ?? configuration.defaultThinkingBudget,
                    sampling: sampling,
                    shouldStop: { cancelledFlag.isCancelled || Task.isCancelled },
                    onChunk: { delta, _, _, _, _, _ in
                        if !delta.isEmpty { onDelta(delta) }
                    }
                )
            } onCancel: {
                cancelledFlag.cancel()
            }
            if cancelledFlag.isCancelled || Task.isCancelled {
                throw CancellationError()
            }
            return Qwen4TurnResult(
                fullText: res.fullText,
                promptTokens: res.promptTokens,
                prefilledTokens: res.prefilledTokens,
                reusedTokens: res.reusedTokens,
                completionTokens: res.completionTokens,
                prefillSeconds: res.prefillSeconds,
                prefillTps: res.prefillTps,
                decodeSeconds: res.decodeSeconds,
                decodeTps: res.decodeTps,
                decodeCycles: res.decodeCycles,
                mtpTokPerCyc: res.mtpTokPerCyc,
                slruHitPct: res.slruHitPct,
                ctxUsed: res.ctxUsed,
                hitEog: res.hitEog,
                stoppedBySeq: res.stoppedBySeq,
                loopStoppedPeriod: res.loopStoppedPeriod
            )
        } catch let overflow as Qwen4HybridSession.ServerContextLengthExceededError {
            throw Qwen4EngineError.contextSizeExceeded(
                promptTokens: overflow.promptTokens,
                contextLimit: overflow.contextLimit
            )
        }
    }
}

private final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false

    func cancel() {
        lock.lock()
        flag = true
        lock.unlock()
    }

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return flag
    }
}

// MARK: - Public Weights & CoreAI Cache Manager

/// Coordinates resumable Hugging Face weight downloads and CoreAI cache reclamation
/// into a caller-configured directory.
@MainActor
public final class Qwen4WeightsStore {
    public static let shared = Qwen4WeightsStore()
    private let manager = ModelWeightsManager()
    private var activeDirectory: URL?

    private init() {}

    public func configure(directory: URL, quantization: Qwen4Quantization) {
        if activeDirectory?.standardizedFileURL != directory.standardizedFileURL {
            activeDirectory = directory
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            var excluded = directory
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try? excluded.setResourceValues(values)
            ModelWeightsManager.setOverrideWeightsDirectory(directory)
        }
        if manager.selectedPrecisionTier != quantization.internalTier {
            manager.selectedPrecisionTier = quantization.internalTier
        }
        manager.refreshLocalStatus()
    }

    public func isDownloaded(for config: Qwen4Configuration) -> Bool {
        configure(directory: config.weightsDirectory, quantization: config.quantization)
        return manager.allRequiredReady
    }

    public func isVisionDownloaded(for config: Qwen4Configuration) -> Bool {
        configure(directory: config.weightsDirectory, quantization: config.quantization)
        return manager.isVisionInstalled
    }

    public func freeDiskGB(for config: Qwen4Configuration) -> Double {
        configure(directory: config.weightsDirectory, quantization: config.quantization)
        return manager.freeDiskGB
    }

    /// Downloads all required weights (resumable 6× parallel HTTP Range) and optional vision adapter.
    public func download(
        for config: Qwen4Configuration,
        onProgress: @escaping @Sendable (Double?, String) -> Void
    ) async throws {
        let hw = Qwen4HardwareInfo.current()
        guard hw.isSupported else {
            throw Qwen4EngineError.unsupportedHardware(hw.unsupportedReason ?? "Unsupported hardware")
        }
        configure(directory: config.weightsDirectory, quantization: config.quantization)
        if manager.allRequiredReady {
            onProgress(1.0, "Weights already downloaded")
            return
        }

        let pollTask = Task { @MainActor [manager] in
            while !Task.isCancelled {
                let frac: Double? =
                    manager.totalExpectedBytes > 0
                    ? min(1.0, Double(manager.totalCompletedBytes) / Double(manager.totalExpectedBytes))
                    : nil
                let speed = manager.speedMBps > 0.1 ? String(format: " (%.1f MB/s)", manager.speedMBps) : ""
                onProgress(frac, manager.statusLine + speed)
                try? await Task.sleep(for: .milliseconds(350))
            }
        }
        defer { pollTask.cancel() }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                self.manager.startDownload {
                    Task { @MainActor in
                        self.manager.refreshLocalStatus()
                        if self.manager.allRequiredReady {
                            cont.resume()
                        } else if let err = self.manager.errorMessage, !err.isEmpty {
                            cont.resume(throwing: Qwen4EngineError.downloadFailed(err))
                        } else {
                            cont.resume(throwing: Qwen4EngineError.cancelled)
                        }
                    }
                }
            }
        } onCancel: {
            Task { @MainActor in
                self.manager.pauseDownload()
            }
        }
        onProgress(1.0, "Download complete")
    }

    public func pauseDownload() {
        manager.pauseDownload()
    }

    /// Deletes all downloaded Qwen4 weights AND purges CoreAI compiled `AIModelCache` entries.
    public func wipeWeightsAndCoreAICache(
        for config: Qwen4Configuration,
        onBeforeDelete: (() -> Void)? = nil
    ) {
        configure(directory: config.weightsDirectory, quantization: config.quantization)
        manager.deleteAllWeightsAndCache(onBeforeDelete: onBeforeDelete)
    }

    public func purgeCoreAICacheOnly(
        for config: Qwen4Configuration,
        onBeforePurge: (() -> Void)? = nil
    ) {
        configure(directory: config.weightsDirectory, quantization: config.quantization)
        manager.purgeCoreAICacheOnly(onBeforePurge: onBeforePurge)
    }
}
