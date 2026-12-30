import Foundation

/// Per-request sampling, off by default. `temperature == 0` = greedy.
public struct SamplingParams: Sendable, Hashable {
    public static let enabledKey = "q4_server_sampling"

    public var temperature: Float
    public var topP: Float
    public var topK: Int32
    public var seed: UInt64

    public init(temperature: Float = 0, topP: Float = 1, topK: Int32 = 0, seed: UInt64 = 0) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.seed = seed
    }

    /// The Server Mode switch, `-q4_server_sampling 1` (UserDefaults reads launch arguments), or Q4H_SERVER_SAMPLING=1.
    public static var isEnabled: Bool {
        if let env = ProcessInfo.processInfo.environment["Q4H_SERVER_SAMPLING"] { return (env as NSString).boolValue }
        return UserDefaults.standard.bool(forKey: enabledKey)
    }

    /// The temperature a client asked for; nil when absent, 0 or not a number.
    public static func requestedTemperature(_ json: [String: Any]) -> Double? {
        (json["temperature"] as? NSNumber).map(\.doubleValue).flatMap { $0 > 0 ? $0 : nil }
    }

    /// Greedy unless the switch is on and the request itself carries a temperature above 0.
    public static func from(request json: [String: Any], enabled: Bool) -> SamplingParams {
        var p = SamplingParams()
        guard enabled, let t = requestedTemperature(json) else { return p }
        func number(_ name: String) -> Double? { (json[name] as? NSNumber)?.doubleValue }
        p.temperature = Float(min(t, 2))
        p.topP = Float(min(max(number("top_p") ?? 0.95, 0), 1))
        p.topK = Int32(min(max(number("top_k") ?? 20, 0), 256))
        p.seed = (json["seed"] as? NSNumber).map { UInt64(bitPattern: $0.int64Value) } ?? UInt64.random(in: .min ... .max)
        return p
    }
}
