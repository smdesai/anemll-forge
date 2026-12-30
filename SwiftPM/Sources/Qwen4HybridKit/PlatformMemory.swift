import Foundation
#if os(iOS)
import UIKit
#elseif os(macOS)
import IOKit.ps
#endif

@MainActor
enum PlatformIdleTimer {
    #if os(macOS)
    private static var sleepAssertion: NSObjectProtocol?
    #endif

    static func setDisabled(_ disabled: Bool) {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = disabled
        #elseif os(macOS)
        if disabled {
            if sleepAssertion == nil {
                sleepAssertion = ProcessInfo.processInfo.beginActivity(
                    options: [.idleSystemSleepDisabled, .userInitiated],
                    reason: "Anemll Forge on-device inference / download"
                )
            }
        } else if let tok = sleepAssertion {
            ProcessInfo.processInfo.endActivity(tok)
            sleepAssertion = nil
        }
        #endif
    }
}

enum PlatformDevice {
    static var osPlatformName: String {
        #if os(iOS)
        return "iOS"
        #elseif os(macOS)
        return "macOS"
        #else
        return "Apple OS"
        #endif
    }

    static var cpuBrandString: String {
        var size = 0
        if sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 1 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0) == 0 {
                return String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return ""
    }

    static var hwModelString: String {
        var size = 0
        #if os(macOS)
        let key = "hw.model"
        #else
        let key = "hw.machine"
        #endif
        if sysctlbyname(key, nil, &size, nil, 0) == 0, size > 1 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname(key, &buf, &size, nil, 0) == 0 {
                return String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return "Apple"
    }

    @MainActor
    static func batteryAndDeviceLine(chipArch: String) -> (battery: String, device: String) {
        #if os(iOS)
        UIDevice.current.isBatteryMonitoringEnabled = true
        let batLevel = UIDevice.current.batteryLevel
        let batState: String
        switch UIDevice.current.batteryState {
        case .charging:  batState = "charging"
        case .full:      batState = "full"
        case .unplugged: batState = "unplugged"
        default:         batState = "unknown"
        }
        let batStr = batLevel >= 0 ? String(format: "%.0f%% (%@)", batLevel * 100.0, batState) : "unknown"
        let devStr = "\(UIDevice.current.model) · iOS \(UIDevice.current.systemVersion) · Chip \(chipArch)"
        return (batStr, devStr)
        #elseif os(macOS)
        var batStr = "AC Power"
        if let snap = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
           let list = IOPSCopyPowerSourcesList(snap)?.takeRetainedValue() as? [CFTypeRef],
           let first = list.first,
           let desc = IOPSGetPowerSourceDescription(snap, first)?.takeUnretainedValue() as? [String: Any] {
            let cap = desc[kIOPSCurrentCapacityKey as String] as? Int
            let maxCap = desc[kIOPSMaxCapacityKey as String] as? Int
            let charging = (desc[kIOPSIsChargingKey as String] as? Bool) ?? false
            let source = (desc[kIOPSPowerSourceStateKey as String] as? String) ?? ""
            if let cap, let maxCap, maxCap > 0 {
                let pct = Int(round(Double(cap) * 100.0 / Double(maxCap)))
                let st = charging ? "charging" : (source == (kIOPSACPowerValue as String) ? "AC" : "battery")
                batStr = "\(pct)% (\(st))"
            }
        }
        let v = ProcessInfo.processInfo.operatingSystemVersion
        let osStr = v.patchVersion > 0 ? "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)" : "\(v.majorVersion).\(v.minorVersion)"
        let cpu = cpuBrandString.isEmpty ? hwModelString : "\(cpuBrandString) (\(hwModelString))"
        let devStr = "\(cpu) · macOS \(osStr) · Chip \(chipArch)"
        return (batStr, devStr)
        #endif
    }
}

enum PlatformMemory {
    /// Returns available memory in decimal MB (matches `os_proc_available_memory() / 1e6` on iOS).
    static func availableMemoryMB() -> Double {
        #if os(iOS)
        return Double(os_proc_available_memory()) / 1e6
        #elseif os(macOS)
        var vm = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        let page = UInt64(vm_kernel_page_size)
        if kr == KERN_SUCCESS {
            let availPages = UInt64(vm.free_count) + UInt64(vm.inactive_count) + UInt64(vm.purgeable_count)
            return Double(availPages * page) / 1e6
        }
        let phys = Double(ProcessInfo.processInfo.physicalMemory) / 1e6
        return max(0.0, phys - max(0.0, hybridPhysFootprintMBPublic()))
        #endif
    }
}
