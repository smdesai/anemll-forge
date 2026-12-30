struct ModelDownloaderSheet: View {
    @ObservedObject var mgr: ModelWeightsManager
    var onReadyToBoot: () -> Void
    var onUnloadEngine: () -> Void
    var onVisionUpdated: (() -> Void)? = nil
    @Environment(\.dismiss) private var dismiss
    @State private var confirmDelete = false
    @State private var confirmPurgeCache = false
    @State private var tierPendingDelete: ModelPrecisionTier? = nil

    private func fmtBytes(_ b: Int64) -> String {
        if b <= 0 { return "0 MB" }
        let gb = Double(b) / 1e9
        if gb >= 1.0 { return String(format: "%.2f GB", gb) }
        return String(format: "%.1f MB", Double(b) / 1e6)
    }

    var body: some View {
        NavigationStack {
            List {
                #if os(macOS)
                Section {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Weights & Models Folder")
                                .font(.caption.weight(.semibold))
                                .foregroundColor(.secondary)
                            Spacer()
                            if ModelWeightsManager.isUsingEnvDataDirOverride {
                                Text("ENV OVERRIDE")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.orange)
                            } else if mgr.isCustomWeightsDirActive {
                                Text("CUSTOM")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.cyan)
                            } else {
                                Text("DEFAULT")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(.gray)
                            }
                        }
                        Text(ModelWeightsManager.documentsDir.path)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.white.opacity(0.9))
                            .textSelection(.enabled)
                            .lineLimit(3)
                            .truncationMode(.middle)
                        HStack(spacing: 8) {
                            Button {
                                if let chosen = PlatformApp.chooseDirectory(
                                    initialURL: ModelWeightsManager.documentsDir,
                                    prompt: "Select Weights & Models Folder"
                                ) {
                                    mgr.setCustomWeightsFolder(chosen) {
                                        onUnloadEngine()
                                        if ModelWeightsManager.hasAllRequiredWeights() {
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                }
                            } label: {
                                Label("Choose Folder…", systemImage: "folder.badge.gearshape")
                            }
                            .buttonStyle(.bordered)
                            .tint(.cyan)
                            .disabled(mgr.isDownloading || ModelWeightsManager.isUsingEnvDataDirOverride)

                            Button {
                                PlatformApp.revealInFinder(ModelWeightsManager.documentsDir)
                            } label: {
                                Label("Reveal", systemImage: "arrow.up.forward.square")
                            }
                            .buttonStyle(.bordered)

                            if mgr.isCustomWeightsDirActive && !ModelWeightsManager.isUsingEnvDataDirOverride {
                                Button("Reset") {
                                    mgr.setCustomWeightsFolder(nil) {
                                        onUnloadEngine()
                                        if ModelWeightsManager.hasAllRequiredWeights() {
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                }
                                .buttonStyle(.bordered)
                                .tint(.orange)
                                .disabled(mgr.isDownloading)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                } header: {
                    Text("macOS Storage Location")
                } footer: {
                    Text("Pick any local folder or external SSD to store or reuse downloaded Qwen4 weights (~28.4 GB).")
                        .font(.caption2)
                }
                #endif

                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(mgr.statusLine)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundColor(mgr.allRequiredReady ? .green : .white)
                            Spacer()
                            Text(String(format: "%.1f GB free", mgr.freeDiskGB))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(mgr.freeDiskGB < 29.0 && !mgr.allRequiredReady ? .orange : .gray)
                        }

                        if mgr.isCompilingVisionCache {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack(spacing: 8) {
                                    ProgressView()
                                        .controlSize(.small)
                                    Text("Compiling Vision ANE cache (\(min(mgr.visionCompileStep + 1, 3))/3) — keep app open (~30–90s once)")
                                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                                        .foregroundColor(.cyan)
                                }
                                ProgressView(value: Double(mgr.visionCompileStep), total: 3.0)
                                    .tint(.cyan)
                                if !mgr.currentFileName.isEmpty {
                                    Text(mgr.currentFileName)
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundColor(.gray)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                }
                            }
                        } else if mgr.isDownloading || mgr.totalExpectedBytes > 0 {
                            let frac = mgr.totalExpectedBytes > 0
                                ? min(1.0, Double(mgr.totalCompletedBytes) / Double(mgr.totalExpectedBytes))
                                : 0.0
                            ProgressView(value: frac)
                                .tint(.cyan)
                            HStack {
                                Text("\(fmtBytes(mgr.totalCompletedBytes)) / \(fmtBytes(mgr.totalExpectedBytes))")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.cyan)
                                Spacer()
                                if mgr.speedMBps > 0.05 {
                                    let remBytes = max(Int64(0), mgr.totalExpectedBytes - mgr.totalCompletedBytes)
                                    let etaSec = Double(remBytes) / (mgr.speedMBps * 1024.0 * 1024.0)
                                    let etaStr = etaSec >= 60.0
                                        ? String(format: "%dm %02ds", Int(etaSec) / 60, Int(etaSec) % 60)
                                        : String(format: "%ds", Int(etaSec))
                                    Text(String(format: "%.1f MB/s · ETA %@", mgr.speedMBps, etaStr))
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.mint)
                                }
                            }
                            if !mgr.currentFileName.isEmpty {
                                Text(mgr.currentFileName)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                        }

                        if let notice = mgr.incompatibleBundleNotice {
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .foregroundColor(.orange)
                                    .padding(.top, 2)
                                Text(notice)
                                    .font(.system(size: 12))
                                    .foregroundColor(.orange)
                            }
                            .padding(8)
                            .background(Color.orange.opacity(0.14))
                            .cornerRadius(8)
                        } else if mgr.allRequiredReady && !mgr.hasUniversalAneInstalled && !mgr.isDownloading {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack(alignment: .top, spacing: 8) {
                                    Image(systemName: "sparkles")
                                        .foregroundColor(.cyan)
                                        .padding(.top, 2)
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("Universal .aimodel Recommended (\(ModelWeightsManager.usesShExpOnlyAne ? "~126 MB" : "~1.54 GB"))")
                                            .font(.system(size: 12, weight: .bold))
                                            .foregroundColor(.cyan)
                                        Text("You are using legacy precompiled .aimodelc bundles. Download universal .aimodel and recompile on-device for best speed and full iOS 27.0–27.3+ compatibility (keeps your 25 GB GGUF/PLE/MTP weights).")
                                            .font(.system(size: 11.5))
                                            .foregroundColor(.white.opacity(0.85))
                                    }
                                }
                                Button(action: {
                                    mgr.upgradeToUniversalAndRecompile(
                                        onBeforeUpgrade: { onUnloadEngine() },
                                        onComplete: {
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    )
                                }) {
                                    HStack(spacing: 6) {
                                        Image(systemName: "arrow.triangle.2.circlepath.circle.fill")
                                        Text("Download .aimodel & Recompile")
                                    }
                                    .font(.system(size: 13, weight: .semibold))
                                    .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .buttonBorderShape(.roundedRectangle(radius: 9))
                                .tint(.cyan)
                                .foregroundColor(.black)
                            }
                            .padding(10)
                            .background(Color.cyan.opacity(0.12))
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.35), lineWidth: 1))
                            .cornerRadius(10)
                        }

                        if let err = mgr.errorMessage {
                            Text(err)
                                .font(.system(size: 12))
                                .foregroundColor(.red)
                        }
                    }
                    .padding(.vertical, 4)

                    HStack(spacing: 10) {
                        if mgr.isDownloading {
                            Button(action: { mgr.pauseDownload() }) {
                                HStack(spacing: 6) {
                                    Image(systemName: mgr.isCompilingVisionCache ? "cpu" : "pause.fill")
                                    Text(mgr.isCompilingVisionCache ? "Compiling ANE Cache..." : "Pause")
                                }
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .frame(maxWidth: .infinity, minHeight: 22)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 11))
                            .tint(mgr.isCompilingVisionCache ? .cyan : .orange)
                            .disabled(mgr.isCompilingVisionCache)
                        } else {
                            Button(action: {
                                mgr.startDownload {
                                    onReadyToBoot()
                                    dismiss()
                                }
                            }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "arrow.down.circle.fill")
                                    Text(mgr.allRequiredReady ? "Verify Files" : "Download Weights")
                                }
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                                .frame(maxWidth: .infinity, minHeight: 22)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 11))
                            .tint(.blue)
                        }

                        if mgr.allRequiredReady && !mgr.isDownloading {
                            Button(action: {
                                onReadyToBoot()
                                dismiss()
                            }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "play.fill")
                                    Text("Load Model")
                                }
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                                .frame(maxWidth: .infinity, minHeight: 22)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 11))
                            .tint(.green)
                        }
                    }
                    .padding(.vertical, 2)
                } header: {
                    Text("Anemll Forge · Qwen4-35B-A3B (\(ModelWeightsManager.detectedChipDisplayName) \(ModelWeightsManager.detectedDeviceArch))")
                }

                #if os(macOS)
                Section {
                    if let envPath = ModelWeightsManager.envModelOverridePath {
                        HStack(alignment: .top, spacing: 8) {
                            Image(systemName: "terminal.fill")
                                .foregroundColor(.orange)
                                .padding(.top, 2)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Q4H_MODEL_GGUF Environment Override Active")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundColor(.orange)
                                Text(envPath)
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.85))
                                    .lineLimit(2)
                                    .truncationMode(.middle)
                            }
                        }
                        .padding(8)
                        .background(Color.orange.opacity(0.12))
                        .cornerRadius(8)
                    }

                    let physGiB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
                    let activeTier = ModelWeightsManager.resolvedInstalledTier ?? mgr.selectedPrecisionTier
                    let hasBase = ModelWeightsManager.hasBaseNonGgufWeights()

                    ForEach(ModelPrecisionTier.allCases) { tier in
                        let isInstalled = mgr.installedPrecisionTiers.contains(tier)
                        let isActive = isInstalled && tier == activeTier && ModelWeightsManager.envModelOverridePath == nil
                        let isThisDownloading = mgr.downloadingPrecisionTier == tier
                        let badge = tier.residencyBadge(physicalMemoryGiB: physGiB)
                        let badgeColor: Color = {
                            switch badge.kind {
                            case .resident:  return .mint
                            case .tight:     return .orange
                            case .streaming: return .gray
                            }
                        }()

                        HStack(spacing: 10) {
                            Image(systemName: isActive ? "checkmark.circle.fill" : (isInstalled ? "checkmark.circle" : "arrow.down.circle"))
                                .foregroundColor(isActive ? .green : (isInstalled ? .cyan : .secondary))
                                .font(.system(size: 18))

                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(tier.displayName)
                                        .font(.system(size: 13.5, weight: .semibold))
                                    Text(tier.shortBadge)
                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(Color.cyan.opacity(0.18))
                                        .foregroundColor(.cyan)
                                        .cornerRadius(4)
                                    Text(badge.label)
                                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(badgeColor.opacity(0.18))
                                        .foregroundColor(badgeColor)
                                        .cornerRadius(4)
                                }
                                Text(tier.qualitySummary)
                                    .font(.system(size: 11))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                            }

                            Spacer(minLength: 8)

                            if isActive {
                                Text("Active")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundColor(.green)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(Color.green.opacity(0.16))
                                    .cornerRadius(6)
                            } else if isInstalled {
                                HStack(spacing: 6) {
                                    Button("Use") {
                                        mgr.selectPrecisionTier(tier) {
                                            onUnloadEngine()
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                    .buttonStyle(.bordered)
                                    .tint(.cyan)
                                    .controlSize(.small)
                                    .disabled(mgr.isDownloading)

                                    Button(role: .destructive) {
                                        tierPendingDelete = tier
                                    } label: {
                                        Image(systemName: "trash")
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(mgr.isDownloading)
                                    .help("Remove \(tier.fileName) to free \(String(format: "%.2f", tier.approxGB)) GB")
                                }
                            } else if isThisDownloading {
                                HStack(spacing: 5) {
                                    ProgressView()
                                        .controlSize(.small)
                                    Text("Downloading")
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.cyan)
                                }
                            } else {
                                Button {
                                    if hasBase {
                                        mgr.downloadPrecisionTier(tier) {
                                            onUnloadEngine()
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    } else {
                                        mgr.selectedPrecisionTier = tier
                                        mgr.refreshLocalStatus()
                                        mgr.startDownload {
                                            onUnloadEngine()
                                            onReadyToBoot()
                                            dismiss()
                                        }
                                    }
                                } label: {
                                    Text(String(format: "Download (%.1f GB)", tier.approxGB))
                                        .font(.system(size: 11.5, weight: .semibold))
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(.blue)
                                .controlSize(.small)
                                .disabled(mgr.isDownloading)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                } header: {
                    Text("Model Precision (GSQ-RCO)")
                } footer: {
                    Text("All tiers share your existing Engram PLE, MTP5, and CoreAI ANE bundles — switching downloads only the single GGUF file with zero ANE recompilation. Powered by ISTA-DASLab GSQ-RCO.")
                        .font(.caption2)
                }
                #endif

                Section("On-Device Components") {
                    ForEach(mgr.components) { item in
                        HStack(spacing: 10) {
                            Image(systemName: item.isInstalled ? "checkmark.circle.fill" : (item.isOptional ? "circle.dashed" : "arrow.down.circle"))
                                .foregroundColor(item.isInstalled ? .green : (item.isOptional ? .gray : .orange))
                                .font(.system(size: 18))
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 6) {
                                    Text(item.title)
                                        .font(.system(size: 14, weight: .semibold))
                                    if item.isOptional {
                                        Text("Optional")
                                            .font(.system(size: 10, weight: .medium))
                                            .padding(.horizontal, 5)
                                            .padding(.vertical, 1)
                                            .background(Color.gray.opacity(0.25))
                                            .cornerRadius(4)
                                    }
                                }
                                Text(item.subtitle)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer()
                            Text(item.isInstalled ? fmtBytes(item.localBytes) : String(format: "~%.2f GB", item.approxGB))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(item.isInstalled ? .green : .secondary)
                        }
                    }

                    // Optional Vision Adapter quick install / remove action
                    HStack(spacing: 10) {
                        if !mgr.isVisionInstalled {
                            Button(action: { mgr.downloadVisionAdapter(onComplete: onVisionUpdated) }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "eye.circle.fill")
                                    Text("Download Vision Adapter (~450 MB)")
                                }
                                .font(.system(size: 13, weight: .semibold))
                                .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.roundedRectangle(radius: 9))
                            .tint(.cyan)
                            .foregroundColor(.black)
                            .disabled(mgr.isDownloading)
                        } else {
                            Button(role: .destructive, action: { mgr.removeVisionAdapter(onComplete: onVisionUpdated) }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "trash")
                                    Text("Remove Optional Vision Adapter")
                                }
                                .font(.system(size: 12, weight: .medium))
                                .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.bordered)
                            .buttonBorderShape(.roundedRectangle(radius: 9))
                            .disabled(mgr.isDownloading)
                        }
                    }
                    .padding(.vertical, 2)
                }

                Section("Hugging Face Source") {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("CoreAI ANE & Weights Repo (owner/repo)")
                            .font(.caption)
                            .foregroundColor(.gray)
                        TextField("anemll/Qwen4-35B-A3B-CoreAI-ANE", text: $mgr.coreAIRepo)
                            .platformNoAutocap()
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("CoreAI ANE HF Branch")
                                .font(.caption)
                                .foregroundColor(.gray)
                            Spacer()
                            Text("Auto: \(ModelWeightsManager.recommendedAneHFBranch) · \(PlatformDevice.osPlatformName) \(ModelWeightsManager.detectedIOSVersion)")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundColor(.cyan)
                        }
                        TextField("27.0 or main", text: $mgr.aneHFBranch)
                            .platformNoAutocap()
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }

                    Toggle("All weights hosted in same HF repo", isOn: $mgr.useSingleRepo)

                    if !mgr.useSingleRepo {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("IQ2_S Routed MoE GGUF URL")
                                .font(.caption).foregroundColor(.gray)
                            TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.ggufURLString)
                                .platformNoAutocap().autocorrectionDisabled()
                                .font(.system(size: 11, design: .monospaced))
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Engram IQ4_NL PLE URL")
                                .font(.caption).foregroundColor(.gray)
                            TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.pleURLString)
                                .platformNoAutocap().autocorrectionDisabled()
                                .font(.system(size: 11, design: .monospaced))
                        }
                        if mgr.includeMtpWeights {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Dec 7 MTP Q4_K GGUF URL")
                                    .font(.caption).foregroundColor(.gray)
                                TextField("https://huggingface.co/.../resolve/main/...", text: $mgr.mtpURLString)
                                    .platformNoAutocap().autocorrectionDisabled()
                                    .font(.system(size: 11, design: .monospaced))
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("HF Token (optional, for private/gated repos)")
                            .font(.caption).foregroundColor(.gray)
                        SecureField("hf_...", text: $mgr.hfToken)
                            .platformNoAutocap()
                            .autocorrectionDisabled()
                            .font(.system(size: 13, design: .monospaced))
                    }
                }

                Section {
                    if mgr.cachedCoreAIEntries.isEmpty {
                        Text("No CoreAI cache entries logged yet. Loaded .aimodelc bundles are registered with auto-purge on source delete/uninstall.")
                            .font(.system(size: 12))
                            .foregroundColor(.gray)
                    } else {
                        ForEach(mgr.cachedCoreAIEntries) { rec in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(rec.bundleName)
                                        .font(.system(size: 13, weight: .semibold, design: .monospaced))
                                    Text("\(rec.deviceArch) · auto-purge on uninstall · \(rec.cachedAtISO)")
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundColor(.gray)
                                        .lineLimit(1)
                                }
                                Spacer()
                                Text(fmtBytes(rec.sourceBytes))
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.cyan)
                            }
                        }
                    }

                    if !mgr.cacheStatusNote.isEmpty {
                        Text(mgr.cacheStatusNote)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.green)
                    }

                    #if os(macOS)
                    Button {
                        PlatformApp.revealInFinder(ModelWeightsManager.documentsDir)
                    } label: {
                        Label("Reveal Weights Folder in Finder", systemImage: "folder")
                            .foregroundColor(.cyan)
                    }
                    #endif

                    Button {
                        confirmPurgeCache = true
                    } label: {
                        Label("Purge CoreAI Cache Only", systemImage: "sparkles.rectangle.stack")
                            .foregroundColor(.orange)
                    }
                    .disabled(mgr.isDownloading)

                    Button(role: .destructive) {
                        confirmDelete = true
                    } label: {
                        Label("Wipe All Weights & CoreAI Cache (Before Uninstall)", systemImage: "trash")
                    }
                    .disabled(mgr.isDownloading)
                } header: {
                    Text("CoreAI ANE Cache & Uninstall Cleanup")
                } footer: {
                    Text("Every ANE bundle is specialized with purgeConditions: [.storagePressure, .sourceAssetChangedOrDeleted] and logged to coreai_cache_log.json so the OS reclaims cache on uninstall — or tap Wipe before uninstalling to reclaim immediately.")
                        .font(.caption2)
                }
            }
            .navigationTitle("Model Weights")
            .platformInlineNavTitle()
            .toolbar {
                ToolbarItem(placement: PlatformToolbarPlacement.trailing) {
                    Button("Done") { dismiss() }
                }
            }
            .alert("Purge CoreAI ANE cache?", isPresented: $confirmPurgeCache) {
                Button("Purge Cache", role: .destructive) {
                    mgr.purgeCoreAICacheOnly(
                        onBeforePurge: { onUnloadEngine() },
                        onAfterPurge: { onReadyToBoot() }
                    )
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("Clears all logged CoreAI ANE cache bookmarks & AIModelCache.default while keeping downloaded weight files on disk, then immediately reloads / recompiles all 5 CoreAI ANE bundles.")
            }
            .alert("Wipe all weights & CoreAI cache?", isPresented: $confirmDelete) {
                Button("Wipe Everything", role: .destructive) {
                    mgr.deleteAllWeightsAndCache { onUnloadEngine() }
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("Purges all logged CoreAI ANE cache entries first, then deletes ANE bundles, small_weights.bin, GGUF, PLE, and MTP files so the iPhone is 100% clean before uninstalling.")
            }
            .alert(
                "Remove \(tierPendingDelete?.displayName ?? "model tier")?",
                isPresented: Binding(
                    get: { tierPendingDelete != nil },
                    set: { if !$0 { tierPendingDelete = nil } }
                )
            ) {
                Button("Remove File", role: .destructive) {
                    if let tier = tierPendingDelete {
                        mgr.removePrecisionTier(tier)
                    }
                    tierPendingDelete = nil
                }
                Button("Cancel", role: .cancel) {
                    tierPendingDelete = nil
                }
            } message: {
                if let tier = tierPendingDelete {
                    Text("Deletes \(tier.fileName) (~\(String(format: "%.2f", tier.approxGB)) GB) while keeping your active model, Engram PLE, MTP5, and CoreAI ANE cache intact.")
                }
            }
            .onAppear {
                Task { @MainActor in
                    _ = await mgr.checkAndPurgeIncompatible27_2BundlesIfNeeded()
                    mgr.refreshLocalStatus()
                }
            }
        }
        #if os(macOS)
        .frame(minWidth: 560, minHeight: 620)
        #endif
        .preferredColorScheme(.dark)
    }
}
