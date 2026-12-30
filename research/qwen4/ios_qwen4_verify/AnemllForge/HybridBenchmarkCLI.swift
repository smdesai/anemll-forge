func runFullHybridQwen4Engine(_ emit: @escaping @Sendable (String) -> Void) async {
    let args = ProcessInfo.processInfo.arguments
    func argInt(_ flag: String, _ def: Int) -> Int {
        if let i = args.firstIndex(of: flag), i + 1 < args.count, let v = Int(args[i + 1]) { return v }
        return def
    }
    func argStr(_ flag: String, _ def: String) -> String {
        if let i = args.firstIndex(of: flag), i + 1 < args.count { return args[i + 1] }
        return def
    }
    func cpuMs() -> Double {
        var ru = rusage()
        guard getrusage(RUSAGE_SELF, &ru) == 0 else { return .nan }
        return Double(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1e3
            + Double(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e3
    }
    // Instruments can launch the iOS app without forwarding its stdout.
    // Capture Swift and native metrics together for a single profiled run.
    if args.contains("-benchmark_log_id") {
        guard let id = UUID(uuidString: argStr("-benchmark_log_id", "")) else {
            emit("ERROR invalid benchmark log UUID")
            return
        }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("forge-\(id.uuidString).log")
        let fd = open(file.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard fd >= 0 else {
            emit("ERROR cannot create benchmark log")
            return
        }
        if fd != STDOUT_FILENO {
            defer { close(fd) }
            guard dup2(fd, STDOUT_FILENO) == STDOUT_FILENO else {
                emit("ERROR cannot redirect benchmark output")
                return
            }
        }
    }
    if args.contains("-thermal_probe") {
        emit("[THERMAL] state=\(hybridThermalStrPublic()) low_power=\(ProcessInfo.processInfo.isLowPowerModeEnabled)")
        return
    }
    let maxCtxArg   = argInt("-max_ctx", 16384)
    // Dynamic KV <-> SLRU sharing automatically trims cold SLRU tail slots as pos grows past 16K,
    // so 32K/64K contexts start with full SLRU capacity instead of statically subtracting KV upfront.
    let moeCacheMiB = argInt("-moe_cache_mib", hybridDefaultExpertCapMiB)
    let aneLayers   = argInt("-ane_layers", Qwen4HybridSession.defaultAneLayers)
    let aneMaskStr  = argStr("-ane_mask", "")
    let aneMaskOv: UInt64? = {
        guard !aneMaskStr.isEmpty else { return nil }
        let s = aneMaskStr.hasPrefix("0x") || aneMaskStr.hasPrefix("0X") ? String(aneMaskStr.dropFirst(2)) : aneMaskStr
        return UInt64(s, radix: 16)
    }()
    let pfTileMode  = argStr("-pf_tile_mode", "auto")
    let aneQuant    = argStr("-ane_quant", "int8")
    let nGen        = argInt("-n_gen", 128)
    let nRuns       = argInt("-runs", 2)
    let mtpMode     = argInt("-mtp", HardwareProfile.current().defaultMtpDrafts)
    let promptKind  = argStr("-prompt", "c11")
    let spinUs      = argInt("-spin_us", HardwareProfile.current().defaultSpinUs)
    let pollNs      = argInt("-poll_ns", 6000)
    let headMvTn    = argInt("-head_mvtn", 0)
    let hasHeadNsg  = args.contains("-head_nsg")
    let hasHeadNt   = args.contains("-head_nt")
    let hasQ8Nt     = args.contains("-q8_nt")
    let headNsg     = argInt("-head_nsg", 8)
    let headNt      = argInt("-head_nt", 4)
    let q8Nt        = argInt("-q8_nt", 4)
    let mtpSlots    = argInt("-mtp_slots", 0)
    let thinkEffort = argStr("-think", "off")
    let defaultKv   = (HardwareProfile.current().isMac && HardwareProfile.current().physicalRamGB < 10.0) ? "kv8" : "fp16"
    let kvFmtArg    = HybridKVCacheFormat(rawValue: argStr("-kv_fmt", defaultKv).lowercased()) ?? .fp16
    setenv("Q4H_SPIN_US", "\(spinUs)", 1)
    setenv("Q4H_POLL_NS", "\(pollNs)", 1)
    setenv("Q4H_HEAD_MVTN", "\(headMvTn)", 1)
    if hasHeadNsg { setenv("Q4H_HEAD_NSG", "\(headNsg)", 1) }
    if hasHeadNt  { setenv("Q4H_HEAD_NT",  "\(headNt)",  1) }
    if hasQ8Nt    { setenv("Q4H_Q8_NT",    "\(q8Nt)",    1) }
    if mtpSlots >= 32 { setenv("Q4H_MTP_SLOTS", "\(mtpSlots)", 1) }
    if args.contains("-debug_layers") { setenv("Q4H_DEBUG_LAYERS", "1", 1) }
    if args.contains("-debug_mem") { setenv("Q4H_DEBUG_MEM", "1", 1) }
    if mtpMode > MTPDraftBudget.splitMax {
        emit("ERROR: unsupported draft cap")
        return
    }
    if mtpMode > 5 {
        // The cache is partitioned at session creation. A control may request
        // the same floor explicitly even when its own batches are smaller.
        setenv("Q4H_VERIFY_ROWS", String(mtpMode + 1), 1)
    }
    let enableMtp   = (mtpMode > 0)
    let effAneL     = aneMaskOv?.nonzeroBitCount ?? aneLayers

    if CoreAICacheGuard.noCacheMutations {
        if args.contains("-purge_cache") || args.contains("-test_agent") {
            emit("ERROR: -no_cache_mutations cannot be combined with -purge_cache or -test_agent")
            fflush(stdout)
            Darwin.exit(2)
        }
        emit("[NO_CACHE_MUTATIONS] enabled=1 legacy_rm=blocked cache_audit=blocked cache_purge=blocked ane_compile=blocked pf_stream_0l=blocked ledger_write=blocked debug_log_disk=blocked prefix_cache_write=blocked weights_dir_write=blocked vision_ane=blocked prefs_write=blocked")
    }
    let hwBench = HardwareProfile.current()
    emit("=== Starting ANEMLL-FORGE Qwen4-35B-A3B Interleaved Hybrid Engine (\(effAneL)/40L CoreAI ANE \(aneQuant.uppercased()) Mode-\(hwBench.aneBondedMode) + \(40 - effAneL)/40L \(hwBench.gpuEngineLabel)) ===")
    emit(String(format: "OS: %@ | deviceArch=%@ | start fp=%.1f MB | avail=%.1f MB | thermal=%@ | ane_layers=%d(%@ mask=%@) pf_tile=%@ moe_cache=%d MiB max_ctx=%d think=%@ mtp=%d spin_us=%d poll_ns=%d head_nsg=%d head_nt=%d q8_nt=%d n_gen=%d runs=%d prompt=%@",
                ProcessInfo.processInfo.operatingSystemVersionString, AIModel.deviceArchitectureName,
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic(),
                effAneL, aneQuant, aneMaskStr.isEmpty ? "default" : aneMaskStr, pfTileMode, moeCacheMiB, maxCtxArg, thinkEffort, mtpMode, spinUs, pollNs, headNsg, headNt, q8Nt, nGen, nRuns, promptKind))

    do {
        let sess = try await Qwen4HybridSession(moeCacheMiB: moeCacheMiB, maxCtx: maxCtxArg, aneLayers: aneLayers, aneMaskOverride: aneMaskOv, aneQuant: aneQuant,
            longPrefill: HybridLongPrefill(rawValue: argStr("-long_prefill", "automatic")) ?? .automatic,
            kvCacheFormat: kvFmtArg,
            pinExpertCache: args.contains("-pin_slab"),
            preemptPrefetchMode: argInt("-preempt_prefetch", HardwareProfile.current().defaultPreemptPrefetchMode)) { msg in
            emit("  \(msg)")
        }

        if args.contains("-test_agent") {
            let effort = args.contains("-think") ? thinkEffort : "off"
            let allowWeb = !args.contains("-offline")
            let isCodeTest = args.contains("-agent_code")
            let enableCoding = isCodeTest || args.contains("-coding")
            _ = Qwen4AgentToolExecutor.startNewSession()
            let prefixStr = Qwen4AgentPromptBuilder.staticSystemPrefix(thinkingEffort: effort, allowWeb: allowWeb, enableCodingTools: enableCoding)
            let cKey = Qwen4AgentPromptBuilder.cacheKey(thinkingEffort: effort, allowWeb: allowWeb, enableCodingTools: enableCoding)
            let thinkTag = (effort == "off") ? "<think></think>" : "<think>"

            if isCodeTest {
                emit("=== [AGENT_CODE_TEST] Pi-style Coding + Multi-Hunk Edit Session (session=\(Qwen4AgentToolExecutor.currentSessionId)) ===")
                let p1 = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
                emit(String(format: "  [PREFIX] key=%@ cached=%d tokens=%d ms=%.1f", cKey, p1.cached ? 1 : 0, p1.tokens, p1.ms))

                // Turn 0: Write a compact HTML5 counter app directly in Markdown (auto-saved to latest.html)
                let t0Prompt = "\n<|im_start|>user\nWrite a minimal single-file HTML5 counter app with a heading, count display starting at 0, and a +1 button inside a ```html code block.<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                let r0 = try await sess.generateTurnWithResult(
                    promptText: t0Prompt,
                    maxNewTokens: 1024,
                    enableMtp: enableMtp,
                    stopOnSubstrings: ["</tool_call>"],
                    shouldStop: { false },
                    onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [T0_PF] %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                    onToken: { _, _, _, _, _, _ in }
                )
                emit("  [T0_STATS] \(r0.summary) | chars=\(r0.text.count)")
                if let html0 = HybridChatViewModel.extractLastHTMLBlock(from: r0.text) {
                    _ = Qwen4AgentToolExecutor.saveHTMLFile(html0, relativePath: "latest.html")
                    emit("  [T0_SAVED] latest.html bytes=\(html0.utf8.count) lines=\(html0.components(separatedBy: "\n").count)")
                } else {
                    emit("  [T0_WARN] no ```html block extracted! head=\(r0.text.prefix(200))")
                }

                // Turn 1: Ask for a multi-hunk edit using Pi-style edit(path, edits) without re-reading!
                let closeT0 = r0.hitEog ? "\n" : "<|im_end|>\n"
                let t1Prompt = "\(closeT0)<|im_start|>user\nAdd a -1 button and a Reset button to latest.html using edit().<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                var curPrompt = t1Prompt
                var editSucceeded = false
                for round in 0..<4 {
                    let rr = try await sess.generateTurnWithResult(
                        promptText: curPrompt,
                        maxNewTokens: 768,
                        enableMtp: enableMtp,
                        stopOnSubstrings: ["</tool_call>"],
                        shouldStop: { false },
                        onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [T1_R%d_PF] %d tok in %.1f ms (%.1f t/s)", round, n, ms, tps)) },
                        onToken: { _, _, _, _, _, _ in }
                    )
                    let calls = Qwen4ToolCallParser.parse(rr.text)
                    emit("  [T1_R\(round)] calls=\(calls.count) \(calls.map(\.shortSummary)) | \(rr.summary)")
                    guard !calls.isEmpty else {
                        emit("  [T1_FINAL] \(rr.text.prefix(320))")
                        break
                    }
                    var outs: [String] = []
                    for c in calls {
                        let ex = await Qwen4AgentToolExecutor.execute(c, allowWeb: allowWeb)
                        emit("    [EXEC] \(c.name) ok=\(ex.ok ? 1 : 0) out=\(ex.output.prefix(220))")
                        if c.name == "edit" && ex.ok { editSucceeded = true }
                        outs.append(ex.output)
                    }
                    let cPrev = rr.hitEog ? "\n" : "<|im_end|>\n"
                    curPrompt = "\(cPrev)<|im_start|>tool\n\(outs.joined(separator: "\n"))\n<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                }
                let finalDisk = Qwen4AgentToolExecutor.readSavedFile(relativePath: "latest.html") ?? ""
                let hasMinus = finalDisk.contains("-1") || finalDisk.lowercased().contains("decrement")
                let hasReset = finalDisk.lowercased().contains("reset")
                emit("  [DISK_VERIFY] editOK=\(editSucceeded) bytes=\(finalDisk.utf8.count) hasMinus=\(hasMinus) hasReset=\(hasReset)")
                emit(String(format: "=== AGENT_CODE_TEST DONE | fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                            hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
                fflush(stdout)
                Darwin.exit(0)
            }

            let userPrompt = args.contains("-agent_web")
                ? "Search the web for Apple Silicon M5 release year and reply in 1 concise sentence."
                : "Check my iPhone's current local time, battery level, and available memory using the ios tool, then reply in 1 concise sentence."
            let userTurn = "\n<|im_start|>user\n\(userPrompt)<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"

            emit("=== [AGENT_TEST 1] Cold full prefill (prefix + user turn) | coding=\(enableCoding) ===")
            await sess.resetConversation()
            let rCold = try await sess.generateTurnWithResult(
                promptText: prefixStr + userTurn,
                maxNewTokens: 256,
                enableMtp: enableMtp,
                stopOnSubstrings: ["</tool_call>"],
                shouldStop: { false },
                onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [COLD] prefill %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                onToken: { _, _, _, _, _, _ in }
            )
            emit("  [COLD] text: \(rCold.text.prefix(320))")

            emit("=== [AGENT_TEST 2] Build .q4state prefix snapshot + restore + verify bit-exact match ===")
            let p1 = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
            emit(String(format: "  [PREFIX_PREP 1] cached=%d tokens=%d ms=%.1f", p1.cached ? 1 : 0, p1.tokens, p1.ms))
            let p2 = try await sess.prepareStaticPrefix(prefixStr, cacheKey: cKey)
            emit(String(format: "  [PREFIX_PREP 2] cached=%d tokens=%d ms=%.1f", p2.cached ? 1 : 0, p2.tokens, p2.ms))

            let rWarm = try await sess.generateTurnWithResult(
                promptText: userTurn,
                maxNewTokens: 256,
                enableMtp: enableMtp,
                stopOnSubstrings: ["</tool_call>"],
                shouldStop: { false },
                onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [RESTORED] user-only prefill %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                onToken: { _, _, _, _, _, _ in }
            )
            emit("  [RESTORED] text: \(rWarm.text.prefix(320))")
            emit("  [PREFIX_EXACT_MATCH] \(rCold.text == rWarm.text ? "PASS (100% IDENTICAL)" : "DIFF (cold=\(rCold.text.count)ch vs warm=\(rWarm.text.count)ch)")")

            let calls = Qwen4ToolCallParser.parse(rWarm.text)
            emit("  [PARSED_CALLS] count=\(calls.count) \(calls.map(\.shortSummary))")
            if let firstCall = calls.first {
                let t0 = CFAbsoluteTimeGetCurrent()
                let execRes = await Qwen4AgentToolExecutor.execute(firstCall, allowWeb: allowWeb)
                let ems = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
                emit(String(format: "  [TOOL_EXEC] ok=%d ms=%.1f out=%@", execRes.ok ? 1 : 0, ems, String(execRes.output.prefix(240))))
                let toolClose = rWarm.hitEog ? "\n" : "<|im_end|>\n"
                let toolTurn = "\(toolClose)<|im_start|>tool\n\(execRes.output)\n<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                let rFinal = try await sess.generateTurnWithResult(
                    promptText: toolTurn,
                    maxNewTokens: 256,
                    enableMtp: enableMtp,
                    stopOnSubstrings: ["</tool_call>"],
                    shouldStop: { false },
                    onPrefillDone: { tps, ms, n, _ in emit(String(format: "  [TOOL_RESULT_PF] %d tok in %.1f ms (%.1f t/s)", n, ms, tps)) },
                    onToken: { _, _, _, _, _, _ in }
                )
                emit("  [FINAL_ANSWER] \(rFinal.text.prefix(400))")
                emit("  [FINAL_STATS] \(rFinal.summary)")
            }
            emit(String(format: "=== AGENT_TEST DONE | fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            fflush(stdout)
            Darwin.exit(0)
        }

        let thinkSuffix = (thinkEffort == "off") ? "<think></think>" : "<think>"
        let promptStr: String
        var expectedPasskey: String?
        if promptKind == "tetris_ui" {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\n\(hybridTetrisShortcut)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if promptKind == "tetris" {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\nBuild a complete, playable Tetris game in a single self-contained HTML5 file with inline CSS and JavaScript, smooth canvas rendering, score, next piece preview, and keyboard controls.<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if promptKind == "prose" {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\nExplain clearly how a B+ tree with 16 KiB pages achieves O(log n) lookups with only 3-4 NVMe reads over 100 million keys compared to a binary search tree, and why database engines prefer B+ trees for range scans.<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if ["prefill2k", "prefill4k", "prefill8k", "prefill16k", "prefill18k", "prefill32k", "prefill48k", "prefill64k"].contains(promptKind) {
            let nSections: Int
            let needleIdx: Int
            let key: String
            let target: String
            switch promptKind {
            case "prefill64k": nSections = 300; needleIdx = 123; key = "FORGE-NAX-65536"; target = "350 tok/s"
            case "prefill48k": nSections = 224; needleIdx = 89;  key = "FORGE-NAX-49152"; target = "400 tok/s"
            case "prefill32k": nSections = 148; needleIdx = 57;  key = "FORGE-NAX-32768"; target = "450 tok/s"
            case "prefill18k": nSections = 85; needleIdx = 43; key = "FORGE-NAX-18432"; target = "700 tok/s"
            case "prefill16k": nSections = 72;  needleIdx = 23;  key = "FORGE-NAX-16384"; target = "500 tok/s"
            case "prefill8k":  nSections = 38;  needleIdx = 14;  key = "FORGE-NAX-8192";  target = "550 tok/s"
            case "prefill4k":  nSections = 19;  needleIdx = 11;  key = "FORGE-NAX-4096";  target = "600 tok/s"
            default:           nSections = 15;  needleIdx = 8;   key = "ANEMLL-H19P-2048"; target = "500 tok/s"
            }
            expectedPasskey = key
            var body = "You are reviewing a long technical architecture report on mobile LLM inference. Read all sections carefully and answer the final question concisely.\n\n"
            for i in 1...nSections {
                let kind = (i % 4 == 0) ? "QSA Sparse Attention (top-k block selection, 16 query heads, 2 KV heads, head_dim=256)" : "Gated DeltaNet Recurrent Layer (32 value heads, conv1d kernel=4, FP32 state)"
                let bw = String(format: "%.1f", 2.4 + Double(i % 5) * 0.15)
                let hit = 86 + (i % 9)
                body += "Section \(i): Layer \(i) uses \(kind).\n"
                if i == needleIdx {
                    body += "CRITICAL AUDIT NOTE: The secret passkey for this benchmark run is \(key), and the verified target prefill rate is \(target).\n"
                }
                body += "Subsystem notes: During speculative verification (batch T=6), layer \(i) routes each token across 256 IQ2/IQ3 experts (top-8 active) plus one dense shared expert with sigmoid gating. The ClassLRU device cache keeps resident hot expert slabs in unified Metal memory while cold misses stream via 8-lane 16 KiB page-aligned F_NOCACHE pread at \(bw) GB/s with \(hit)% cache hit rate. Hyper-connection mixing applies low-rank Q8 projections across 4 residual streams before and after each block, and Engram per-layer embeddings inject hashed n-gram table lookups from zero-footprint mmap SSD storage. CoreAI ANE executes dense GDN, QSA projections, and shared experts in parallel with Metal 4 NAX routed MoE.\n\n"
            }
            body += "Question: What is the secret passkey and verified target prefill rate mentioned in the CRITICAL AUDIT NOTE, and in which section did it appear? Reply in 2 concise sentences."
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\n\(body)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else if promptKind.hasPrefix("file:"), let text = try? String(contentsOfFile: String(promptKind.dropFirst(5)), encoding: .utf8) {
            promptStr = text   // raw text, cut to -prompt_tokens (quality checks)
        } else if let text = hybridContentPrompts[promptKind] {
            promptStr = "<|im_start|>system\nReasoning effort is set to \(thinkEffort).<|im_end|>\n<|im_start|>user\n\(text)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
        } else {
            promptStr = String(cString: q4h_get_code_prompt())
        }
        #if Q4H_ROUTE_TRACE
        // Fixed public examples only. Never use a chat transcript for training.
        let trainingPrompts = [
            "trace_math": "Explain why the sum of the first n odd numbers is n squared. Give a geometric proof and an algebraic proof with examples.",
            "trace_travel": "Plan a week of car-free travel through northern Italy for a visitor who enjoys gardens and architecture. Explain your choices.",
            "trace_data": "Give a CSV example with twelve fictional museum exhibits, their opening years, countries, themes and daily visitor counts. Then group by theme.",
            "trace_story": "Tell a short original story about two friends restoring an abandoned garden. Use dialogue and a surprising ending.",
            "trace_science": "Explain in Spanish why a rainbow forms, how dispersion works and why a secondary rainbow has reversed colors.",
            "trace_sql": "Design a small library database in SQL. Include tables, constraints, sample data and a query for overdue loans."
        ]
        let example = args.contains("-route_capture") ? trainingPrompts[promptKind] : nil
        let input = example.map { "<|im_start|>user\n\($0)<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)" } ?? promptStr
        let ptoks = await sess.tokenize(input)
        #else
        var ptoks = await sess.tokenize(promptStr)
        if promptKind.hasPrefix("file:") { ptoks = Array(ptoks.prefix(argInt("-prompt_tokens", 4096))) }
        #endif
        if let path = ProcessInfo.processInfo.environment["Q4H_PF_EVAL"] {
            try? ptoks.map { String($0) }.joined(separator: " ").write(toFile: path + ".tok", atomically: true, encoding: .utf8)
        }
        emit("PROMPT_TOKENS: count=\(ptoks.count) (first4=\(ptoks.prefix(4).map(String.init).joined(separator: ",")) last4=\(ptoks.suffix(4).map(String.init).joined(separator: ",")))")

        let followup = args.contains("-followup")
        if followup && (nRuns != 1 || promptKind != "prefill18k") {
            emit("ERROR: -followup requires -prompt prefill18k -runs 1")
            return
        }
        var nextPrompt = ptoks
        var carried = 0
        for runIdx in 1...(followup ? 2 : max(1, nRuns)) {
            let append = followup && runIdx == 2
            let tag = append ? "FOLLOWUP" : (runIdx == 1 ? "RUN1_COLD" : "RUN\(runIdx)_WARM")
            let ptoks = nextPrompt
            if append {
                let cached = await sess.contextTokens
                guard cached == carried else {
                    emit("ERROR: follow-up cache position \(cached) disagrees with \(carried) committed tokens")
                    return
                }
                emit("[FOLLOWUP] retained=\(cached) append=\(ptoks.count)")
                await sess.resetTimersAndStats()
            } else {
                await sess.resetConversation()
            }

            // Leave room for the final speculative batch even when the
            // requested output count falls partway through that batch.
            guard !ptoks.isEmpty, nGen > 0, nGen <= maxCtxArg,
                  ptoks.count <= maxCtxArg - carried - max(32, nGen + 6) else {
                emit("ERROR: invalid token count or insufficient context for prompt and generation.")
                return
            }
            let preStart = HybridTaskCounters()
            let cpuStart = cpuMs()
            let tPre0 = CFAbsoluteTimeGetCurrent()
            let firstTok = try await sess.prefillTokens(ptoks, enableMtp: enableMtp)
            guard firstTok >= 0 else {
                emit("ERROR: prefill produced no next token.")
                return
            }
            let preMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1e3
            let cpuPre = cpuMs() - cpuStart
            let preEnd = HybridTaskCounters()
            let preReadBytes = await sess.getStats().ssd_bytes_read
            let preTel = await sess.getAneTelemetry()
            let pfGpuW = await sess.msGpuLayersWall
            let pfPreW = await sess.msAnePreWall
            let pfPostW = await sess.msAnePostWall
            let pfGdn = await sess.msAneGdn
            let pfQsa = await sess.msAneQsa
            let pfQsaM = await sess.msQsaMetal
            let pfMtpCu = await sess.msMtpCatchup
            let pfHead = await sess.msAneHead
            emit(String(format: "[%@] prefill: %d tok in %.1f ms (%.2f t/s) | ANE_calls=%llu (%.1f ms) | split(GpuL=%.0f AneGdn=%.0f AneQsa=%.0f QsaM=%.0f Pre=%.0f Post=%.0f Head=%.0f MtpCu=%.0f) | fp=%.1f MB | avail=%.1f MB | thermal=%@",
                        tag, ptoks.count, preMs, Double(ptoks.count) / (preMs / 1000.0),
                        preTel.calls, preTel.ms, pfGpuW, pfGdn, pfQsa, pfQsaM, pfPreW, pfPostW, pfHead, pfMtpCu,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
            let top5 = await sess.top5Logits()
            emit("[\(tag)] prefill_top5: " + top5.map { String(format: "%d(%.4f,'%@')", $0.0, $0.1, $0.2) }.joined(separator: " "))

            await sess.resetTimersAndStats()
            let profileCycles = ProcessInfo.processInfo.environment["Q4H_PROFILE_CYCLES"] == "1"
            if profileCycles { q4h_m4_profile_decode_boundary(true) }
            let decStart = HybridTaskCounters()
            let cpuDecStart = cpuMs()
            let tDec0 = CFAbsoluteTimeGetCurrent()
            var cliAdaptive = await sess.beginAdaptiveShExpTurn(prefillSec: preMs / 1000.0, now: tDec0)
            var curTok = firstTok
            var genToks: [Int32] = [firstTok]
            var genText = await sess.detokenize(firstTok)
            var cycTimes: [Double] = []
            var prevBytes: UInt64 = 0
            var prevIO = 0.0, prevCPU = cpuDecStart, prevMtp = 0.0
            while genToks.count < nGen {
                if await sess.isEog(curTok) { break }
                let tc0 = CFAbsoluteTimeGetCurrent()
                let emitted: [Int32]
                if enableMtp {
                    emitted = try await sess.decodeCycleMtp5(lastTok: curTok, remaining: nGen - genToks.count,
                                                             maxDrafts: mtpMode)
                } else {
                    emitted = [try await sess.forwardBatch(tokens: [curTok], computeLogits: true)]
                }
                let cycNow = CFAbsoluteTimeGetCurrent()
                await sess.stepAdaptiveShExpTurn(&cliAdaptive, now: cycNow)
                cycTimes.append((cycNow - tc0) * 1e3)
                if profileCycles {
                    let stats = await sess.getStats()
                    let mtp = await sess.msMtpTotal
                    let cpu = cpuMs()
                    emit(String(format: "[%@] CYCLE %d tokens=%d wall=%.2f cpu=%.2f io=%.2f read_MB=%.2f draft=%.2f",
                                tag, cycTimes.count, emitted.count, cycTimes.last ?? 0, cpu - prevCPU,
                                stats.ms_ssd_io - prevIO, Double(stats.ssd_bytes_read - prevBytes) / 1e6,
                                mtp - prevMtp))
                    prevIO = stats.ms_ssd_io
                    prevBytes = stats.ssd_bytes_read
                    prevCPU = cpu
                    prevMtp = mtp
                }
                if emitted.isEmpty { break }
                for t in emitted {
                    genToks.append(t)
                    genText += await sess.detokenize(t)
                    curTok = t
                    if genToks.count >= nGen { break }
                }
            }
            await sess.endDecode()
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1e3
            let cpuDec = cpuMs() - cpuDecStart
            let decEnd = HybridTaskCounters()
            if profileCycles { q4h_m4_profile_decode_boundary(false) }
            let firstCycle = cycTimes.first ?? 0
            cycTimes.sort()
            let medCyc = cycTimes.isEmpty ? 0.0 : cycTimes[cycTimes.count / 2]
            // The first token was produced by prefill. A one-token request
            // or an immediate end-of-text has no measured decode throughput.
            let nDecToks = genToks.count - 1
            let decRate = decMs > 0 ? Double(nDecToks) * 1e3 / decMs : 0
            let cpuPerDecTok = nDecToks > 0 ? cpuDec / Double(nDecToks) : 0
            let st = await sess.getStats()
            let m4 = await sess.getM4Stats()
            let gdnMs = await sess.msAneGdn
            let qsaMs = await sess.msAneQsa
            let qsaMMs = await sess.msQsaMetal
            let hdMs  = await sess.msAneHead
            let mtpMs = await sess.msMtpTotal
            let mCuMs = await sess.msMtpCatchup
            let rbMs  = await sess.msRollback
            let gpuLW = await sess.msGpuLayersWall
            let anePreW = await sess.msAnePreWall
            let anePostW = await sess.msAnePostWall
            let cycs  = await sess.mtpCycles
            let accT  = await sess.mtpAcceptedTotal
            let dftT  = await sess.mtpDraftedTotal
            let pAcc  = await sess.mtpPosAcc
            let hitRate = (st.slru_hits + st.slru_misses > 0)
                ? 100.0 * Double(st.slru_hits) / Double(st.slru_hits + st.slru_misses) : 0.0
            let mtpHitRate = (st.mtp_hits + st.mtp_misses > 0)
                ? 100.0 * Double(st.mtp_hits) / Double(st.mtp_hits + st.mtp_misses) : 0.0
            let aneTel = await sess.getAneTelemetry()
            let aneL   = sess.aneLayerCount

            let modeLabel = enableMtp
                ? String(format: "MTP%d Interleaved %d/40L ANE INT8 + %d/40L Metal4 NAX", mtpMode, aneL, 40 - aneL)
                : String(format: "T=1 Interleaved %d/40L ANE INT8 + %d/40L Metal4 NAX", aneL, 40 - aneL)
            emit(String(format: "[%@] ANE_VERIFY | arch=%@ layers=%d/40 (%d/10 chunks) | calls=%llu (session=%llu) | ane_host_ms=%.1f (%.1f ms/cyc)",
                        tag, aneTel.arch, aneL, sess.aneBundleCount, aneTel.calls, aneTel.sessionCalls,
                        aneTel.ms, cycs > 0 ? aneTel.ms / Double(cycs) : aneTel.ms))
            let cliComp = hybridCompressedMemMBPublic()
            emit(String(format: "[%@] DECODE (%@): %d tok in %.1f ms -> %.2f tok/s (med_cyc=%.1f ms) | first_cyc=%.1f ms max_cyc=%.1f ms | fp=%.1f MB | avail=%.1f MB | comp=%.0f MB (life=%.0f MB) | wired=%.0f%% | thermal=%@",
                        tag, modeLabel, nDecToks, decMs, decRate, medCyc, firstCycle, cycTimes.last ?? 0,
                        hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(),
                        cliComp.nowMB, cliComp.lifetimeMB, q4h_m4_system_wired_frac() * 100.0, hybridThermalStrPublic()))
            if enableMtp && cycs > 0 {
                let c = Double(cycs)
                if MTPDraftBudget.splitModes.contains(mtpMode) {
                    let blocks = await sess.splitBlocks
                    let tail = await sess.splitTailRows
                    if mtpMode > 7 {
                        let more = pAcc[7..<mtpMode].map(String.init).joined(separator: ",")
                        emit("[\(tag)] MTP_WIDE accepted8_onward=\(more)")
                    }
                    emit("[\(tag)] MTP_SPLIT blocks=\(blocks) tail_rows=\(tail) accepted6=\(pAcc[5]) accepted7=\(pAcc[6])")
                }
                if let finish = await sess.finishStats {
                    emit("[\(tag)] MTP_FINISH tried=\(finish.tried) accepted=\(finish.accepted)")
                }
                let mode = await sess.lookupMode
                if mode.minimum > 0 {
                    let proposed = await sess.lookupDrafted
                    let accepted = await sess.lookupAccepted
                    emit("[\(tag)] HISTORY drafted=\(proposed) accepted=\(accepted) min=\(mode.minimum) consensus=\(mode.consensus ? 1 : 0)")
                }
                emit(String(format: "[%@] MTP%d STATS | cycles=%d drafted=%d accepted=%d (%.1f%%) | committed=%.2f tok/cyc | pos_acc=(%.2f,%.2f,%.2f,%.2f,%.2f) | mtp=%.1f ms/cyc (catchup=%.1f mtp_hit=%.1f%%) rb=%.2f ms/cyc",
                            tag, mtpMode, cycs, dftT, accT, 100.0 * Double(accT) / Double(max(1, dftT)),
                            Double(accT + cycs) / c,
                            Double(pAcc[0]) / c, Double(pAcc[1]) / c, Double(pAcc[2]) / c, Double(pAcc[3]) / c, Double(pAcc[4]) / c,
                            mtpMs / c, mCuMs / c, mtpHitRate, rbMs / c))
                await sess.printCopyStats()
                // The aggregate read count also includes the PLE gather, timed separately.
                let expertBytes = Double(m4.trunk_read_bytes + m4.mtp_read_bytes)
                emit(String(format: "[%@] PROFILE/CYC (%.1f ms) | ANE(GDN=%.1f QSA=%.1f QSA_M=%.1f Pre=%.1f Post=%.1f) | GpuL=%.1f HeadWall=%.1f | SSD=%.1f (%.1f MB, %.2f GB/s) | PLE=%.1f | MTP=%.1f RB=%.2f | SLRU=%.1f%%",
                            tag, decMs / c,
                            gdnMs / c, qsaMs / c, qsaMMs / c, anePreW / c, anePostW / c,
                            gpuLW / c, hdMs / c,
                            st.ms_ssd_io / c, expertBytes / (1e6 * c),
                            st.ms_ssd_io > 0 ? expertBytes / (1e6 * st.ms_ssd_io) : 0.0,
                            m4.ms_embed_ple / c, mtpMs / c, rbMs / c, hitRate))
                if profileCycles {
                    if let shared = await sess.sharedDecodeStats() {
                        emit(String(format: "[%@] ANE_SHARED_VERIFY worker=%d calls=%llu join_ms=%.2f",
                                    tag, shared.worker ? 1 : 0, shared.calls, shared.waitMs))
                        if shared.mode != "task" || shared.drainMs > 0 {
                            emit(String(format: "[%@] ANE_SUBMIT mode=%@ dispatch_ms=%.3f encode_ms=%.3f drain_ms=%.3f",
                                        tag, shared.mode, shared.dispatchMs, shared.encodeMs, shared.drainMs))
                            if shared.coreWallMs > 0 {
                                emit(String(format: "[%@] ANE_SHARED_COREAI calls=%llu wall_ms=%.3f thread_cpu_ms=%.3f",
                                            tag, shared.calls, shared.coreWallMs, shared.coreThreadMs))
                            }
                        }
                    }
                    // GpuL is the host interval, including waits. These sums use
                    // only available Metal timestamps. Both expert command buffers
                    // can carry routed work, even when the shared expert is on ANE.
                    emit(String(format: "[%@] METAL/CYC trunk_ms=%.2f experts_ms=%.2f | decode_misses trunk=%llu draft=%llu",
                                tag, m4.ms_trunk_gpu / c, (m4.ms_moe_gpu + m4.ms_shexp) / c,
                                st.slru_misses, st.mtp_misses))
                    emit(String(format: "[%@] READS/CYC trunk_MB=%.3f trunk_ms=%.3f draft_MB=%.3f draft_ms=%.3f other_MB=%.3f",
                                tag, Double(m4.trunk_read_bytes) / (1e6 * c), m4.ms_moe_io / c,
                                Double(m4.mtp_read_bytes) / (1e6 * c), m4.ms_mtp_io / c,
                                (Double(st.ssd_bytes_read) - expertBytes) / (1e6 * c)))
                }
            }
            emit("[\(tag)] TASK prefill \(HybridTaskCounters.delta(from: preStart, to: preEnd))")
            if nDecToks > 0 {
                emit("[\(tag)] TASK decode \(HybridTaskCounters.delta(from: decStart, to: decEnd))")
            }
            let digest = genToks.reduce(UInt64(14695981039346656037)) { ($0 ^ UInt64(UInt32(bitPattern: $1))) &* 1099511628211 }
            emit(String(format: "[%@] WORK | CPU_ms/tok prefill=%.3f decode=%.3f | prefill_read_GB=%.3f decode_read_MB/tok=%.3f | token_hash=%016llx",
                        tag, cpuPre / Double(ptoks.count), cpuPerDecTok,
                        Double(preReadBytes) / 1e9, nDecToks > 0 ? Double(st.ssd_bytes_read) / (1e6 * Double(nDecToks)) : 0, digest))
            if let key = expectedPasskey {
                let status = genText.contains(key) ? "PASS" : "MISSING"
                emit("[\(tag)] PASSKEY \(status)")
            }
            emit("[\(tag)] TOKEN_IDS_HEAD16: \(Array(genToks.prefix(16)))")
            emit("[\(tag)] TEXT:\n\(genText.prefix(400))")
            if args.contains("-test_unlock_trim") && runIdx == 1 {
                let availBefore = hybridAvailMemMBPublic()
                await sess.unlockSlab()
                let recMB = await sess.trimColdSlru(targetAvailMB: 2600.0, minKeepFrac: 0.45, pressureLevel: 0)
                emit(String(format: "[UNLOCK_TRIM_TEST] reclaimed=%.1f MiB | avail: %.0f -> %.0f MiB",
                            recMB, availBefore, hybridAvailMemMBPublic()))
            }
            if followup && runIdx == 1 {
                // The last prediction has not been passed back as an input.
                // Include it once, then close the assistant turn if needed.
                carried = ptoks.count + genToks.count - 1
                let close = await sess.isEog(curTok) ? "" : "<|im_end|>"
                let question = "\(close)\n<|im_start|>user\nQuote the entire CRITICAL AUDIT NOTE verbatim, including its passkey and target rate. Then cite its section number.<|im_end|>\n<|im_start|>assistant\n\(thinkSuffix)"
                nextPrompt = [curTok] + (await sess.tokenize(question))
            }
        }
    } catch {
        emit("ERROR in full hybrid engine: \(error)")
        if CoreAICacheGuard.noCacheMutations {
            fflush(stdout)
            Darwin.exit(2)
        }
    }

    if args.contains("-purge_cache") && !CoreAICacheGuard.noCacheMutations {
        emit("\n--- [CLEANUP] Purging AIModelCache ---")
        try? AIModelCache.default.deleteAll()
    }
    emit(String(format: "=== ANEMLL-FORGE QWEN4-35B-A3B DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%@ ===",
                hybridPhysFootprintMBPublic(), hybridAvailMemMBPublic(), hybridThermalStrPublic()))
    fflush(stdout)
    Darwin.exit(0)
}


// Content-type decode prompts for `-prompt <kind>` (the same texts go to other engines through
// build_m5max/splash_bench.py): speculative decoding accepts very different draft lengths on prose, code,
// structured data and non-English text.
let hybridContentPrompts: [String: String] = [
    "math": "Explain why the sum of the first n odd numbers is n squared. Give a geometric proof and an algebraic proof with examples.",
    "travel": "Plan a week of car-free travel through northern Italy for a visitor who enjoys gardens and architecture. Explain your choices.",
    "data": "Give a CSV example with twelve fictional museum exhibits, their opening years, countries, themes and daily visitor counts. Then group by theme.",
    "story": "Tell a short original story about two friends restoring an abandoned garden. Use dialogue and a surprising ending.",
    "spanish": "Explain in Spanish why a rainbow forms, how dispersion works and why a secondary rainbow has reversed colors.",
    "sql": "Design a small library database in SQL. Include tables, constraints, sample data and a query for overdue loans.",
    "python": "Write a Python module that parses a large CSV file in streaming fashion, validates each row against a schema, and reports per-column statistics. Include type hints, docstrings and unit tests.",
    "json": "Produce a JSON document describing a fictional company's organization: 4 departments, each with a manager, 5 employees with ids, roles, start dates and skills, and a list of 3 projects with budgets and milestones."
]
