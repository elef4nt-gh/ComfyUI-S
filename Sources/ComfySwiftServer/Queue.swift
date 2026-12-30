// Prompt queue, history and the single execution thread (MLX work stays on one thread).

import CryptoKit
import ComfyStorage
import Foundation
import MLX
import SDXLEngine

struct QueueItem {
    let number: Double
    let id: String
    let prompt: JSON
    let extraData: JSON
    let outputs: [String]
    let clientId: String?
    let createTime: Int

    var asArray: [Any] { [number, id, prompt, extraData, outputs] }
}

/// Text encoders and VAE encode: always kept in the result cache. Other nodes when they took noticeable time.
func isCacheableNode(_ cls: String) -> Bool {
    cls.contains("TextEncode") || cls.contains("VAEEncode") || cls == "SDMLXQwen21Conditioning" || cls == "SDMLX_MOSSAnyPaintEncode" || cls == "Krea2AnyPaintEncode" || cls == "MOSSImageControl" || cls == "Krea2ControlImageEncode"
}

/// prompt id -> node id -> text an encoder received during that run
nonisolated(unsafe) var runtimeTexts: [String: [String: String]] = [:]

final class PromptQueue: @unchecked Sendable {
    private let lock = NSLock()
    private let signal = DispatchSemaphore(value: 0)
    private var pending: [QueueItem] = []
    private var running: QueueItem?
    private var history: [(id: String, entry: JSON)] = []
    private var interruptFlag = false
    private var freeFlag = false
    /// memory pressure reported by macOS (0 none, 1 warning, 2 critical), handled between jobs
    private var pressureLevel = 0
    private var pressureSource: DispatchSourceMemoryPressure?
    private(set) var counter = 0
    let hub: Hub
    let env: Environment

    init(hub: Hub, env: Environment) {
        self.hub = hub
        self.env = env
    }

    func nextNumber() -> Int {
        lock.lock(); defer { lock.unlock() }
        counter += 1
        return counter - 1
    }

    func enqueue(_ item: QueueItem) {
        lock.lock()
        pending.append(item)
        pending.sort { $0.number < $1.number }
        lock.unlock()
        broadcastStatus()
        signal.signal()
    }

    var remaining: Int {
        lock.lock(); defer { lock.unlock() }
        return pending.count + (running == nil ? 0 : 1)
    }

    func snapshot() -> (running: [QueueItem], pending: [QueueItem], history: [(id: String, entry: JSON)]) {
        lock.lock(); defer { lock.unlock() }
        return (running.map { [$0] } ?? [], pending, history)
    }

    func historyJSON(maxItems: Int? = nil, id: String? = nil) -> JSON {
        lock.lock(); defer { lock.unlock() }
        var out: JSON = [:]
        if let id {
            if let h = history.first(where: { $0.id == id }) { out[id] = h.entry }
            return out
        }
        let items = maxItems.map { Array(history.suffix(max(0, $0))) } ?? history
        for h in items { out[h.id] = h.entry }
        return out
    }

    func deleteHistory(_ ids: [String]?) {
        lock.lock()
        if let ids { history.removeAll { ids.contains($0.id) } } else { history.removeAll() }
        lock.unlock()
    }

    func deletePending(_ ids: [String]?) {
        lock.lock()
        if let ids { pending.removeAll { ids.contains($0.id) } } else { pending.removeAll() }
        lock.unlock()
        broadcastStatus()
    }

    func interrupt(_ id: String? = nil) {
        lock.lock()
        if running != nil && (id == nil || running?.id == id) { interruptFlag = true }
        lock.unlock()
    }

    /// POST /free: unload all models (between jobs, on the executor thread)
    func requestFree() {
        lock.lock(); freeFlag = true; lock.unlock()
        signal.signal()
    }

    /// Listens for macOS memory pressure; the worker frees memory once no job is running.
    func watchMemoryPressure() {
        let src = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global(qos: .utility))
        src.setEventHandler { [weak self, weak src] in
            guard let self, let ev = src?.data else { return }
            let level = ev.contains(.critical) ? 2 : (ev.contains(.warning) ? 1 : 0)
            guard level > 0 else { return }
            self.lock.lock(); self.pressureLevel = max(self.pressureLevel, level); self.lock.unlock()
            self.signal.signal()
        }
        src.resume()
        pressureSource = src
    }

    // Keep cancellation latched until the worker takes the next job. A progress
    // callback may ignore its return value, and must not consume the request.
    private func interrupted(_ id: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return interruptFlag && running?.id == id
    }

    func broadcastStatus() {
        hub.send("status", ["status": ["exec_info": ["queue_remaining": remaining]]])
    }

    // MARK: Worker

    /// COMFYSWIFT_DEVICE=cpu: development runs while the GPU is needed elsewhere (stops instead of using it)
    static let cpuOnly = ProcessInfo.processInfo.environment["COMFYSWIFT_DEVICE"] == "cpu"

    func startWorker() {
        let t = Thread { [self] in
            while true {
                signal.wait()
                lock.lock()
                if freeFlag {
                    freeFlag = false
                    lock.unlock()
                    env.freeModels()
                    lock.lock()
                }
                if pressureLevel > 0, pending.isEmpty {
                    let critical = pressureLevel >= 2
                    pressureLevel = 0
                    lock.unlock()
                    env.relieveMemoryPressure(critical: critical)
                    lock.lock()
                }
                guard !pending.isEmpty else { lock.unlock(); continue }
                let item = pending.removeFirst()
                running = item
                interruptFlag = false
                lock.unlock()
                broadcastStatus()
                let entry = RunCancellation.$probe.withValue({ [self, id = item.id] in interrupted(id) }) {
                    Self.cpuOnly ? try! onCPU { execute(item) } : execute(item)
                }
                lock.lock()
                running = nil
                history.append((item.id, entry))
                if history.count > 10000 { history.removeFirst() }
                if pressureLevel > 0 && pending.isEmpty { signal.signal() }  // pressure arrived during the job
                lock.unlock()
                broadcastStatus()
            }
        }
        t.stackSize = 64 << 20
        t.name = "comfy-swift-executor"
        t.start()
    }

    private func execute(_ item: QueueItem) -> JSON {
        var messages: [[Any]] = []
        func emit(_ type: String, _ data: JSON, record: Bool = false) {
            var d = data
            d["prompt_id"] = item.id
            if record {
                d["timestamp"] = nowMillis()
                messages.append([type, d])
            }
            hub.send(type, d, to: item.clientId)
        }

        let metadata = MetadataSettings.forNextJob()
        resultCache.prepareForPNGMetadata(metadata.png)
        env.updateMemoryPolicy()
        let t0 = Date()
        peakMonitor.beginJob()
        var cacheHits = 0
        let jobID = item.id.prefix(8)
        let waited = Double(max(0, nowMillis() - item.createTime)) / 1000
        log("▶ Prompt \(jobID) · \(item.prompt.count) nodes · queued \(String(format: "%.2f", waited)) s")
        log("  MLX \(Self.cpuOnly ? "CPU" : "Metal") · \(currentPolicy.name) · app \(gbString(physFootprint())) · system available \(gbString(systemAvailableMemory()))")
        emit("execution_start", [:], record: true)

        // the definitions /prompt validated against (cached scan of the model folders)
        let nodes = nodeInfoCache.get { makeNodes(env: self.env) }
        var results: [String: NodeResult] = [:]
        defer { runtimeTexts[item.id] = nil }
        var executed: [String] = []
        var outputsUI: JSON = [:]
        var meta: JSON = [:]

        // Which output slots of each node are consumed by other nodes
        var used: [String: Set<Int>] = [:]
        for (_, n) in item.prompt {
            guard let inputs = (n as? JSON)?["inputs"] as? JSON else { continue }
            for (_, v) in inputs {
                if let link = v as? [Any], link.count == 2, let src = link[0] as? String ?? (link[0] as? NSNumber)?.stringValue,
                   let slot = asInt(link[1]) {
                    used[src, default: []].insert(slot)
                }
            }
        }

        // live previews for 🍏 SDMLX Save Image nodes
        let routes = previewRoutes(item.prompt)

        // Layout, notes and disconnected nodes can change without altering sampler inputs.
        // Include the actual export payload in the save node's cache key only.
        lazy var videoMetadata: [String: String] = {
            var values: JSON = ["prompt": item.prompt]
            if let info = item.extraData["extra_pnginfo"] as? JSON, let workflow = info["workflow"] as? JSON {
                values["workflow"] = workflow
            }
            return values.compactMapValues { value in
                guard let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes]) else { return nil }
                return String(decoding: data, as: UTF8.self)
            }
        }()
        func videoTags(_ cls: String, _ inputs: JSON) -> [String: String] {
            guard metadata.mp4 else { return [:] }
            if cls == "SaveVideo" { return videoMetadata }
            if cls == "VHS_VideoCombine", inputs["format"] as? String != "image/gif",
               asBool(inputs["save_metadata"]) != false { return videoMetadata }
            return [:]
        }

        // Input signatures (class, literal values, upstream signatures; files by size and date).
        var sigs: [String: String] = [:]
        func signature(_ id: String, depth: Int = 0) -> String {
            if let s = sigs[id] { return s }
            guard depth < 500, let node = item.prompt[id] as? JSON else { return "?" }
            var parts = [id, node["class_type"] as? String ?? ""]
            let inputs = (node["inputs"] as? JSON) ?? [:]
            let tags = videoTags(node["class_type"] as? String ?? "", inputs)
            if let prompt = tags["prompt"] { parts += ["mp4", prompt, tags["workflow"] ?? ""] }
            for k in inputs.keys.sorted() {
                let v = inputs[k]!
                if let link = v as? [Any], link.count == 2,
                   let src = link[0] as? String ?? (link[0] as? NSNumber)?.stringValue, let slot = asInt(link[1]) {
                    parts.append("\(k)=@{\(signature(src, depth: depth + 1))}:\(slot)")
                } else {
                    parts.append("\(k)=" + String(decoding: jsonData(v), as: UTF8.self))
                    if let name = v as? String, ["image", "video", "audio", "file"].contains(k) {
                        for root in [env.inputDir, env.outputDir, env.tempDir] {
                            let clean = name.replacingOccurrences(of: " [output]", with: "").replacingOccurrences(of: " [input]", with: "")
                                .replacingOccurrences(of: " [temp]", with: "")
                            if let u = LibraryBrowser.mediaFile(env, root: root, name: clean), let a = try? FileManager.default.attributesOfItem(atPath: u.path) {
                                parts.append("\((a[.size] as? Int) ?? 0)@\((a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)")
                                break
                            }
                        }
                    }
                    parts += env.weightFileVersions(v)
                }
            }
            let s = SHA256.hash(data: Data(parts.joined(separator: "|").utf8)).map { String(format: "%02x", $0) }.joined()
            sigs[id] = s
            return s
        }

        func linkSource(_ v: Any) -> String? {
            guard let link = v as? [Any], link.count == 2 else { return nil }
            return link[0] as? String ?? (link[0] as? NSNumber)?.stringValue
        }
        var generatorMemo: [String: Bool] = [:]
        /// true if the node or anything upstream generates text (prompt enhancer)
        func feedsGenerator(_ id: String) -> Bool {
            if let m = generatorMemo[id] { return m }
            generatorMemo[id] = false  // cycle guard
            guard let node = item.prompt[id] as? JSON, let cls = node["class_type"] as? String else { return false }
            let r = cls.contains("TextGenerate") || cls.contains("MagicPrompt") || ((node["inputs"] as? JSON) ?? [:]).values.contains { linkSource($0).map(feedsGenerator) ?? false }
            generatorMemo[id] = r
            return r
        }

        /// the node and everything it depends on
        func upstream(_ id: String) -> Set<String> {
            var seen: Set<String> = [], open = [id]
            while let n = open.popLast() {
                guard seen.insert(n).inserted, let inputs = (item.prompt[n] as? JSON)?["inputs"] as? JSON else { continue }
                open += inputs.values.compactMap(linkSource)
            }
            return seen
        }
        // A whole cached output can bypass the generator node. Honor an
        // explicit opt-out even then. Linked switches are resolved at execution.
        if env.hasKeptGenerator {
            let active = item.outputs.reduce(into: Set<String>()) { $0.formUnion(upstream($1)) }
            let generators = active.compactMap { id -> JSON? in
                guard let node = item.prompt[id] as? JSON, let cls = node["class_type"] as? String,
                      cls == "SDMLXTextGenerateQwen21" || cls == "TextGenerateV2" else { return nil }
                return node["inputs"] as? JSON
            }
            if !generators.isEmpty, generators.allSatisfy({
                linkSource($0["keep_model_loaded"] ?? false) == nil && asBool($0["keep_model_loaded"]) != true
            }) {
                env.dropKeptGenerator("keep_model_loaded off")
            }
        }
        // what this run takes from the cache, for the editor's display
        var planned: Set<String> = [], reused: [String] = []
        func plan(_ id: String) {
            guard planned.insert(id).inserted, let node = item.prompt[id] as? JSON else { return }
            if node["class_type"] as? String != "SDMLX_SaveContainer", resultCache.find(signature(id), used: used[id] ?? [], env: env) != nil { reused.append(id); return }
            ((node["inputs"] as? JSON) ?? [:]).values.compactMap(linkSource).forEach(plan)
        }
        item.outputs.forEach(plan)
        emit("execution_cached", ["nodes": reused], record: true)

        var currentNode: String?
        var activeNodes: Set<String> = []
        func run(_ id: String) throws {
            try RunCancellation.check()
            if results[id] != nil { return }
            // /prompt already refuses loops; this keeps the server alive if one gets here anyway
            guard activeNodes.insert(id).inserted else { throw NodeError("Circular link: node \(id) depends on itself through other nodes") }
            defer { activeNodes.remove(id) }
            guard let node = item.prompt[id] as? JSON, let cls = node["class_type"] as? String, let def = nodes[cls] else {
                throw NodeError("Node \(id) is missing from the workflow")
            }
            if cls != "SDMLX_SaveContainer", let hit = resultCache.find(signature(id), used: used[id] ?? [], env: env) {
                results[id] = hit.result
                runtimeTexts[item.id, default: [:]].merge(hit.texts) { a, _ in a }
                cacheHits += 1
                log("  \(cls) #\(id) · cached")
                if let ui = hit.result.ui {
                    meta[id] = ["node_id": id, "display_node": id, "parent_node": NSNull(), "real_node_id": id]
                    outputsUI[id] = ui
                    emit("executed", ["node": id, "display_node": id, "output": ui])
                }
                return
            }
            var resolved: [String: Any] = [:]
            let rawInputs = (node["inputs"] as? JSON) ?? [:]
            var skip: Set<String> = []
            if let lazy = def.lazyOn {
                var decider = rawInputs[lazy.input]
                if let link = decider as? [Any], link.count == 2,
                   let src = link[0] as? String ?? (link[0] as? NSNumber)?.stringValue, let slot = asInt(link[1]) {
                    try run(src)
                    decider = results[src].flatMap { slot < $0.outputs.count ? $0.outputs[slot] : nil }
                }
                skip = lazy.skip(decider)
            }
            // Inputs fed by a prompt generator first: it unloads the image models and needs ~20 GB itself, so it should
            // run before this job loads them (Swift dictionaries have no stable order). Then by name, for reproducible runs.
            let ordered = rawInputs.filter { !skip.contains($0.key) }.sorted { a, b in
                let ga = linkSource(a.value).map(feedsGenerator) ?? false, gb = linkSource(b.value).map(feedsGenerator) ?? false
                return ga != gb ? ga : a.key < b.key
            }
            for (k, v) in ordered {
                if let link = v as? [Any], link.count == 2,
                   let src = link[0] as? String ?? (link[0] as? NSNumber)?.stringValue, let slot = asInt(link[1]) {
                    try run(src)
                    guard let r = results[src], slot < r.outputs.count, let value = r.outputs[slot] else {
                        throw NodeError("Input \(k) on node \(id) has no value")
                    }
                    resolved[k] = value
                } else {
                    // the editor wraps list values, so that they are not taken for links
                    resolved[k] = (v as? JSON)?["__value__"] ?? v
                }
            }
            currentNode = id
            try RunCancellation.check()
            resolved = try def.resolveModels(resolved, executing: true)
            // the text each encoder really received (also generated prompts), for SaveImage's sdmlx_positive_prompt
            if PromptImage.encoders[cls] != nil || cls.lowercased().contains("textencode") {
                for f in PromptImage.textFields + PromptImage.promptFields {
                    if let t = resolved[f] as? String { runtimeTexts[item.id, default: [:]][id] = t; break }
                    if case .string(let t)? = resolved[f] as? Value { runtimeTexts[item.id, default: [:]][id] = t; break }
                }
            }
            emit("executing", ["node": id, "display_node": id])
            logNodeSettings(cls, id: id, inputs: resolved)
            var progressLog = NodeProgressLog()
            var ctx = NodeContext(
                embedPNGMetadata: metadata.png, videoTags: videoTags(cls, resolved),
                promptId: item.id, nodeId: id, prompt: item.prompt, extraData: item.extraData, env: env,
                progress: { [self] value, max in
                    if let line = progressLog.line(value, of: max) {
                        if value == max { log("  " + line) }
                        else { print("\r  " + line); fflush(stdout) }
                    }
                    emit("progress", ["value": value, "max": max, "node": id])
                    emit("progress_state", ["nodes": [id: [
                        "value": value, "max": max, "state": "running", "node_id": id, "prompt_id": item.id,
                        "display_node_id": id, "parent_node_id": NSNull(), "real_node_id": id,
                    ]]])
                    return !interrupted(item.id)
                },
                preview: { [self] image in hub.sendPreview(image, to: item.clientId, nodeId: id, promptId: item.id) },
                usedOutputs: used[id] ?? [])
            if let route = routes[id] {
                ctx.previewTargets = route.targets
                ctx.previewMethod = route.method
                ctx.previewArea = route.area
                ctx.routedPreview = { [self] jpeg in
                    for t in route.targets { hub.sendPreview(jpeg, to: item.clientId, nodeId: t, promptId: item.id) }
                }
            }
            if routes.values.contains(where: { $0.targets.contains(id) }) {
                // the frontend drops a node's previews when it starts running: the save node then shows its saved image
                emit("progress_state", ["nodes": [id: [
                    "value": 0, "max": 1, "state": "running", "node_id": id, "prompt_id": item.id,
                    "display_node_id": id, "parent_node_id": NSNull(), "real_node_id": id,
                ]]])
            }
            let tn = Date()
            peakMonitor.beginNode()
            try RunCancellation.check()
            let r = try withError { try def.run(resolved, ctx) }
            // Drop optional weights at a node boundary, even during a long
            // queue. The pressure callback itself must never touch MLX.
            if env.hasKeptGenerator {
                lock.lock()
                let underPressure = pressureLevel > 0
                lock.unlock()
                if underPressure { env.dropKeptGenerator("memory pressure") }
            }
            try RunCancellation.check()
            let duration = Date().timeIntervalSince(tn)
            let peak = peakMonitor.finishNode()
            if duration >= 0.05 || def.outputNode {
                log("  \(cls) #\(id) · \(String(format: "%.2f", duration)) s · peak \(gbString(peak))")
            }
            results[id] = r
            let always = isCacheableNode(cls) || def.outputNode
            if cls != "SDMLX_SaveContainer", always || Date().timeIntervalSince(tn) > 0.2 {
                let above = upstream(id)
                resultCache.store(signature(id), r, texts: (runtimeTexts[item.id] ?? [:]).filter { above.contains($0.key) },
                                  force: always, limit: env.resultCacheLimit)
            }
            executed.append(id)
            meta[id] = ["node_id": id, "display_node": id, "parent_node": NSNull(), "real_node_id": id]
            if let ui = r.ui {
                outputsUI[id] = ui
                emit("executed", ["node": id, "display_node": id, "output": ui])
            }
        }

        var status: JSON
        do {
            let outputIds = item.outputs.sorted { (Int($0) ?? 0) < (Int($1) ?? 0) }
            for id in outputIds.filter(feedsGenerator) + outputIds.filter({ !feedsGenerator($0) }) { try run(id) }
            try RunCancellation.check()
            emit("execution_success", [:], record: true)
            status = ["status_str": "success", "completed": true, "messages": messages]
            log("Prompt executed in \(String(format: "%.2f", Date().timeIntervalSince(t0))) seconds · \(jobID) · \(executed.count) executed · \(cacheHits) cached · peak \(gbString(peakMonitor.jobHighWaterMark()))")
        } catch {
            let interrupted: Bool
            if case SDXLError.interrupted = error { interrupted = true } else { interrupted = self.interrupted(item.id) }
            let nid = currentNode ?? ""
            let cls = ((item.prompt[nid] as? JSON)?["class_type"] as? String) ?? ""
            if interrupted {
                emit("execution_interrupted", ["node_id": nid, "node_type": cls, "executed": executed], record: true)
                log("Prompt \(jobID) interrupted at \(cls) #\(nid) after \(String(format: "%.2f", Date().timeIntervalSince(t0))) s")
            } else {
                emit("execution_error", [
                    "node_id": nid, "node_type": cls, "executed": executed,
                    "exception_message": error.localizedDescription, "exception_type": String(describing: type(of: error)),
                    "traceback": [String](), "current_inputs": [String: Any](), "current_outputs": [String: Any](),
                ], record: true)
                log("ERROR · Prompt \(jobID) · \(cls) #\(nid) · \(error.localizedDescription)")
            }
            status = ["status_str": "error", "completed": false, "messages": messages]
        }
        hub.send("executing", ["node": NSNull(), "prompt_id": item.id], to: item.clientId)
        Memory.clearCache()

        var extra = item.extraData
        extra.removeValue(forKey: "auth_token_comfy_org")
        extra.removeValue(forKey: "api_key_comfy_org")
        return [
            "prompt": [item.number, item.id, item.prompt, extra, item.outputs],
            "outputs": outputsUI, "status": status, "meta": meta,
        ]
    }
}
