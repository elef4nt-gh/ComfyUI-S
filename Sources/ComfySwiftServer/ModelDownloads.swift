// Model downloads: Resources/models.json lists every model the shipped templates and the setup assistant need (fixed
// revision, size, SHA-256). The server loads them into the models folder; the app's assistant and the editor
// (web/model_downloads.js) only show the state and start or stop a download.
//
// A file is written to "<name>.part" and renamed once its checksum is right, so nothing half finished ever shows up in a
// model menu. After an interruption (network, quit, sleep) the next start continues where the .part file ends.

import CryptoKit
import Foundation
import SDXLEngine

struct CatalogModel {
    struct File { let name: String; let url: URL; let size: Int; let sha256: String? }
    let id, title, dir, license, page: String
    let gated, folder: Bool
    let setup: String?
    let files: [File]
    var size: Int { files.reduce(0) { $0 + $1.size } }

    static func load(_ url: URL) -> [String: CatalogModel] {
        guard let d = try? Data(contentsOf: url), let j = parseJSON(d) as? [String: JSON] else { return [:] }
        var out: [String: CatalogModel] = [:]
        for (id, m) in j {
            let files = (m["files"] as? [JSON] ?? []).compactMap { f -> File? in
                guard let n = f["name"] as? String, let u = (f["url"] as? String).flatMap(URL.init), let s = asInt(f["size"]) else { return nil }
                return File(name: n, url: u, size: s, sha256: f["sha256"] as? String)
            }
            out[id] = CatalogModel(id: id, title: m["title"] as? String ?? id, dir: m["dir"] as? String ?? "", license: m["license"] as? String ?? "",
                                   page: m["page"] as? String ?? "", gated: asBool(m["gated"]) ?? false, folder: asBool(m["folder"]) ?? false,
                                   setup: m["setup"] as? String, files: files)
        }
        return out
    }
}

final class ModelDownloads: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let catalog: [String: CatalogModel]
    private let env: Environment
    private let root: URL  // the models folder that receives downloads

    private struct Progress { var state: String; var received = 0; var error: String?; var moved = Date() }
    private let lock = NSLock()
    private var states: [String: Progress] = [:]
    private var queue: [String] = []
    private var current: String?
    private var cancelled = false

    // the running transfer
    private var session: URLSession!
    private var task: URLSessionDataTask?
    private var handle: FileHandle?
    private var rangeStart: Int?
    private var transferError: Error?
    private var writeBase = 0
    private var written = 0
    private let finished = DispatchSemaphore(value: 0)

    init(env: Environment, catalog: URL) {
        self.env = env
        self.catalog = CatalogModel.load(catalog)
        root = env.modelsRoot
        super.init()
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 60
        c.timeoutIntervalForResource = 7 * 86_400
        session = URLSession(configuration: c, delegate: self, delegateQueue: nil)
    }

    // MARK: State

    /// Special-purpose adapters and tools still require the catalog artifact.
    /// A matching architecture alone cannot identify a specific LoRA.
    private func installed(_ m: CatalogModel) -> ModelLocation? {
        if let part = ModelPart(rawValue: m.id) { return env.resolvePart(part) }
        if m.dir.split(separator: "/").first == "diffusion_models" { return env.templateCheckpoint(m) }
        switch m.id {
        case "sdxl_union_promax":
            return env.compatibleFile(in: env.controlNetDir, files: env.controlNetFiles(),
                                      preferred: m.files.map(\.name), matches: env.isUnionProMax)
        case "sdxl_vision_h":
            return env.compatibleFile(in: env.clipVisionDir, files: env.clipVisionFiles(),
                                      preferred: m.files.map(\.name), matches: env.isViTH)
        case "sdxl_faceid_plusv2":
            let names = env.ipAdapterFiles()
            for dir in [env.ipAdapterDir, env.controlNetDir] {
                if let adapter = env.compatibleFile(in: dir, files: names, preferred: m.files.map(\.name),
                                                    matches: env.isFaceIDPlusV2) { return adapter }
            }
            return nil
        case "moss_vae": return env.resolvePart(.small)
        case "gemma3": return env.gemma3Package()
        case "ltx23", "ltx23_dev": return env.ltx23Model(dev: m.id == "ltx23_dev")
        default: break
        }
        let parts = m.dir.split(separator: "/").map(String.init)
        let rest = parts.dropFirst().joined(separator: "/")
        let categoryDir = env.modelsRoot.appending(path: parts[0])
        if m.folder {
            for r in [env.modelsRoot] + env.extraModelRoots {
                let d = r.appending(path: m.dir)
                if m.files.allSatisfy({ FileManager.default.fileExists(atPath: d.appending(path: $0.name).path) }) { return (d, rest) }
            }
            return nil
        }
        guard let f = m.files.first else { return nil }
        let rel = rest.isEmpty ? f.name : rest + "/" + f.name
        func valid(_ u: URL) -> Bool { m.dir != "checkpoints" || isSDXLCheckpoint(u) }
        if let u = env.modelURL(categoryDir, rel), valid(u) { return (u, rel) }
        let name = f.name.lowercased()
        if let other = env.files(below: categoryDir, extensions: ["safetensors"]).first(where: { ($0 as NSString).lastPathComponent.lowercased() == name }),
           let u = env.modelURL(categoryDir, other), valid(u) { return (u, other) }
        return nil
    }

    /// Only the implicit companions can come from the selected container.
    /// A separate CLIP or VAE node still needs an entry in its own menu.
    private func resolved(_ ids: [String]) -> [String: ModelLocation] {
        var result: [String: ModelLocation] = [:]
        for id in ids {
            guard let m = catalog[id], let here = installed(m) else { continue }
            result[id] = here
            guard here.url.pathExtension == "sdmlx", let box = ModelContainer(here.url) else { continue }
            let implicit: [String: ModelPart]
            switch id {
            case "krea2_turbo": implicit = ["qwen3vl_4b": .vl4, "qwen_vae": .wan]
            case "moss_sft": implicit = ["moss_te": .moss, "moss_vae": .small]
            case "zimage_turbo": implicit = ["qwen3_4b": .qwen4, "flux_vae": .flux]
            case "qwen21": implicit = ["qwen21_vae": .qwen21]
            default: continue
            }
            for (key, kind) in implicit where ids.contains(key) {
                guard let url = box.part(kind.encoder ? "text_encoder" : "vae"),
                      let actual = env.partKind(url), kind.accepts(actual) else { continue }
                result[key] = (url, "")
            }
        }
        return result
    }

    var isBusy: Bool {
        lock.lock(); defer { lock.unlock() }
        return current != nil || !queue.isEmpty
    }

    private func hasMergedDMD(_ selection: String?, fallback: URL?) -> Bool {
        var url = fallback
        if let selection {
            if selection.hasPrefix("diffusion_models/") && selection.hasSuffix(".safetensors") {
                url = env.modelURL(env.diffusionModelsDir, String(selection.dropFirst("diffusion_models/".count))) ?? url
            } else if selection.hasPrefix("sdmlx/") && selection.hasSuffix(".sdmlx") {
                url = env.sdmlxPackageURL(String(selection.dropFirst("sdmlx/".count))) ?? url
            }
        }
        guard let url else { return false }
        let weights: URL?
        if url.pathExtension == "sdmlx" {
            weights = (try? MossModel.packageParts(url, modelsRoot: env.modelsRoot))?.transformer
                ?? ModelContainer(url)?.part("model")
        } else { weights = url }
        guard let weights, let baked = MossSpeedCache.merged(weights) else { return false }
        return MossSpeedCache.isDMD(baked)
    }

    func info(_ ids: [String], mossSelection: String? = nil) -> JSON {
        lock.lock(); let states = self.states; lock.unlock()
        let locations = resolved(ids)
        let includedDMD = ids.contains("moss_dmd8") && ids.contains("moss_sft")
            && hasMergedDMD(mossSelection, fallback: locations["moss_sft"]?.url)
        let items = ids.compactMap { id -> JSON? in
            guard let m = catalog[id] else { return nil }
            let here = locations[id]
            let p = states[id]
            var j: JSON = ["id": id, "title": m.title, "dir": m.dir, "size": m.size, "license": m.license, "page": m.page, "gated": m.gated,
                           "file": m.folder ? "" : m.files.first?.name ?? "", "folder": m.folder, "installed": here != nil,
                           "state": here != nil ? "done" : p?.state ?? "missing", "received": p?.received ?? partialBytes(m)]
            if id == "moss_dmd8", includedDMD {
                j["included"] = true
                j["installed"] = true
                j["state"] = "done"
            }
            if let here {
                j["rel"] = here.rel
                if here.url.pathExtension == "sdmlx" || m.id == "ltx23" || m.id == "ltx23_dev" {
                    if m.folder { j["file"] = (m.dir as NSString).lastPathComponent }
                    j["selection"] = (here.url.pathExtension == "sdmlx" ? "sdmlx/" : "diffusion_models/") + here.rel
                }
            }
            if let s = m.setup { j["setup"] = s }
            if here == nil, let e = p?.error { j["error"] = e }
            if here == nil, p?.state == "running", let t = p?.moved, Date().timeIntervalSince(t) > 12 {
                j["hint"] = "Waiting for data from Hugging Face. Interrupted transfers retry automatically. Check network access for comfyui-s-server if this persists."
            }
            return j
        }
        let sdxl = env.sdxlCheckpoints().first ?? env.sdxlPackages().first.map { "sdmlx/" + $0 }
        return ["items": items, "root": root.path, "free": freeBytes(), "sdxl": sdxl != nil, "sdxlSelection": sdxl ?? ""] as JSON
    }

    private func partialBytes(_ m: CatalogModel) -> Int {
        m.files.reduce(0) { sum, f in
            let u = root.appending(path: m.dir).appending(path: f.name)
            return sum + (fileSize(u) ?? fileSize(u.appendingPathExtension("part")) ?? 0)
        }
    }
    private func fileSize(_ u: URL) -> Int? { try? FileManager.default.attributesOfItem(atPath: u.path)[.size] as? Int }

    private func freeBytes() -> Int {
        var u = root  // the folder may not exist yet: ask the nearest one that does
        while !FileManager.default.fileExists(atPath: u.path), u.path != "/" { u.deleteLastPathComponent() }
        let v = try? u.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        let important = Int(v?.volumeAvailableCapacityForImportantUsage ?? 0)  // 0 on volumes that do not report it (exFAT, network)
        return important > 0 ? important : v?.volumeAvailableCapacity ?? 0
    }

    // MARK: Start and stop

    /// Queues the models that are missing. Returns a message when the disk is too small for all of them.
    func start(_ ids: [String]) -> String? {
        let locations = resolved(ids)
        let wanted = ids.compactMap { catalog[$0] }.filter { !$0.gated && locations[$0.id] == nil }
        for model in wanted where !model.folder {
            if let name = model.files.first?.name, FileManager.default.fileExists(atPath: root.appending(path: model.dir).appending(path: name).path) {
                return "An incompatible file already exists at \(model.dir)/\(name). Move or rename it before downloading."
            }
        }
        lock.lock(); defer { lock.unlock() }
        let new = wanted.filter { m in !queue.contains(m.id) && current != m.id }
        let open = new + queue.compactMap { catalog[$0] } + [current].compactMap { $0.flatMap { catalog[$0] } }
        let needed = open.reduce(0) { $0 + max(0, $1.size - partialBytes($1)) }
        let reserve = 5_000_000_000  // macOS itself needs room to breathe
        let free = freeBytes()
        if !new.isEmpty, needed + reserve > free {
            return "Insufficient disk space. The download needs \(Self.gb(needed)) plus a 5 GB reserve. Available: \(Self.gb(free)). Download folder: \(root.path)"
        }
        for m in new { states[m.id] = Progress(state: "queued", received: partialBytes(m)); queue.append(m.id) }
        if current == nil { next() }
        return nil
    }

    /// Stops a download. What has been loaded stays and is used when it is started again.
    func cancel(_ id: String) {
        lock.lock(); defer { lock.unlock() }
        queue.removeAll { $0 == id }
        if current == id { cancelled = true; task?.cancel() }
        states[id] = nil
    }

    private static func gb(_ n: Int) -> String { String(format: "%.1f GB", Double(n) / 1e9) }

    /// Starts the next model in the queue (lock held).
    private func next() {
        guard !queue.isEmpty else { current = nil; return }
        let id = queue.removeFirst()
        current = id
        cancelled = false
        states[id]?.state = "running"; states[id]?.moved = Date()
        Thread.detachNewThread { [self] in
            // keeps the Mac awake while models load
            let awake = ProcessInfo.processInfo.beginActivity(options: [.idleSystemSleepDisabled, .suddenTerminationDisabled], reason: "Model Download")
            defer { ProcessInfo.processInfo.endActivity(awake) }
            let m = catalog[id]!
            log("Downloading \(m.title) (\(Self.gb(m.size))) to \(root.appending(path: m.dir).path)")
            var message: String?
            do { try load(m); log("Download complete: \(m.title)") }
            catch { message = (error as? NodeError)?.message ?? error.localizedDescription }
            lock.lock()
            if cancelled { states[id] = nil }
            else if let message { states[id]?.state = "error"; states[id]?.error = message; log("Download failed: \(m.title): \(message)") }
            else { states[id] = nil }
            next()
            lock.unlock()
        }
    }

    // MARK: Transfer (download thread)

    private func load(_ m: CatalogModel) throws {
        let fm = FileManager.default
        var before = 0
        for f in m.files {
            let target = root.appending(path: m.dir).appending(path: f.name), part = target.appendingPathExtension("part")
            if fm.fileExists(atPath: target.path) { before += f.size; continue }  // never replaces a file of the user
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            // the same file already lies in another package (LTX-2.3 distilled and dev share 9 GB): copy it, which takes no
            // extra space on APFS
            if let twin = twin(of: f, not: target) {
                try? fm.removeItem(at: part)
                try fm.copyItem(at: twin, to: part)
                try fm.moveItem(at: part, to: target)
                before += f.size
                lock.lock(); states[m.id]?.received = before; lock.unlock()
                continue
            }
            var failures = 0
            while true {
                if (fileSize(part) ?? 0) > f.size { try? fm.removeItem(at: part) }
                let have = fileSize(part) ?? 0
                if have == f.size, fm.fileExists(atPath: part.path) { break }
                do {
                    try transfer(f, to: part, from: have, id: m.id, before: before, retry: failures > 0)
                    // A cleanly closed but incomplete response can still be resumed.
                    if (fileSize(part) ?? 0) < f.size { throw URLError(.networkConnectionLost) }
                }
                catch {
                    lock.lock(); let stop = cancelled; lock.unlock()
                    if stop || error is NodeError { throw error }
                    // network trouble: go on from where it stopped; progress starts the count again
                    failures = (fileSize(part) ?? 0) > have ? 1 : failures + 1
                    log("Download interrupted (attempt \(failures)): \(error.localizedDescription)")
                    if failures > 6 { throw NodeError("Connection interrupted: \(error.localizedDescription) Retry to resume the download.") }
                    Thread.sleep(forTimeInterval: Double(min(30, 1 << failures)))
                }
                lock.lock(); let stop = cancelled; lock.unlock()
                if stop { throw CancellationError() }
            }
            if let want = f.sha256 {
                lock.lock(); states[m.id]?.state = "checking"; lock.unlock()
                guard try Self.sha256(part) == want else {
                    try? fm.removeItem(at: part)
                    throw NodeError("File \(f.name) is corrupt. Download it again.")
                }
                lock.lock(); states[m.id]?.state = "running"; states[m.id]?.moved = Date(); lock.unlock()
            }
            try fm.moveItem(at: part, to: target)
            before += f.size
        }
    }

    private func twin(of f: CatalogModel.File, not target: URL) -> URL? {
        guard let sum = f.sha256 else { return nil }
        for m in catalog.values where m.folder {
            for g in m.files where g.sha256 == sum {
                let u = root.appending(path: m.dir).appending(path: g.name)
                if u != target, fileSize(u) == f.size { return u }
            }
        }
        return nil
    }

    private static func sha256(_ url: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        var sum = SHA256()
        while try autoreleasepool(invoking: {
            guard let d = try h.read(upToCount: 16 << 20), !d.isEmpty else { return false }
            sum.update(data: d)
            return true
        }) {}
        return sum.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func transfer(_ f: CatalogModel.File, to part: URL, from offset: Int, id: String, before: Int, retry: Bool) throws {
        if !FileManager.default.fileExists(atPath: part.path) {
            guard FileManager.default.createFile(atPath: part.path, contents: nil) else {
                throw NodeError("Cannot write to \(part.deletingLastPathComponent().path).")
            }
        }
        let h = try FileHandle(forWritingTo: part)
        defer { try? h.close() }
        try h.seekToEnd()
        var r = URLRequest(url: f.url)
        r.setValue("ComfyUI-S", forHTTPHeaderField: "User-Agent")
        // On a zero-byte failure retry the range endpoint starting at byte zero.
        // Fetch a fresh redirect rather than reusing a stale signed CDN URL.
        if retry { r.cachePolicy = .reloadIgnoringLocalCacheData }
        let ranged = offset > 0 || retry
        if ranged { r.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
        lock.lock()
        handle = h; rangeStart = ranged ? offset : nil; transferError = nil; writeBase = before + offset; written = 0
        states[id]?.received = before + offset
        let t = session.dataTask(with: r)
        task = t
        if cancelled { lock.unlock(); throw CancellationError() }
        lock.unlock()
        t.resume()
        finished.wait()
        lock.lock(); defer { lock.unlock() }
        handle = nil; task = nil
        if let e = transferError { throw e }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        lock.lock(); defer { lock.unlock() }
        switch status {
        case 206:
            guard let start = rangeStart,
                  let range = (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Range"),
                  range.lowercased().hasPrefix("bytes \(start)-") else {
                transferError = URLError(.badServerResponse)
                completionHandler(.cancel)
                return
            }
            completionHandler(.allow)
        case 200:
            if let rangeStart, rangeStart > 0 {  // the server sends the whole file again
                writeBase -= Int((try? handle?.offset()) ?? 0)
                try? handle?.truncate(atOffset: 0)
                try? handle?.seek(toFileOffset: 0)
            }
            completionHandler(.allow)
        case 401, 403: transferError = NodeError("Hugging Face requires sign-in for this file. Download it from the model page."); completionHandler(.cancel)
        case 404: transferError = NodeError("This file is no longer available at the saved address. Check the model page."); completionHandler(.cancel)
        default: transferError = URLError(.badServerResponse); completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.lock(); defer { lock.unlock() }
        guard transferError == nil, let handle else { return }
        do {
            try handle.write(contentsOf: data)
            written += data.count
            if let c = current { states[c]?.received = writeBase + written; states[c]?.moved = Date() }
        } catch {
            transferError = NodeError("Write failed: \(error.localizedDescription)")
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lock.lock()
        if transferError == nil { transferError = error }
        lock.unlock()
        finished.signal()
    }
}
