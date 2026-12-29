// Starts and watches the bundled comfyui-s-server process.

import AppKit
import Foundation
import ComfyStorage

@MainActor
final class ServerController: ObservableObject {
    static let shared = ServerController()

    enum State: Equatable {
        case stopped, starting, running(port: Int), failed(String)
    }

    @Published private(set) var state: State = .stopped
    @Published private(set) var log: [String] = []
    @Published private(set) var liveProgress: String?
    private var logLines = ServerLogLines()
    /// Number of choices in the Universal Loader, excluding the empty placeholder.
    @Published private(set) var modelCount = -1
    private var countTask: Task<Void, Never>?

    private var process: Process?
    private var startTask: Task<Void, Never>?
    @Published private(set) var changingStorage = false
    @Published private(set) var storageRevision = 0

    static var dataStore: DataStore {
        let library = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        return DataStore(standard: appSupport, oldLogs: library.appending(path: "Logs/ComfyUI-S"),
                         oldCache: library.appending(path: "Caches/ComfyUI-S"), defaults: defaults)
    }
    static var protectedFolders: [URL] { [inputDir, outputDir] + allModelFolders + sdmlxExtraDirs }


    // MARK: Folders (remembered in UserDefaults)

    static let defaults = UserDefaults.standard
    static var appSupport: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appending(path: "ComfyUI-S")
    }

    /// A ComfyUI "models" folder found on this Mac (ComfyUI Desktop, manual installs), if any.
    static func detectComfyModels() -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser
        var candidates = [
            home.appending(path: "ComfyUI/models"),
            home.appending(path: "ComfyUI-Shared/models"),
        ]
        // ComfyUI Desktop remembers its base path here. (~/Documents is only looked at when it is named here: otherwise macOS
        // would ask a new user for access to the documents without a visible reason.)
        let desktopConfig = home.appending(path: "Library/Application Support/ComfyUI/config.json")
        if let d = try? Data(contentsOf: desktopConfig),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let base = j["basePath"] as? String {
            candidates.insert(URL(fileURLWithPath: base).appending(path: "models"), at: 0)
        }
        // Prefer the folder that actually holds models (an empty shared folder should not win)
        func score(_ m: URL) -> Int {
            let fm = FileManager.default
            guard fm.fileExists(atPath: m.appending(path: "checkpoints").path) || fm.fileExists(atPath: m.appending(path: "SDMLX").path) else { return -1 }
            let ckpts = ((try? fm.contentsOfDirectory(atPath: m.appending(path: "checkpoints").path)) ?? []).filter { $0.hasSuffix(".safetensors") }.count
            let pkgs = ((try? fm.contentsOfDirectory(atPath: m.appending(path: "SDMLX").path)) ?? []).filter { $0.hasSuffix(".sdmlx") }.count
            return ckpts + pkgs
        }
        let scored = candidates.map { ($0, score($0)) }.filter { $0.1 >= 0 }
        return scored.max { $0.1 < $1.1 }?.0
    }

    /// Subfolders of a ComfyUI "models" folder that the app reads.
    nonisolated static let modelCategories = ["checkpoints", "SDMLX", "diffusion_models", "unet", "loras", "text_encoders", "LLM", "clip", "vae",
                                              "upscale_models", "controlnet", "embeddings"]

    /// What the user picked -> the models folder to read: the folder itself when it holds model subfolders, its "models"
    /// subfolder (a drive or ComfyUI install was picked), or its parent (a single category such as …/models/loras was picked).
    nonisolated static func resolveModelsFolder(_ picked: URL) -> URL {
        let fm = FileManager.default
        let u = picked.standardizedFileURL
        func hasCategories(_ d: URL) -> Bool { modelCategories.contains { fm.fileExists(atPath: d.appending(path: $0).path) } }
        if hasCategories(u) { return u }
        for sub in ["models", "ComfyUI/models"] where hasCategories(u.appending(path: sub)) { return u.appending(path: sub) }
        if modelCategories.contains(where: { $0.lowercased() == u.lastPathComponent.lowercased() }) { return u.deletingLastPathComponent() }
        return u
    }

    /// Short description of what a models folder holds ("SDMLX, Checkpoints, LoRAs, …"), empty when nothing was found.
    nonisolated static func folderSummary(_ root: URL) -> String {
        let fm = FileManager.default
        let names = ["SDMLX": "SDMLX", "checkpoints": "Checkpoints", "diffusion_models": "Diffusion Models", "unet": "UNet",
                     "loras": "LoRAs", "text_encoders": "Text Encoders", "LLM": "Language Models", "clip": "CLIP", "vae": "VAE", "upscale_models": "Upscaler",
                     "controlnet": "ControlNet", "embeddings": "Embeddings"]
        return modelCategories.compactMap { c -> String? in
            let d = root.appending(path: c)
            guard let items = try? fm.contentsOfDirectory(atPath: d.path), items.contains(where: { !$0.hasPrefix(".") && !$0.hasPrefix("put_") }) else { return nil }
            return names[c]
        }.joined(separator: ", ")
    }

    /// The ComfyUI "models" folders the app reads (read only), in priority order; chosen in the settings like in Comfy
    /// Desktop. Everything inside (checkpoints, SDMLX, loras, text_encoders, vae, …) is found by itself.
    /// First start: takes over the folders of earlier versions (detected models folder + extra model folders).
    static var modelFolders: [URL] {
        get {
            if let list = defaults.stringArray(forKey: "modelFolders") { return list.map { URL(fileURLWithPath: $0) } }
            var initial: [URL] = []
            var seen = Set<String>()
            func add(_ u: URL) {
                let real = u.resolvingSymlinksInPath().standardizedFileURL
                if seen.insert(real.path).inserted { initial.append(real) }
            }
            if let p = defaults.string(forKey: "sdmlxDir"), !p.isEmpty { add(URL(fileURLWithPath: p).deletingLastPathComponent()) }
            else if let d = detectComfyModels() { add(d) }
            if let list = defaults.stringArray(forKey: "extraModelRoots") { list.forEach { add(URL(fileURLWithPath: $0)) } }
            else if let p = defaults.string(forKey: "extraModelRoots") { p.split(separator: ";").forEach { add(URL(fileURLWithPath: String($0))) } }
            else { comfyDesktopModels.forEach(add) }
            defaults.set(initial.map(\.path), forKey: "modelFolders")
            return initial
        }
        set { defaults.set(newValue.map(\.path), forKey: "modelFolders") }
    }
    /// The app's own models folder: always read, so the app works without any other ComfyUI, and what was loaded into it
    /// stays visible when further folders are chosen later.
    static var ownModels: URL { appSupport.appending(path: "models") }
    /// every folder that is read, the user's first
    static var allModelFolders: [URL] {
        modelFolders.filter { $0.standardizedFileURL.path != ownModels.standardizedFileURL.path } + [ownModels]
    }
    /// first connected model folder; downloads go there
    static var primaryModels: URL { allModelFolders.first { FileManager.default.fileExists(atPath: $0.path) } ?? ownModels }
    static var modelsRoot: URL { primaryModels }
    static var checkpointsDir: URL { primaryModels.appending(path: "checkpoints") }
    static var lorasDir: URL { primaryModels.appending(path: "loras") }
    static var sdmlxDir: URL { primaryModels.appending(path: "SDMLX") }
    /// further SDMLX folders (read only) outside a models folder: hidden setting "sdmlxExtraDirs" (";").
    static var sdmlxExtraDirs: [URL] {
        guard let p = defaults.string(forKey: "sdmlxExtraDirs"), !p.isEmpty else { return [] }
        return p.split(separator: ";").map { URL(fileURLWithPath: String($0)) }
    }
    /// Comfy Desktop's shared model folders (settings.json: modelsDirs). Its input and output folders are left alone: this app
    /// keeps its own ones unless others are chosen in the settings.
    static var comfyDesktopModels: [URL] {
        let f = FileManager.default.homeDirectoryForCurrentUser.appending(path: "Library/Application Support/Comfy Desktop/settings.json")
        guard let d = try? Data(contentsOf: f), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return [] }
        return ((j["modelsDirs"] as? [String]) ?? []).map { URL(fileURLWithPath: $0) }
    }
    static var mediaFolders: MediaFolders {
        MediaFolders(home: FileManager.default.homeDirectoryForCurrentUser, appSupport: appSupport, defaults: defaults)
    }
    static var outputDir: URL { mediaFolders.output }
    static var inputDir: URL { mediaFolders.input }

    /// Tells the running server about the memory setting; it applies from the next run, no restart needed.
    func sendMemorySetting() {
        guard case .running(let port) = state, let url = URL(string: "http://127.0.0.1:\(port)/comfyswift/memory") else { return }
        var r = URLRequest(url: url)
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try? JSONSerialization.data(withJSONObject: ["economical": UserDefaults.standard.bool(forKey: "economicalMemory")])
        URLSession.shared.dataTask(with: r).resume()
    }

    /// Counts the models again (after a download or when folders changed).
    func recount() {
        guard case .running(let port) = state, let started = process,
              let url = URL(string: "http://127.0.0.1:\(port)/api/object_info/SDMLX_CheckpointLoader") else { return }
        countTask?.cancel()
        countTask = Task {
            guard let (data, _) = try? await URLSession.shared.data(from: url),
                  !Task.isCancelled, process === started,
                  let nodes = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let loader = nodes["SDMLX_CheckpointLoader"] as? [String: Any],
                  let input = loader["input"] as? [String: Any],
                  let required = input["required"] as? [String: Any],
                  let spec = required["ckpt_name"] as? [Any], let names = spec.first as? [String] else { return }
            modelCount = names.filter { !$0.isEmpty }.count
        }
    }

    /// The running server's model downloads (ModelDownloads.swift): GET with ids, POST to start or stop one.
    func modelRequest(_ path: String, ids: [String], post: Bool = false) async -> [String: Any]? {
        guard case .running(let port) = state, var c = URLComponents(string: "http://127.0.0.1:\(port)/comfyswift/models\(path)") else { return nil }
        if !post { c.queryItems = [URLQueryItem(name: "ids", value: ids.joined(separator: ","))] }
        var r = URLRequest(url: c.url!)
        if post {
            r.httpMethod = "POST"
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
            r.httpBody = try? JSONSerialization.data(withJSONObject: ["ids": ids])
        }
        guard let (d, _) = try? await URLSession.shared.data(for: r) else { return nil }
        return try? JSONSerialization.jsonObject(with: d) as? [String: Any]
    }

    // MARK: Log file (for questions and bug reports: the log in the window ends with the app)

    static var logFolder: URL { dataStore.paths.logs }
    private var logHandle: FileHandle?
    private var logBytes = 0

    /// One file per server start, the previous one stays as server-vorher.log.
    private func openLogFile(continuing: Bool) {
        let fm = FileManager.default, f = Self.logFolder.appending(path: "server.log"), old = Self.logFolder.appending(path: "server-vorher.log")
        try? fm.createDirectory(at: Self.logFolder, withIntermediateDirectories: true)
        try? logHandle?.close()
        if !continuing, fm.fileExists(atPath: f.path) {
            try? fm.removeItem(at: old)
            try? fm.moveItem(at: f, to: old)
        }
        if !fm.fileExists(atPath: f.path) { fm.createFile(atPath: f.path, contents: nil) }
        logHandle = try? FileHandle(forWritingTo: f)
        logBytes = Int((try? logHandle?.seekToEnd()) ?? 0)
        let v = ProcessInfo.processInfo.operatingSystemVersion
        writeLog("ComfyUI-S \(UpdateChecker.currentVersion), macOS \(v.majorVersion).\(v.minorVersion).\(v.patchVersion), \(ProcessInfo.processInfo.physicalMemory >> 30) GB, \(Date().formatted(.iso8601))\n")
    }
    private func writeLog(_ text: String) {
        guard logBytes < 20 << 20 else { return }  // never fills the disk
        logBytes += text.utf8.count
        try? logHandle?.write(contentsOf: Data(text.utf8))
    }

    // MARK: Lifecycle

    func start(maintenance: Bool = false) {
        guard process == nil, startTask == nil, !changingStorage else { return }
        do {
            try Self.dataStore.checkMedia(Self.protectedFolders)
            try Self.dataStore.prepare()
            try Self.mediaFolders.prepareSharedFolders()
        } catch {
            state = .failed(error.localizedDescription)
            return
        }
        let fm = FileManager.default
        // The app's own models folder gets ComfyUI's subfolders, so it is clear where a file belongs. Nothing is created in
        // folders the user has chosen (except by a download).
        for c in Self.modelCategories where c != "unet" && c != "clip" {
            try? fm.createDirectory(at: Self.ownModels.appending(path: c), withIntermediateDirectories: true)
        }
        openLogFile(continuing: maintenance)
        guard let exe = Bundle.main.url(forAuxiliaryExecutable: "comfyui-s-server"),
              let res = Bundle.main.resourceURL else {
            state = .failed("The server executable is missing from the app bundle.")
            return
        }
        modelCount = -1
        state = .starting
        logLines = ServerLogLines()
        // The editor keeps its tabs per address (port): wait a moment for the usual port, e.g. while the server of a
        // just-quit instance is still shutting down, before falling back to another one.
        let preferred = Self.defaults.integer(forKey: "port") == 0 ? 8199 : Self.defaults.integer(forKey: "port")
        let initialPort = Self.freePort(from: preferred)
        if initialPort == preferred {
            launchServer(port: initialPort, exe: exe, res: res, maintenance: maintenance)
            return
        }
        startTask = Task { @MainActor in
            var port = initialPort
            for _ in 0 ..< 40 where port != preferred {
                try? await Task.sleep(nanoseconds: 250_000_000)
                if Task.isCancelled { return }
                port = Self.freePort(from: preferred)
            }
            guard !Task.isCancelled else { return }
            startTask = nil
            launchServer(port: port, exe: exe, res: res, maintenance: maintenance)
        }
    }

    private func launchServer(port: Int, exe: URL, res: URL, maintenance: Bool) {
        let fm = FileManager.default
        var args = [
            "--port", "\(port)",
            "--parent", "\(ProcessInfo.processInfo.processIdentifier)",
            "--data", Self.appSupport.appending(path: "data").path,
            "--configs", res.appending(path: "sdxl").path,
            "--frontend", res.appending(path: "frontend").path,
            "--web", res.appending(path: "web").path,
            "--workflows", res.appending(path: "workflows").path,
            "--catalog", res.appending(path: "models.json").path,
            "--custom-nodes", res.appending(path: "node-packs").path,
            "--app-version", UpdateChecker.currentVersion,
            "--checkpoints", Self.checkpointsDir.path,
            "--loras", Self.lorasDir.path,
            "--models", Self.sdmlxDir.path,
            "--output", Self.outputDir.path,
            "--input", Self.inputDir.path,
        ]
        let primary = Self.primaryModels.standardizedFileURL
        let roots = Self.allModelFolders.filter { $0.standardizedFileURL != primary }
        if !roots.isEmpty { args += ["--model-roots", roots.map(\.path).joined(separator: ";")] }
        let extra = Self.sdmlxExtraDirs.filter { d in !roots.contains { $0.appending(path: "SDMLX").standardizedFileURL == d.standardizedFileURL } }
        if !extra.isEmpty { args += ["--sdmlx-extra", extra.map(\.path).joined(separator: ";")] }
        let templates = res.appending(path: "templates")
        if fm.fileExists(atPath: templates.path) { args += ["--templates", templates.path] }
        let sdmlxTemplates = res.appending(path: "sdmlx-templates")
        if fm.fileExists(atPath: sdmlxTemplates.path) { args += ["--sdmlx-templates", sdmlxTemplates.path] }
        let sdmlxWeb = res.appending(path: "sdmlx-web")
        args += ["--sdmlx-web", fm.fileExists(atPath: sdmlxWeb.path) ? sdmlxWeb.path : "off"]
        args += ["--memory", UserDefaults.standard.bool(forKey: "economicalMemory") ? "economical" : "auto"]
        args += ["--qwen-vision", UserDefaults.standard.bool(forKey: "qwenVisionBF16") ? "bf16" : "fp32"]

        let p = Process()
        p.executableURL = exe
        p.arguments = args
        // Neural Engine: "auto" (default: on for M1–M4), "on", "off"
        var env = ProcessInfo.processInfo.environment
        env[AppDataPaths.environmentKey] = Self.dataStore.paths.root.path
        env[MetadataSettings.domainEnvironmentKey] = Bundle.main.bundleIdentifier
        if maintenance { env["COMFYSWIFT_KEEP_TEMP"] = "1" }
        switch UserDefaults.standard.string(forKey: "neuralEngine") ?? "auto" {
        case "on": env["COMFYSWIFT_ANE"] = env["COMFYSWIFT_ANE"] ?? "0.5"
        case "off": env["COMFYSWIFT_ANE"] = "0"
        default: break
        }
        // 8-bit computing on the neural accelerators of M5 and later GPUs
        if UserDefaults.standard.bool(forKey: "int8GPU"), env["COMFYSWIFT_INT8_GPU"] == nil { env["COMFYSWIFT_INT8_GPU"] = "all" }
        if UserDefaults.standard.bool(forKey: "mossSpeedCache") { env["COMFYSWIFT_MOSS_SPEED_CACHE"] = "1" }
        p.environment = env
        p.currentDirectoryURL = Self.appSupport
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak p] h in
            let data = h.availableData
            guard !data.isEmpty else { h.readabilityHandler = nil; return }
            Task { @MainActor in if self.process === p { self.append(data) } }
        }
        p.terminationHandler = { proc in
            Task { @MainActor in
                // stop() already let go of its process; after a restart this is the old server, not the running one
                guard self.process === proc else { return }
                self.process = nil
                self.liveProgress = nil
                self.state = .failed("The server stopped (code \(proc.terminationStatus)). See the log for details.")
            }
        }
        do {
            try p.run()
        } catch {
            state = .failed("Could not start the server: \(error.localizedDescription)")
            return
        }
        process = p
        state = .starting
        logLines = ServerLogLines()
        append(Data("Starting server on port \(port)…\n".utf8))
        waitUntilReady(port: port)
    }

    func stop() {
        startTask?.cancel()
        startTask = nil
        liveProgress = nil
        try? logHandle?.close()
        logHandle = nil
        guard let p = process else {
            state = .stopped
            return
        }
        process = nil
        p.terminate()
        p.waitUntilExit()
        state = .stopped
    }

    func restart() {
        guard !changingStorage else { return }
        stop()
        start()
    }

    private func waitUntilReady(port: Int) {
        guard let started = process else { return }
        Task {
            let url = URL(string: "http://127.0.0.1:\(port)/api/prompt")!
            for _ in 0 ..< 600 {
                if process !== started { return }
                if let (_, r) = try? await URLSession.shared.data(from: url), (r as? HTTPURLResponse)?.statusCode == 200 {
                    guard process === started else { return }
                    state = .running(port: port)
                    recount()
                    return
                }
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            state = .failed("The server is not responding.")
        }
    }

    /// Stop writers before relocating folders or deleting disposable data. Keep the editor
    /// and the previous location alive if a pending job or a failed draft save prevents this.
    func manageStorage(target: URL? = nil, clear groups: [DataGroup] = []) async throws -> String {
        guard !changingStorage, case .running(let port) = state else {
            throw StorageIssue("Start the server first.")
        }
        let storage = Self.dataStore, protected = Self.protectedFolders
        try storage.verify(storage.paths)
        try storage.checkMedia(protected)
        if let target { try storage.validateDestination(target, protected: protected) }
        changingStorage = true
        var stoppedForMaintenance = false
        defer {
            changingStorage = false
            if stoppedForMaintenance {
                storageRevision += 1
                start(maintenance: true)
            }
        }
        let eraseSession = groups.contains(.session)
        let url = URL(string: "http://127.0.0.1:\(port)/api/comfyswift/busy")!
        let (data, _) = try await URLSession.shared.data(from: url)
        guard (try JSONSerialization.jsonObject(with: data) as? [String: Bool])?["busy"] == false else {
            throw StorageIssue("Wait for the queue to empty and all downloads to finish.")
        }
        if !eraseSession { try await WebSession.saveBeforeRestart() }
        stop()
        stoppedForMaintenance = true
        if groups.contains(.logs) { log.removeAll(); liveProgress = nil }
        if eraseSession { await WebSession.resetEditor() }
        let removed = try await Task.detached(priority: .userInitiated) {
            if let target { return try storage.relocate(to: target, protected: protected) }
            try storage.clear(groups)
            return true
        }.value
        if !removed { return "The app is using the new folder. Some files remain in the previous location." }
        return target == nil ? "Cleared the selected data." : "Moved and verified app data."
    }

    private func append(_ data: Data) {
        let lines = logLines.read(data)
        guard let last = lines.last else { return }
        liveProgress = last.live ? last.text : nil
        let complete = lines.filter { !$0.live }.map { $0.text }
        guard !complete.isEmpty else { return }
        writeLog(complete.joined(separator: "\n") + "\n")
        log.append(contentsOf: complete)
        if log.count > 2000 { log.removeFirst(log.count - 2000) }
    }

    /// First free TCP port on 127.0.0.1 starting at `from`.
    static func freePort(from: Int) -> Int {
        for port in from ..< from + 50 {
            let s = socket(AF_INET, SOCK_STREAM, 0)
            defer { close(s) }
            // like the server itself: closed connections still in TIME_WAIT do not block the port, a live listener does
            var reuse: Int32 = 1
            setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
            var addr = sockaddr_in()
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = in_port_t(UInt16(port).bigEndian)
            addr.sin_addr.s_addr = inet_addr("127.0.0.1")
            let ok = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
            }
            if ok == 0 { return port }
        }
        return from
    }
}
