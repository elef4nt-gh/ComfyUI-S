import ComfyStorage
// comfyui-s-server: speaks the ComfyUI server API so the original ComfyUI frontend can run
// SDXL workflows on the Swift/MLX engine. No Python.

import Foundation
import Hummingbird
import MLX
import MLXRandom
import HummingbirdWebSocket
import NIOCore
import SDXLEngine

// MARK: - Arguments

var args: [String: String] = [:]
do {
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let a = it.next() {
        if a.hasPrefix("--") { args[String(a.dropFirst(2))] = it.next() ?? "" }
    }
}
// --qwen-vision bf16|fp32: Qwen3-VL vision tower (Qwen 2.1 reference images). fp32 (default) = reference, bf16 = faster on large images
switch args["qwen-vision"]?.lowercased() {
case "bf16": setenv("QWEN_VISION_BF16", "1", 1)
case "fp32": setenv("QWEN_VISION_BF16", "0", 1)
default: break
}
// --parent <pid>: ends with the app that started it, also when that crashed or was force-quit (else the server would stay
// behind with its models in memory and block the port)
var parentWatch: DispatchSourceProcess?
if let p = args["parent"].flatMap(Int32.init) {
    parentWatch = DispatchSource.makeProcessSource(identifier: p, eventMask: .exit, queue: .global())
    parentWatch?.setEventHandler { exit(0) }
    parentWatch?.resume()
    if getppid() != p { exit(0) }  // gone before the watch began
}
// Server mode: keep the log for the editor's log panel
if args["port"] != nil { LogCapture.shared.start() }
let home = FileManager.default.homeDirectoryForCurrentUser
let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
// Everything the server needs ships with it: the app passes its own folders, run.sh the project's. Without arguments the
// models folder is "models" in the current folder; no other ComfyUI installation is looked for.
let defaultModels = cwd.appending(path: "models")
func pathArg(_ key: String, _ fallback: URL) -> URL { args[key].map { URL(fileURLWithPath: $0) } ?? fallback }

let env = Environment(
    sdmlxModels: pathArg("models", defaultModels.appending(path: "SDMLX")),
    lorasDir: pathArg("loras", defaultModels.appending(path: "loras")),
    checkpointsDir: pathArg("checkpoints", defaultModels.appending(path: "checkpoints")),
    configDir: pathArg("configs", cwd.appending(path: "Resources/sdxl")),
    frontendDir: pathArg("frontend", cwd.appending(path: ".xcbuild/frontend")),
    dataDir: pathArg("data", cwd.appending(path: "data")),
    inputDir: args["input"].map { URL(fileURLWithPath: $0) },
    outputDir: args["output"].map { URL(fileURLWithPath: $0) })
// further read-only SDMLX folders, separated by ";"
env.sdmlxExtra = (args["sdmlx-extra"] ?? "").split(separator: ";").map { URL(fileURLWithPath: String($0)) }
// further ComfyUI models folders (e.g. Comfy Desktop's shared models), separated by ";"
env.extraModelRoots = (args["model-roots"] ?? "").split(separator: ";").map { URL(fileURLWithPath: String($0)) }
    .filter { $0.standardizedFileURL.path != env.modelsRoot.standardizedFileURL.path }
try runDevCommandIfRequested(args: args, env: env)
let workflowsDir = pathArg("workflows", cwd.appending(path: "workflows"))
let host = args["listen"] ?? "127.0.0.1"
let port = Int(args["port"] ?? "8199") ?? 8199
let version = args["app-version"] ?? "dev"

// Ship the example workflow into the user's workflow list (only if it is not there yet).
do {
    let repoWorkflows = workflowsDir
    for f in (try? FileManager.default.contentsOfDirectory(at: repoWorkflows, includingPropertiesForKeys: nil)) ?? [] {
        // Avoid adding a duplicate starter workflow after the English rename.
        if f.lastPathComponent == "SDXL Text to Image.json",
           FileManager.default.fileExists(atPath: env.workflowsDir.appending(path: "SDXL Text zu Bild.json").path) { continue }
        let dest = env.workflowsDir.appending(path: f.lastPathComponent)
        if !FileManager.default.fileExists(atPath: dest.path) { try? FileManager.default.copyItem(at: f, to: dest) }
    }
}

env.economicalMemory = args["memory"] == "economical"
if let c = args["cache-gb"].flatMap(Double.init) { Memory.cacheLimit = Int(c * 1e9) }
if let m = args["memory-limit-gb"].flatMap(Double.init) { Memory.memoryLimit = Int(m * 1e9) }

let hub = Hub()
let queue = PromptQueue(hub: hub, env: env)
queue.startWorker()
queue.watchMemoryPressure()

// MARK: - Routes

let router = Router(context: BasicWebSocketRequestContext.self)
router.add(middleware: LocalOnlyMiddleware(listensOnLoopback: LocalOnlyMiddleware<BasicWebSocketRequestContext>.isLoopback(host)))
router.add(middleware: FileMiddleware(env.frontendDir.path, searchForIndexHtml: true))

/// ComfyUI serves every API route with and without the /api prefix.
func api(_ method: HTTPRequest.Method, _ path: String,
         _ handler: @escaping @Sendable (Request, BasicWebSocketRequestContext) async throws -> Response) {
    for p in [path, "/api" + path] {
        router.on(RouterPath(p), method: method, use: handler)
    }
}

/// object_info as text: core nodes keep ComfyUI's exact key order (see NodeDef.infoRaw).
func objectInfoText(_ defs: [NodeDef]) -> Data {
    var parts: [String] = []
    for d in defs {
        let value = d.infoRaw ?? String(decoding: jsonData(d.info), as: UTF8.self)
        parts.append(String(decoding: jsonData(d.name), as: UTF8.self) + ":" + value)
    }
    return Data(("{" + parts.joined(separator: ",") + "}").utf8)
}
/// Individual menu lookups and prompt validation can use the last scan while a
/// background scan runs. A full node refresh must include changes on its first request.
final class NodeInfoCache: @unchecked Sendable {
    private let lock = NSLock()
    private var defs: [String: NodeDef]?
    private var stamp = Date.distantPast
    private var refreshing = false
    private var revision = 0
    func get(_ build: @escaping @Sendable () -> [String: NodeDef]) -> [String: NodeDef] {
        lock.lock()
        if let defs {
            if Date().timeIntervalSince(stamp) > 2, !refreshing {
                refreshing = true
                let before = revision
                DispatchQueue.global(qos: .userInitiated).async { [self] in
                    let fresh = build()
                    lock.lock()
                    // A late background scan must not replace an explicit refresh.
                    if revision == before { self.defs = fresh; stamp = Date() }
                    refreshing = false
                    lock.unlock()
                }
            }
            lock.unlock()
            return defs
        }
        lock.unlock()
        return refresh(build)
    }
    /// Keep a slower, earlier scan (e.g. at startup) from overwriting a newer one.
    func refresh(_ build: () -> [String: NodeDef]) -> [String: NodeDef] {
        lock.lock(); revision += 1; let ticket = revision; lock.unlock()
        let fresh = build()
        lock.lock()
        if revision == ticket { defs = fresh; stamp = Date(); revision += 1 }
        lock.unlock()
        return fresh
    }
}
let nodeInfoCache = NodeInfoCache()

api(.get, "/object_info") { _, _ in
    ImageListings.shared.invalidate()  // R: refresh currently open nodes without scanning any images
    // The canvas requests all definitions on R. Scanning shared volumes can take
    // seconds, so keep the blocking filesystem work off the server's async executor.
    let data = await withCheckedContinuation { continuation in
        DispatchQueue.global(qos: .userInitiated).async {
            let nodes = nodeInfoCache.refresh { makeNodes(env: env) }
            continuation.resume(returning: objectInfoText(Array(nodes.values)))
        }
    }
    return dataResponse(data, contentType: "application/json; charset=utf-8")
}
api(.get, "/object_info/:cls") { _, ctx in
    let cls = ctx.parameters.get("cls") ?? ""
    guard let def = nodeInfoCache.get({ makeNodes(env: env) })[cls] else { return jsonResponse([:] as JSON) }
    return dataResponse(objectInfoText([def]), contentType: "application/json; charset=utf-8")
}

api(.get, "/system_stats") { _, _ in
    let ram = Int(ProcessInfo.processInfo.physicalMemory)
    return jsonResponse([
        "system": [
            "os": "darwin", "ram_total": ram, "ram_free": ram / 2, "comfyui_version": "swift-\(version)",
            "required_frontend_version": "", "installed_templates_version": "", "required_templates_version": "",
            "comfy_package_versions": [], "python_version": "none (Swift)", "pytorch_version": "none (MLX)",
            "embedded_python": false, "argv": CommandLine.arguments,
        ] as JSON,
        "devices": [["name": "mps (Swift/MLX)", "type": "mps", "index": 0, "vram_total": ram, "vram_free": ram / 2,
                     "torch_vram_total": 0, "torch_vram_free": 0] as JSON],
    ])
}
api(.get, "/features") { _, _ in jsonResponse(["supports_preview_metadata": true, "max_upload_size": 104_857_600] as JSON) }
api(.get, "/embeddings") { _, _ in jsonResponse([String]()) }
// SDMLX's own editor extensions (Multi-LoRA rows, menus, sampler helpers), shipped in Vendor/sdmlx-web so its nodes look
// and behave the same here.
let sdmlxWeb = pathArg("sdmlx-web", cwd.appending(path: "Vendor/sdmlx-web"))
let sdmlxWebEnabled = args["sdmlx-web"] != "off" && FileManager.default.fileExists(atPath: sdmlxWeb.path)
// Editor extensions of other custom node packs (shipped in Vendor/node-packs, served like ComfyUI does with
// WEB_DIRECTORY). Their Python nodes are reimplemented in Swift; packs without Swift nodes stay off.
// --custom-web "pack=webdir;..." or "off"
let customNodesDir = pathArg("custom-nodes", cwd.appending(path: "Vendor/node-packs"))
let customWebPacks: [(name: String, dir: URL)] = {
    let spec = args["custom-web"] ?? "rgthree-comfy=web/comfyui;comfyui-kjnodes=web;comfyui-easy-use=web_version/v2;comfyui_essentials=js"
    if spec == "off" { return [] }
    return spec.split(separator: ";").compactMap { item in
        let kv = item.split(separator: "=", maxSplits: 1).map(String.init)
        guard kv.count == 2, let d = safeChild(customNodesDir, kv[0] + "/" + kv[1]), FileManager.default.fileExists(atPath: d.path) else { return nil }
        return (kv[0], d)
    }
}()
func jsFiles(below dir: URL, prefix: String, skip: (String) -> Bool = { _ in false }) -> [String] {
    guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil) else { return [] }
    var files: [String] = []
    let base = dir.standardizedFileURL.path + "/"
    for case let url as URL in e where url.pathExtension == "js" {
        let rel = String(url.standardizedFileURL.path.dropFirst(base.count))
        if !skip(rel) { files.append(prefix + rel) }
    }
    return files.sorted()
}
api(.get, "/extensions") { _, _ in
    var files: [String] = []
    if sdmlxWebEnabled { files += jsFiles(below: sdmlxWeb, prefix: "/extensions/sdmlx/") { $0.hasPrefix("js/lib/") } }
    for p in customWebPacks { files += jsFiles(below: p.dir, prefix: "/extensions/\(p.name)/") }
    return jsonResponse(files + ownWebFiles())
}
for p in customWebPacks {
    router.get(RouterPath("/extensions/\(p.name)/**")) { req, _ -> Response in
        let rel = String(req.uri.path.dropFirst("/extensions/\(p.name)/".count)).removingPercentEncoding ?? ""
        guard let f = safeChild(p.dir, rel), let d = try? Data(contentsOf: f) else { return textResponse("not found", status: .notFound) }
        let type = f.pathExtension == "js" ? "text/javascript" : f.pathExtension == "css" ? "text/css" : mimeType(for: f)
        return dataResponse(d, contentType: type)
    }
}
// rgthree's own routes: shared scripts, config, model lists
if let rg = customWebPacks.first(where: { $0.name == "rgthree-comfy" }) {
    let root = rg.dir.deletingLastPathComponent()  // web/
    let packDir = root.deletingLastPathComponent()
    let rgthreeUserConfig = env.userDir.appending(path: "rgthree_config.json")
    func rgthreeConfig() -> JSON {
        func load(_ name: String) -> JSON {
            // rgthree strips "//" comment lines first
            guard let t = try? String(contentsOf: name == "rgthree_config.json" ? rgthreeUserConfig : packDir.appending(path: name), encoding: .utf8) else { return [:] }
            let clean = t.components(separatedBy: .newlines).filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }.joined(separator: "\n")
            return parseJSON(Data(clean.utf8)) as? JSON ?? [:]
        }
        func merge(_ a: JSON, _ b: JSON) -> JSON {
            var out = a
            for (k, v) in b where a[k] != nil {
                if let av = a[k] as? JSON, let bv = v as? JSON { out[k] = merge(av, bv) } else { out[k] = v }
            }
            return out
        }
        // The standalone app no longer reads ComfyUI's rgthree settings. Restore
        // folder menus by default, keeping explicit choices from the app's dialog.
        let defaults = merge(load("rgthree_config.json.default"), [
            "features": ["menu_auto_nest": ["subdirs": true, "threshold": 2]]
        ])
        return merge(defaults, load("rgthree_config.json"))
    }
    router.get("/rgthree/common/**") { req, _ -> Response in
        let rel = String(req.uri.path.dropFirst("/rgthree/common/".count)).removingPercentEncoding ?? ""
        guard let f = safeChild(root.appending(path: "common"), rel), let d = try? Data(contentsOf: f) else { return textResponse("not found", status: .notFound) }
        return dataResponse(d, contentType: f.pathExtension == "js" ? "text/javascript" : f.pathExtension == "css" ? "text/css" : mimeType(for: f))
    }
    router.get("/rgthree/config.js") { _, _ -> Response in
        let text = "export const rgthreeConfig = " + String(decoding: jsonData(rgthreeConfig()), as: UTF8.self)
        return dataResponse(Data(text.utf8), contentType: "application/javascript")
    }
    api(.get, "/rgthree/api/config") { _, _ in jsonResponse(rgthreeConfig()) }
    // the pack's settings dialog: {"features.progress_bar.enabled": false, …}, kept in the user folder
    api(.post, "/rgthree/api/config") { req, _ in
        guard let text = parseMultipart(try await readBody(req), contentType: req.headers[.contentType] ?? "").first(where: { $0.name == "json" }).map({ String(decoding: $0.data, as: UTF8.self) }),
              let changes = parseJSON(Data(text.utf8)) as? JSON else { return jsonResponse(["status": "error"], status: .badRequest) }
        func set(_ d: JSON, _ keys: ArraySlice<String>, _ value: Any) -> JSON {
            var d = d
            guard let k = keys.first else { return d }
            d[k] = keys.count == 1 ? value : set(d[k] as? JSON ?? [:], keys.dropFirst(), value)
            return d
        }
        var user = ((try? Data(contentsOf: rgthreeUserConfig)).flatMap { parseJSON($0) as? JSON }) ?? [:]
        for (k, v) in changes { user = set(user, k.split(separator: ".").map(String.init)[...], v) }
        try jsonData(user).write(to: rgthreeUserConfig, options: .atomic)
        return jsonResponse(["status": "ok"])
    }
    api(.get, "/rgthree/api/loras") { req, _ in
        let files = env.loras()
        if req.formQuery.get("format") == "details" {
            return jsonResponse(files.map { f -> JSON in
                let url = env.lorasDir.appending(path: f)
                let mod = ((try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate]) as? Date)?.timeIntervalSince1970 ?? 0
                return ["file": f, "path": url.path, "modified": mod * 1000, "imageLocal": NSNull(), "hasInfoFile": false]
            })
        }
        return jsonResponse(files)
    }
    api(.get, "/rgthree/api/loras/info") { _, _ in jsonResponse(NSNull()) }
    api(.get, "/rgthree/api/incompatible-extensions") { _, _ in jsonResponse(["extensions": [String]()]) }
    api(.get, "/rgthree/api/print") { _, _ in jsonResponse([:] as JSON) }
    for logo in ["/rgthree/logo.svg", "/rgthree/logo_markup.svg"] {
        router.get(RouterPath(logo)) { _, _ -> Response in
            dataResponse(Data("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 16 16\"></svg>".utf8), contentType: "image/svg+xml")
        }
    }
}
if let eu = customWebPacks.first(where: { $0.name == "comfyui-easy-use" }) {
    let initFile = eu.dir.deletingLastPathComponent().deletingLastPathComponent().appending(path: "pyproject.toml")
    let version = (try? String(contentsOf: initFile, encoding: .utf8))?.components(separatedBy: .newlines)
        .first { $0.hasPrefix("version") }?.split(separator: "\"").dropFirst().first.map(String.init) ?? "1.0.0"
    api(.get, "/easyuse/version") { _, _ in jsonResponse(["version": version]) }
}
// Model downloads (ModelDownloads.swift): state, start, stop
let downloads = ModelDownloads(env: env, catalog: pathArg("catalog", cwd.appending(path: "Resources/models.json")))
api(.get, "/comfyswift/busy") { _, _ in
    let s = queue.snapshot()
    return jsonResponse(["busy": downloads.isBusy || !s.running.isEmpty || !s.pending.isEmpty] as JSON)
}
api(.get, "/comfyswift/models") { req, _ in
    let ids = req.formQuery.get("ids").map { $0.split(separator: ",").map(String.init) }
    return jsonResponse(downloads.info(ids ?? downloads.catalog.keys.sorted(), mossSelection: req.formQuery.get("moss")))
}
// Only resolve entries from an actual loader menu. The editor sends no prompts or file contents.
api(.post, "/comfyswift/models/resolve") { req, _ in
    guard let items = parseJSON(try await readBody(req)) as? [[String: String]] else {
        return jsonResponse(["error": "Expected model selections"] as JSON, status: .badRequest)
    }
    var nodes = nodeInfoCache.get { makeNodes(env: env) }
    if items.contains(where: { item in
        guard let cls = item["node"], let field = item["field"], let value = item["value"],
              let def = nodes[cls], case .found(let path) = def.modelMatch(field, value) else { return false }
        return def.staleModelPath(field, path, env: env)
    }) {
        nodes = nodeInfoCache.refresh { makeNodes(env: env) }
    }
    var changes: [JSON] = []
    for (index, item) in items.enumerated() {
        guard let cls = item["node"], let field = item["field"], let value = item["value"],
              let def = nodes[cls] else { continue }
        switch def.modelMatch(field, value) {
        case .found(let path) where path != value: changes.append(["index": index, "path": path])
        case .ambiguous: changes.append(["index": index, "ambiguous": true])
        default: break
        }
    }
    return jsonResponse(changes)
}
api(.post, "/comfyswift/models/refresh") { _, _ in
    _ = nodeInfoCache.refresh { makeNodes(env: env) }
    return jsonResponse(["ok": true] as JSON)
}
api(.post, "/comfyswift/models/download") { req, _ in
    guard let ids = (parseJSON(try await readBody(req)) as? JSON)?["ids"] as? [String] else { return jsonResponse(["error": "Missing ids"] as JSON, status: .badRequest) }
    if let problem = downloads.start(ids) { return jsonResponse(["error": problem] as JSON, status: .init(code: 507)) }
    return jsonResponse(downloads.info(ids))
}
api(.post, "/comfyswift/models/cancel") { req, _ in
    for id in (parseJSON(try await readBody(req)) as? JSON)?["ids"] as? [String] ?? [] { downloads.cancel(id) }
    return jsonResponse([:] as JSON)
}
// "Objekt auswählen" im Maskeneditor (SAM 2.1, ObjectSelect.swift)
registerObjectSelectRoutes()

// ComfyUI-S's own editor extensions (web/ in the project)
let ownWeb = pathArg("web", cwd.appending(path: "web"))
func ownWebFiles() -> [String] {
    ((try? FileManager.default.contentsOfDirectory(atPath: ownWeb.path)) ?? [])
        .filter { $0.hasSuffix(".js") }.sorted().map { "/extensions/comfyswift/" + $0 }
}
router.get("/extensions/comfyswift/**") { req, _ -> Response in
    let rel = String(req.uri.path.dropFirst("/extensions/comfyswift/".count)).removingPercentEncoding ?? ""
    guard let f = safeChild(ownWeb, rel), let d = try? Data(contentsOf: f) else { return textResponse("not found", status: .notFound) }
    return dataResponse(d, contentType: "text/javascript")
}
router.get("/extensions/sdmlx/**") { req, _ -> Response in
    let rel = String(req.uri.path.dropFirst("/extensions/sdmlx/".count)).removingPercentEncoding ?? ""
    guard sdmlxWebEnabled, let f = safeChild(sdmlxWeb, rel), let d = try? Data(contentsOf: f) else {
        return textResponse("not found", status: .notFound)
    }
    let type = f.pathExtension == "js" ? "text/javascript" : f.pathExtension == "css" ? "text/css" : mimeType(for: f)
    return dataResponse(d, contentType: type)
}
// SDMLX Suite image / prompt browsers
func browserFailure(_ e: Error) -> Response {
    if let f = e as? LibraryBrowser.Failure { return textResponse(f.message, status: HTTPResponse.Status(code: f.status)) }
    return textResponse("\(e.localizedDescription)", status: .badRequest)
}
func libraryRoot(_ kind: String) throws -> URL {
    switch kind { case "input": return env.inputDir; case "output": return env.outputDir
    default:
        guard let root = BrowserFolders.root(kind) else { throw LibraryBrowser.Failure(status: 400, message: "Unknown image folder.") }
        return root
    }
}
api(.get, "/sdmlx/image-browser") { req, _ in
    let q = req.formQuery
    do {
        let kind = q.get("type") ?? "input"
        let root = try libraryRoot(kind), limit = Int(q.get("limit") ?? "48") ?? 48, offset = Int(q.get("offset") ?? "0") ?? 0
        let page = try LibraryBrowser.browse(root: root, kind: kind, sub: q.get("subfolder") ?? "",
                                             query: q.get("q") ?? "", offset: offset, limit: limit,
                                             sort: q.get("sort"), refresh: q.get("refresh") == "1", menu: q.get("menu") == "1",
                                             focus: q.get("focus"))
        return jsonResponse(page)
    } catch { return browserFailure(error) }
}
api(.get, "/sdmlx/image-browser/thumbnail") { req, _ in
    let q = req.formQuery
    do {
        let kind = q.get("type") ?? "input"
        let f = try LibraryBrowser.imageFile(root: try libraryRoot(kind), sub: q.get("subfolder") ?? "", name: q.get("filename") ?? "")
        let (d, etag) = try await ThumbnailCache.shared.get(f)
        var headers = HTTPFields()
        headers[.cacheControl] = "no-cache"
        headers[.eTag] = etag
        if req.headers[.ifNoneMatch] == etag { return Response(status: .notModified, headers: headers) }
        headers[.contentType] = d.first == 0x89 ? "image/png" : "image/jpeg"
        return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(bytes: d)))
    } catch { return browserFailure(error) }
}
api(.post, "/sdmlx/image-browser/trash") { req, _ in
    do {
        guard let body = parseJSON(try await readBody(req)) as? JSON else { throw LibraryBrowser.Failure(status: 400, message: "Invalid request.") }
        let kind = body["type"] as? String ?? "input"
        guard ["input", "output"].contains(kind) else { return Response(status: .forbidden) }
        let f = try LibraryBrowser.imageFile(root: try libraryRoot(kind), sub: body["subfolder"] as? String ?? "", name: body["filename"] as? String ?? "")
        try LibraryBrowser.trash(f)
        ImageListings.shared.invalidate()
        return jsonResponse(["trashed": true])
    } catch { return browserFailure(error) }
}
api(.get, "/sdmlx/prompt-browser") { req, _ in
    var q: [String: String] = [:]
    for (k, v) in req.formQuery { q[k] = v }
    do { return jsonResponse(try LibraryBrowser.prompts(env, q)) }
    catch let f as LibraryBrowser.Failure { return jsonResponse(["error": f.message], status: HTTPResponse.Status(code: f.status)) }
    catch { return jsonResponse(["error": "Cannot read this file or folder."], status: .badRequest) }
}
api(.post, "/sdmlx/prompt-browser/trash") { req, _ in
    do {
        guard let body = parseJSON(try await readBody(req)) as? JSON, let path = body["path"] as? String else { throw LibraryBrowser.Failure(status: 400, message: "Invalid prompt path.") }
        let library = body["library"] as? String ?? ""
        guard ["input", "output", "prompts"].contains(library) else { return Response(status: .forbidden) }
        let root = try LibraryBrowser.promptRoot(env, library)
        let p = try LibraryBrowser.parts(path)
        guard p.last?.lowercased().hasSuffix(".txt") == true else { throw LibraryBrowser.Failure(status: 400, message: "Choose a text file in the prompt library.") }
        try LibraryBrowser.trash(root.appending(path: p.joined(separator: "/")))
        return jsonResponse(["trashed": true])
    } catch { return browserFailure(error) }
}
api(.get, "/models") { _, _ in jsonResponse(["SDMLX"]) }
api(.get, "/models/:folder") { _, ctx in
    jsonResponse(ctx.parameters.get("folder") == "SDMLX" ? env.sdxlPackages() : [])
}
api(.get, "/experiment/models") { _, _ in jsonResponse([JSON]()) }
api(.get, "/experiment/models/:folder") { _, _ in jsonResponse([JSON]()) }
api(.get, "/i18n") { _, _ in jsonResponse([:] as JSON) }
api(.get, "/workflow_templates") { _, _ in jsonResponse([:] as JSON) }
// Editor log panel (ComfyUI api_server/routes/internal): whole log, live updates over the WebSocket, clearing
LogCapture.shared.deliver = { entries, client in hub.send("logs", ["entries": entries, "size": LogCapture.size], to: client) }
api(.get, "/internal/logs") { _, _ in jsonResponse(LogCapture.shared.snapshot().map { ($0["t"] ?? "") + " - " + ($0["m"] ?? "") }.joined()) }
api(.get, "/internal/logs/raw") { _, _ in jsonResponse(["entries": LogCapture.shared.snapshot(), "size": LogCapture.size] as JSON) }
api(.patch, "/internal/logs/subscribe") { req, _ in
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    if let id = body["clientId"] as? String { LogCapture.shared.subscribe(id, asBool(body["enabled"]) ?? false) }
    return Response(status: .ok)
}
api(.post, "/internal/logs/clear") { _, _ in LogCapture.shared.clear(); return jsonResponse(["success": true] as JSON) }
api(.get, "/global_subgraphs") { _, _ in jsonResponse([:] as JSON) }
api(.get, "/node_replacements") { _, _ in jsonResponse([:] as JSON) }
// ComfyUI's workflow template library (comfyui_workflow_templates_* packages next to the frontend package)
let templateDirs: [URL] = {
    let sitePackages = pathArg("templates", env.frontendDir.deletingLastPathComponent().deletingLastPathComponent())
    let names = (try? FileManager.default.contentsOfDirectory(atPath: sitePackages.path)) ?? []
    return names.filter { $0.hasPrefix("comfyui_workflow_templates") && !$0.hasSuffix(".dist-info") }.sorted()
        .map { sitePackages.appending(path: $0).appending(path: "templates") }
        .filter { FileManager.default.fileExists(atPath: $0.path) }
}()
// SDMLX Suite workflows that run in Swift (Resources/sdmlx-templates: index.json with categories, the unchanged workflow
// JSONs and their previews), shown first in the template dialog. ComfyUI's own templates only where their packages exist.
let sdmlxTemplatesDir: URL? = {
    let d = pathArg("sdmlx-templates", cwd.appending(path: "Resources/sdmlx-templates"))
    return FileManager.default.fileExists(atPath: d.appending(path: "index.json").path) ? d : nil
}()
// The Suite workflows load its example images (cat-small.png, woman.png, cup.png): put missing ones into the input
// folder at start, so the editor lists them like ComfyUI's own example.png
if let dir = sdmlxTemplatesDir {
    let examples = dir.appending(path: "input")
    for name in (try? FileManager.default.contentsOfDirectory(atPath: examples.path)) ?? [] {
        let target = env.inputDir.appending(path: name)
        if !FileManager.default.fileExists(atPath: target.path) { try? FileManager.default.copyItem(at: examples.appending(path: name), to: target) }
    }
}
router.get("/templates/**") { req, _ -> Response in
    let rel = String(req.uri.path.dropFirst("/templates/".count)).removingPercentEncoding ?? ""
    if rel.hasPrefix("index") && rel.hasSuffix(".json") && !rel.contains("/") {
        var categories: [Any] = []
        if let d = sdmlxTemplatesDir, let data = try? Data(contentsOf: d.appending(path: "index.json")), let a = parseJSON(data) as? [Any] {
            categories += a
        }
        for dir in templateDirs {
            if let f = safeChild(dir, rel), let data = try? Data(contentsOf: f), let a = parseJSON(data) as? [Any] { categories += a; break }
        }
        if categories.isEmpty && rel != "index.json" { return textResponse("not found", status: .notFound) }
        return jsonResponse(categories)
    }
    for dir in (sdmlxTemplatesDir.map { [$0] } ?? []) + templateDirs {
        if let f = safeChild(dir, rel), let d = try? Data(contentsOf: f) { return dataResponse(d, contentType: mimeType(for: f)) }
    }
    return textResponse("not found", status: .notFound)
}
api(.get, "/default_workflow") { _, _ in
    let f = workflowsDir.appending(path: "SDXL Text to Image.json")
    guard let d = try? Data(contentsOf: f) else { return textResponse("not found", status: .notFound) }
    return dataResponse(d, contentType: "application/json")
}

// MARK: Users and settings (single user "default")

api(.get, "/users") { _, _ in jsonResponse(["storage": "server", "migrated": true] as JSON) }
let settingsFile = env.userDir.appending(path: "comfy.settings.json")
let settingsLock = NSLock()
func loadSettings() -> JSON { (try? Data(contentsOf: settingsFile)).flatMap { parseJSON($0) as? JSON } ?? [:] }
func storeSettings(_ s: JSON) { try? jsonData(s).write(to: settingsFile, options: .atomic) }
// Supply a default to the bundled editor only. Keep explicit language choices and
// avoid writing the default into existing settings on unrelated preference changes.
func editorSettings() -> JSON {
    var values = loadSettings()
    if AppDataPaths.server != nil, values["Comfy.Locale"] == nil { values["Comfy.Locale"] = "en" }
    return values
}
api(.get, "/settings") { _, _ in jsonResponse(editorSettings()) }
api(.get, "/settings/:id") { _, ctx in jsonResponse(editorSettings()[ctx.parameters.get("id") ?? ""] ?? NSNull()) }
api(.post, "/settings") { req, _ in
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    settingsLock.lock(); var s = loadSettings(); s.merge(body) { $1 }; storeSettings(s); settingsLock.unlock()
    return jsonResponse(NSNull())
}
api(.post, "/settings/:id") { req, ctx in
    let body = parseJSON(try await readBody(req)) ?? NSNull()
    settingsLock.lock(); var s = loadSettings(); s[ctx.parameters.get("id") ?? ""] = body; storeSettings(s); settingsLock.unlock()
    return jsonResponse(NSNull())
}

// MARK: User data (workflows, templates, ...)

// Keep the editor’s virtual paths stable. The server must never serve the whole app
// data folder as /userdata (it also contains logs, models and caches).
func userURL(_ path: String) -> URL? {
    guard let legacy = safeChild(env.userDir, path) else { return nil }
    guard let paths = AppDataPaths.server else { return legacy }
    let parts = legacy.pathComponents.dropFirst(env.userDir.pathComponents.count)
    let target: URL
    if parts.first == "workflows" {
        target = paths.workflows.appending(path: parts.dropFirst().joined(separator: "/"))
    } else if parts.joined(separator: "/") == "comfyswift/storage.json" {
        target = paths.drafts
    } else {
        target = legacy
    }
    let real = target.resolvingSymlinksInPath().pathComponents
    guard [paths.workflows, paths.session].contains(where: { real.starts(with: $0.resolvingSymlinksInPath().pathComponents) }) else { return nil }
    return target
}

func userPath(_ url: URL) -> String {
    if let paths = AppDataPaths.server {
        if url.path == paths.drafts.path { return "comfyswift/storage.json" }
        if url.pathComponents.starts(with: paths.workflows.pathComponents) {
            return url.pathComponents.dropFirst(paths.root.pathComponents.count).joined(separator: "/")
        }
    }
    return url.pathComponents.dropFirst(env.userDir.pathComponents.count).joined(separator: "/")
}

func fileInfo(_ url: URL, relativeTo base: URL) -> JSON {
    let a = (try? FileManager.default.attributesOfItem(atPath: url.path)) ?? [:]
    let rel = base.path == env.userDir.path ? userPath(url) : url.pathComponents.dropFirst(base.pathComponents.count).joined(separator: "/")
    return ["path": rel, "size": (a[.size] as? Int) ?? 0,
            "modified": Int(((a[.modificationDate] as? Date) ?? Date()).timeIntervalSince1970 * 1000),
            "created": Int(((a[.creationDate] as? Date) ?? Date()).timeIntervalSince1970 * 1000)]
}

api(.get, "/userdata") { req, _ in
    let q = req.formQuery
    let dir = q.get("dir") ?? ""
    guard let base = userURL(dir) else { return textResponse("bad dir", status: .forbidden) }
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: base.path, isDirectory: &isDir), isDir.boolValue else {
        return textResponse("not found", status: .notFound)
    }
    let recurse = q.get("recurse") == "true", full = q.get("full_info") == "true", split = q.get("split") == "true"
    var out: [Any] = []
    let files: [URL]
    if recurse {
        let roots = base.path == env.userDir.path && AppDataPaths.server != nil ? [base, env.workflowsDir] : [base]
        files = roots.flatMap { FileManager.default.enumerator(at: $0, includingPropertiesForKeys: nil)?.allObjects as? [URL] ?? [] }
    } else {
        files = (try? FileManager.default.contentsOfDirectory(at: base, includingPropertiesForKeys: nil)) ?? []
    }
    for f in files {
        var d: ObjCBool = false
        FileManager.default.fileExists(atPath: f.path, isDirectory: &d)
        if d.boolValue || f.lastPathComponent.hasPrefix(".") { continue }
        let info = fileInfo(f, relativeTo: base)
        let rel = info["path"] as! String
        if full { out.append(info) } else if split { out.append([rel] + rel.split(separator: "/").map(String.init)) } else { out.append(rel) }
    }
    return jsonResponse(out)
}
api(.get, "/v2/userdata") { req, _ in
    let path = req.formQuery.get("path") ?? ""
    guard let base = userURL(path) else { return textResponse("bad path", status: .forbidden) }
    var items = (try? FileManager.default.contentsOfDirectory(at: base, includingPropertiesForKeys: nil)) ?? []
    if base.path == env.userDir.path && AppDataPaths.server != nil { items.append(env.workflowsDir) }
    var out: [JSON] = []
    for f in items where !f.lastPathComponent.hasPrefix(".") {
        var d: ObjCBool = false
        FileManager.default.fileExists(atPath: f.path, isDirectory: &d)
        let rel = userPath(f)
        if d.boolValue { out.append(["name": f.lastPathComponent, "path": rel, "type": "directory"]) } else {
            let info = fileInfo(f, relativeTo: env.userDir)
            out.append(["name": f.lastPathComponent, "path": rel, "type": "file", "size": info["size"]!,
                        "modified": (info["modified"] as! Int) / 1000])
        }
    }
    return jsonResponse(out)
}
func userFile(_ ctx: BasicWebSocketRequestContext, _ key: String = "file") -> URL? {
    let raw = ctx.parameters.get(key) ?? ""
    guard let url = userURL(raw.removingPercentEncoding ?? raw), url.path != env.userDir.path,
          url.path != env.workflowsDir.path else { return nil }
    return url
}
api(.get, "/userdata/:file") { _, ctx in
    guard let f = userFile(ctx), let d = try? Data(contentsOf: f) else { return textResponse("not found", status: .notFound) }
    return dataResponse(d, contentType: mimeType(for: f))
}
api(.post, "/userdata/:file") { req, ctx in
    guard let f = userFile(ctx) else { return textResponse("bad path", status: .forbidden) }
    let q = req.formQuery
    if q.get("overwrite") == "false", FileManager.default.fileExists(atPath: f.path) {
        return textResponse("File already exists", status: .conflict)
    }
    try FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
    try await readBody(req).write(to: f, options: .atomic)
    if q.get("full_info") == "true" { return jsonResponse(fileInfo(f, relativeTo: env.userDir)) }
    return jsonResponse(userPath(f))
}
api(.delete, "/userdata/:file") { _, ctx in
    guard let f = userFile(ctx) else { return textResponse("bad path", status: .forbidden) }
    try? FileManager.default.removeItem(at: f)
    return Response(status: .noContent)
}
api(.post, "/userdata/:file/move/:dest") { req, ctx in
    guard let f = userFile(ctx), let d = userFile(ctx, "dest") else { return textResponse("bad path", status: .forbidden) }
    guard FileManager.default.fileExists(atPath: f.path) else { return textResponse("not found", status: .notFound) }
    if f.standardizedFileURL.path == d.standardizedFileURL.path {
        return jsonResponse(fileInfo(f, relativeTo: env.userDir))
    }
    var sf = stat(), sd = stat()
    let sameInode = stat(f.path, &sf) == 0 && stat(d.path, &sd) == 0 && sf.st_dev == sd.st_dev && sf.st_ino == sd.st_ino
    if sameInode {
        let tmp = f.deletingLastPathComponent().appending(path: ".\(f.lastPathComponent).rename-\(UUID().uuidString.prefix(6))")
        try FileManager.default.moveItem(at: f, to: tmp)
        do {
            try FileManager.default.moveItem(at: tmp, to: d)
        } catch {
            try? FileManager.default.moveItem(at: tmp, to: f)
            throw error
        }
        return jsonResponse(fileInfo(d, relativeTo: env.userDir))
    }
    if req.formQuery.get("overwrite") == "false", FileManager.default.fileExists(atPath: d.path) {
        return textResponse("File already exists", status: .conflict)
    }
    try FileManager.default.createDirectory(at: d.deletingLastPathComponent(), withIntermediateDirectories: true)
    if FileManager.default.fileExists(atPath: d.path) {
        try FileManager.default.removeItem(at: d)
    }
    try FileManager.default.moveItem(at: f, to: d)
    return jsonResponse(fileInfo(d, relativeTo: env.userDir))
}

// MARK: Images

/// HEAD: the SDMLX image browser checks that a picked file still exists before selecting it.
api(.head, "/view") { req, _ in
    let q = req.formQuery
    let root: URL
    switch q.get("type") ?? "output" {
    case "input": root = env.inputDir
    case "temp": root = env.tempDir
    default: root = env.outputDir
    }
    let name = q.get("filename") ?? ""
    guard !name.isEmpty, let f = LibraryBrowser.mediaFile(env, root: root, folder: q.get("subfolder") ?? "", name: name),
          let size = (try? FileManager.default.attributesOfItem(atPath: f.path))?[.size] as? Int else {
        return Response(status: .notFound)
    }
    var headers = HTTPFields()
    headers[.contentType] = mimeType(for: f)
    headers[.contentLength] = String(size)
    headers[.acceptRanges] = "bytes"
    return Response(status: .ok, headers: headers, body: .init())
}
api(.get, "/view") { req, _ in
    let q = req.formQuery
    let name = q.get("filename") ?? ""
    let sub = q.get("subfolder") ?? ""
    let root: URL
    switch q.get("type") ?? "output" {
    case "input": root = env.inputDir
    case "temp": root = env.tempDir
    default: root = env.outputDir
    }
    guard !name.isEmpty, let f = LibraryBrowser.mediaFile(env, root: root, folder: sub, name: name),
          let d = try? Data(contentsOf: f, options: .mappedIfSafe) else { return textResponse("not found", status: .notFound) }
    if let channel = q.get("channel"), channel == "rgb" || channel == "a", let png = imageChannelPNG(f, channel: channel) {
        return dataResponse(png, contentType: "image/png")
    }
    return rangedResponse(d, contentType: mimeType(for: f), range: req.headers[.range])
}

api(.post, "/upload/image") { req, _ in
    let ct = req.headers[.contentType] ?? ""
    let parts = parseMultipart(try await readBody(req), contentType: ct)
    do {
        let stored = try storeUpload(parts, env: env)
        ImageListings.shared.invalidate()
        return jsonResponse(stored)
    } catch {
        return textResponse(error.localizedDescription, status: .badRequest)
    }
}

// MARK: Queue, prompt, history, jobs

api(.get, "/prompt") { _, _ in jsonResponse(["exec_info": ["queue_remaining": queue.remaining]] as JSON) }
api(.post, "/prompt") { req, _ in
    guard let body = parseJSON(try await readBody(req)) as? JSON, let rawPrompt = body["prompt"] as? JSON else {
        return jsonResponse(["error": ["type": "no_prompt", "message": "No prompt provided", "details": "", "extra_info": [:]] as JSON,
                             "node_errors": [:] as JSON] as JSON, status: .badRequest)
    }
    // cached definitions (scanning every model folder takes seconds); a fresh scan only when they reject the workflow,
    // e.g. for a model added just now
    var nodes = nodeInfoCache.get { makeNodes(env: env) }
    var prompt = normalizeLegacyInputs(rawPrompt, nodes: nodes)
    var v = validatePrompt(prompt, nodes: nodes)
    if v.error != nil || prompt.values.contains(where: { raw in
        guard let node = raw as? JSON, let cls = node["class_type"] as? String,
              let def = nodes[cls], let fields = node["inputs"] as? JSON else { return false }
        return def.modelChoices.keys.contains { key in
            guard let path = fields[key] as? String else { return false }
            return def.staleModelPath(key, path, env: env)
        }
    }) {
        nodes = nodeInfoCache.refresh { makeNodes(env: env) }
        prompt = normalizeLegacyInputs(rawPrompt, nodes: nodes)
        v = validatePrompt(prompt, nodes: nodes)
    }
    if let error = v.error {
        log("Workflow rejected: \(error["message"] ?? "") \(v.nodeErrors.isEmpty ? "" : jsonString(v.nodeErrors))")
        return jsonResponse(["error": error, "node_errors": v.nodeErrors] as JSON, status: .badRequest)
    }
    var number = Double(queue.nextNumber())
    if let n = asDouble(body["number"]) { number = n } else if asBool(body["front"]) == true { number = -number }
    let id = (body["prompt_id"] as? String) ?? UUID().uuidString.lowercased()
    var extra = body["extra_data"] as? JSON ?? [:]
    let clientId = body["client_id"] as? String
    if let clientId { extra["client_id"] = clientId }
    let createTime = nowMillis()
    extra["create_time"] = createTime
    log("Got prompt \(id.prefix(8))")
    queue.enqueue(QueueItem(number: number, id: id, prompt: prompt, extraData: extra, outputs: v.outputs,
                            clientId: clientId, createTime: createTime))
    return jsonResponse(["prompt_id": id, "number": number, "node_errors": [:] as JSON] as JSON)
}
api(.get, "/queue") { _, _ in
    let s = queue.snapshot()
    return jsonResponse(["queue_running": s.running.map(\.asArray), "queue_pending": s.pending.map(\.asArray)] as JSON)
}
api(.post, "/queue") { req, _ in
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    if asBool(body["clear"]) == true { queue.deletePending(nil) }
    if let ids = body["delete"] as? [String] { queue.deletePending(ids) }
    return jsonResponse(NSNull())
}
api(.post, "/interrupt") { req, _ in
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    queue.interrupt(body["prompt_id"] as? String)
    return jsonResponse(NSNull())
}
api(.post, "/comfyswift/memory") { req, _ in
    // the app's setting, changed while the server runs: {"economical": true}
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    if let e = asBool(body["economical"]) { env.economicalMemory = e; log("Memory: \(e ? "low memory" : "automatic")") }
    return jsonResponse(["economical": env.economicalMemory] as JSON)
}
api(.post, "/free") { req, _ in
    // ComfyUI: {"unload_models": true, "free_memory": true}; the frontend's "Free model and node cache" button
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    if (body["unload_models"] as? Bool) == true || (body["free_memory"] as? Bool) == true { queue.requestFree(); ObjectSelector.shared.unload() }
    return jsonResponse(NSNull())
}
api(.get, "/history") { req, _ in
    jsonResponse(queue.historyJSON(maxItems: req.formQuery.get("max_items").flatMap { Int($0) }))
}
api(.get, "/history/:id") { _, ctx in jsonResponse(queue.historyJSON(id: ctx.parameters.get("id"))) }
api(.post, "/history") { req, _ in
    let body = parseJSON(try await readBody(req)) as? JSON ?? [:]
    if asBool(body["clear"]) == true { queue.deleteHistory(nil) }
    if let ids = body["delete"] as? [String] { queue.deleteHistory(ids) }
    return jsonResponse(NSNull())
}

/// The newer jobs list used by the queue / assets panel.
func jobJSON(id: String, entry: JSON?, item: QueueItem?, status: String, full: Bool) -> JSON {
    var job: JSON = ["id": id, "status": status]
    if let item { job["priority"] = item.number; job["create_time"] = item.createTime }
    guard let entry else { job["outputs_count"] = 0; return job }
    if let p = entry["prompt"] as? [Any], p.count == 5 {
        job["priority"] = p[0]
        if let extra = p[3] as? JSON {
            job["create_time"] = extra["create_time"]
            if let wid = ((extra["extra_pnginfo"] as? JSON)?["workflow"] as? JSON)?["id"] { job["workflow_id"] = wid }
        }
    }
    let st = entry["status"] as? JSON ?? [:]
    for m in st["messages"] as? [[Any]] ?? [] {
        guard m.count == 2, let name = m[0] as? String, let d = m[1] as? JSON else { continue }
        if name == "execution_start" { job["execution_start_time"] = d["timestamp"] }
        if ["execution_success", "execution_error", "execution_interrupted"].contains(name) { job["execution_end_time"] = d["timestamp"] }
        if name == "execution_error" { job["execution_error"] = d }
    }
    var count = 0
    var preview: JSON?
    let outputs = entry["outputs"] as? JSON ?? [:]
    for (nid, o) in outputs {
        for img in ((o as? JSON)?["images"] as? [JSON]) ?? [] {
            count += 1
            if preview == nil || (img["type"] as? String == "output" && preview?["type"] as? String != "output") {
                var p = img
                p["nodeId"] = nid
                p["mediaType"] = "images"
                preview = p
            }
        }
    }
    job["outputs_count"] = count
    job["previewable_outputs_count"] = count
    if let preview { job["preview_output"] = preview }
    if full {
        job["outputs"] = outputs
        job["execution_status"] = st
        job["execution_meta"] = entry["meta"] ?? [:]
        if let p = entry["prompt"] as? [Any], p.count == 5 { job["workflow"] = ["prompt": p[2], "extra_data": p[3]] }
    }
    return job
}

func allJobs() -> [JSON] {
    let s = queue.snapshot()
    var jobs: [JSON] = []
    for i in s.running { jobs.append(jobJSON(id: i.id, entry: nil, item: i, status: "in_progress", full: false)) }
    for i in s.pending { jobs.append(jobJSON(id: i.id, entry: nil, item: i, status: "pending", full: false)) }
    for h in s.history {
        let st = (h.entry["status"] as? JSON)?["status_str"] as? String
        let interrupted = ((h.entry["status"] as? JSON)?["messages"] as? [[Any]] ?? []).contains { ($0.first as? String) == "execution_interrupted" }
        let status = st == "error" ? (interrupted ? "cancelled" : "failed") : "completed"
        jobs.append(jobJSON(id: h.id, entry: h.entry, item: nil, status: status, full: false))
    }
    return jobs
}

router.get("/api/jobs") { req, _ -> Response in
    let q = req.formQuery
    var jobs = allJobs()
    if let st = q.get("status") {
        let wanted = Set(st.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() })
        jobs = jobs.filter { wanted.contains($0["status"] as! String) }
    }
    if let wid = q.get("workflow_id") { jobs = jobs.filter { ($0["workflow_id"] as? String) == wid } }
    let desc = (q.get("sort_order") ?? "desc") == "desc"
    jobs.sort {
        let a = asInt($0["create_time"]) ?? 0, b = asInt($1["create_time"]) ?? 0
        return desc ? a > b : a < b
    }
    let total = jobs.count
    let offset = max(0, q.get("offset").flatMap { Int($0) } ?? 0)
    let limit = q.get("limit").flatMap { Int($0) }
    var page = Array(jobs.dropFirst(offset))
    if let limit { page = Array(page.prefix(max(0, limit))) }
    return jsonResponse(["jobs": page, "pagination": ["offset": offset, "limit": limit as Any? ?? NSNull(), "total": total,
                                                       "has_more": offset + page.count < total] as JSON] as JSON)
}
router.get("/api/jobs/:id") { _, ctx -> Response in
    let id = ctx.parameters.get("id") ?? ""
    let s = queue.snapshot()
    if let h = s.history.first(where: { $0.id == id }) {
        let st = (h.entry["status"] as? JSON)?["status_str"] as? String
        return jsonResponse(jobJSON(id: id, entry: h.entry, item: nil, status: st == "error" ? "failed" : "completed", full: true))
    }
    if let i = s.running.first(where: { $0.id == id }) { return jsonResponse(jobJSON(id: id, entry: nil, item: i, status: "in_progress", full: true)) }
    if let i = s.pending.first(where: { $0.id == id }) { return jsonResponse(jobJSON(id: id, entry: nil, item: i, status: "pending", full: true)) }
    return jsonResponse(["error": "Job not found"] as JSON, status: .notFound)
}
router.post("/api/jobs/:id/cancel") { _, ctx -> Response in
    let id = ctx.parameters.get("id") ?? ""
    queue.deletePending([id])
    queue.interrupt(id)
    return jsonResponse(["success": true] as JSON)
}

// MARK: WebSocket

router.ws("/ws") { _, _ in .upgrade([:]) } onUpgrade: { inbound, outbound, context in
    let clientId = context.request.uri.queryParameters.get("clientId").map { String($0) } ?? UUID().uuidString.replacingOccurrences(of: "-", with: "")
    let (stream, token) = hub.register(clientId)
    defer { hub.unregister(clientId, token: token) }
    try await outbound.write(.text(jsonString([
        "type": "status", "data": ["status": ["exec_info": ["queue_remaining": queue.remaining]], "sid": clientId] as JSON,
    ] as JSON)))
    try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask {
            for await msg in stream {
                switch msg {
                case .text(let t): try await outbound.write(.text(t))
                case .binary(let d): try await outbound.write(.binary(ByteBuffer(bytes: d)))
                }
            }
        }
        group.addTask {
            for try await message in inbound.messages(maxSize: 1 << 20) {
                if case .text(let t) = message, t.contains("\"feature_flags\"") {
                    hub.send("feature_flags", ["supports_preview_metadata": true, "max_upload_size": 104_857_600], to: clientId)
                }
            }
        }
        try await group.next()
        group.cancelAll()
    }
}

// MARK: - Start

log("ComfyUI-S \(version)")
log("Frontend:    \(env.frontendDir.path)")
log("Models:      \(env.sdmlxModels.path) (\(env.sdxlPackages().count) SDXL packages)")
for r in env.extraModelRoots { log("             + \(r.path)") }
log("Input:       \(env.inputDir.path)")
log("Output:      \(env.outputDir.path)")
log("Device:      \(AneConfig.chipName()) · MLX \(PromptQueue.cpuOnly ? "CPU" : "Metal") · \(ProcessInfo.processInfo.physicalMemory >> 30) GiB unified memory")
log(AneConfig.enabled ? "Neural Engine: on (\(Int(AneConfig.fraction * 100))% of large matrix multiplications, \(AneConfig.chipName()))" : "Neural Engine: off (\(AneConfig.chipName()))")
log("Open:        http://\(host):\(port)")

let app = Application(
    router: router,
    server: .http1WebSocketUpgrade(webSocketRouter: router),
    configuration: .init(address: .hostname(host, port: port), serverName: "ComfyUI-S"))
// Open browser connections would hold up a graceful shutdown for good: end shortly after the request to stop
let stopSignals = [SIGTERM, SIGINT].map { s in
    let source = DispatchSource.makeSignalSource(signal: s, queue: .global())
    source.setEventHandler { DispatchQueue.global().asyncAfter(deadline: .now() + 1) { exit(0) } }
    source.resume()
    return source
}
try await app.runService()
