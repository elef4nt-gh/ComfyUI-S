import ComfyStorage
// Server side of the SDMLX Suite's image and prompt browsers (sdmlx_image_browser.js / prompt browser):
// list folders and images of the input / output library, thumbnails, move to Trash, read prompt text files.

import AppKit
import CryptoKit
import Foundation

/// Thumbnails like the Suite's image browser: generated once per file version (path, size, dates, inode) and kept,
/// so reopening the browser (which adds a fresh ?v= stamp to every URL) costs nothing. RAM LRU (like the Suite) plus a
/// disk cache in the app data folder that survives app restarts. At most 8 generated at a time, off the server threads.
final class ThumbnailCache: @unchecked Sendable {
    static let shared = ThumbnailCache()
    private let lock = NSLock()
    private var ram: [String: Data] = [:]
    private var order: [String] = []  // LRU, oldest first
    private var ramBytes = 0
    private let ramMaxBytes = 96 << 20, ramMaxEntries = 2000
    private let diskMaxBytes: Int64 = 1 << 30
    private var writesSincePrune = 0
    private var inFlight: [String: [CheckedContinuation<Data, Error>]] = [:]
    let work: OperationQueue = { let q = OperationQueue(); q.maxConcurrentOperationCount = 8; q.qualityOfService = .userInitiated; return q }()
    let dir: URL = {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        let d = AppDataPaths.server?.thumbnails ?? base.appending(path: "ComfyUI-S/thumbnails-v1")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()

    /// version key of a file: changes when it is replaced or edited (also when a trashed name is reused)
    static func key(_ url: URL) -> String? {
        let r = url.resolvingSymlinksInPath()
        guard let a = try? FileManager.default.attributesOfItem(atPath: r.path) else { return nil }
        let parts = [r.path, "\((a[.size] as? Int) ?? 0)", "\(((a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0))",
                     "\(((a[.creationDate] as? Date)?.timeIntervalSince1970 ?? 0))", "\((a[.systemFileNumber] as? Int) ?? 0)", "320-jpeg70"]
        return SHA256.hash(data: Data(parts.joined(separator: "|").utf8)).map { String(format: "%02x", $0) }.joined()
    }

    private func ramGet(_ k: String) -> Data? {
        lock.lock(); defer { lock.unlock() }
        guard let d = ram[k] else { return nil }
        if let i = order.firstIndex(of: k) { order.remove(at: i) }
        order.append(k)
        return d
    }
    private func ramPut(_ k: String, _ d: Data) {
        lock.lock(); defer { lock.unlock() }
        if ram[k] == nil { order.append(k); ramBytes += d.count }
        ram[k] = d
        while ramBytes > ramMaxBytes || order.count > ramMaxEntries, let old = order.first {
            order.removeFirst()
            ramBytes -= ram.removeValue(forKey: old)?.count ?? 0
        }
    }
    private func diskURL(_ k: String) -> URL { dir.appending(path: String(k.prefix(2))).appending(path: k) }

    /// (data, etag); throws LibraryBrowser.Failure
    func get(_ url: URL) async throws -> (Data, String) {
        guard let k = Self.key(url) else { throw LibraryBrowser.Failure(status: 404, message: "Image no longer exists.") }
        let etag = "\"" + k.prefix(32) + "\""
        if let d = ramGet(k) { return (d, etag) }
        let d: Data = try await withCheckedThrowingContinuation { (c: CheckedContinuation<Data, Error>) in
            lock.lock()
            if inFlight[k] != nil { inFlight[k]!.append(c); lock.unlock(); return }  // same picture requested twice: one decode
            inFlight[k] = [c]
            lock.unlock()
            work.addOperation { [self] in
                let result: Result<Data, Error>
                let f = diskURL(k)
                if let cached = try? Data(contentsOf: f), !cached.isEmpty {
                    try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: f.path)  // LRU on disk
                    result = .success(cached)
                } else {
                    result = Result { try autoreleasepool { try LibraryBrowser.thumbnail(url) } }
                    if case .success(let data) = result { store(f, data) }
                }
                if case .success(let data) = result { ramPut(k, data) }
                lock.lock(); let waiting = inFlight.removeValue(forKey: k) ?? []; lock.unlock()
                for w in waiting { w.resume(with: result) }
            }
        }
        return (d, etag)
    }

    /// Generates previews of these files in the background (the next page of the browser), lowest priority.
    func warm(_ urls: [URL]) {
        for u in urls {
            let op = BlockOperation { [self] in
                guard let k = Self.key(u) else { return }
                lock.lock(); let known = ram[k] != nil || inFlight[k] != nil; lock.unlock()
                if known || FileManager.default.fileExists(atPath: diskURL(k).path) { return }
                if let d = try? autoreleasepool(invoking: { try LibraryBrowser.thumbnail(u) }) { store(diskURL(k), d); ramPut(k, d) }
            }
            op.queuePriority = .veryLow  // previews the browser is waiting for go first
            work.addOperation(op)
        }
    }

    private func store(_ f: URL, _ data: Data) {
        try? FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: f, options: .atomic)
        lock.lock(); writesSincePrune += 1; let prune = writesSincePrune >= 500; if prune { writesSincePrune = 0 }; lock.unlock()
        if prune { pruneDisk() }
    }

    /// keeps the disk cache under 1 GB (least recently used first)
    func pruneDisk() {
        let keys: [URLResourceKey] = [.contentModificationDateKey, .fileSizeKey]
        guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: keys) else { return }
        var files: [(URL, Date, Int64)] = []
        var total: Int64 = 0
        for case let u as URL in e {
            guard let v = try? u.resourceValues(forKeys: Set(keys)), let size = v.fileSize else { continue }
            files.append((u, v.contentModificationDate ?? .distantPast, Int64(size))); total += Int64(size)
        }
        guard total > diskMaxBytes else { return }
        for (u, _, size) in files.sorted(by: { $0.1 < $1.1 }) {
            try? FileManager.default.removeItem(at: u); total -= size
            if total <= diskMaxBytes * 8 / 10 { break }
        }
    }
}

/// Session only. Menus and gallery pages share an ordered list, never the JPEG cache.
/// Recheck the directory on each request (including symlink targets). A recursive
/// search always starts fresh because nested changes need not touch the parent.
final class ImageListings: @unchecked Sendable {
    static let shared = ImageListings()
    struct Listing {
        let directories: [String]
        let files: [String]
        var count: Int { directories.count + files.count }
    }
    private struct Key: Hashable {
        let root: URL
        let folder, needle, sort: String
        let volume: dev_t
        let inode: ino_t
        let seconds, nanos: Int
    }
    private let lock = NSLock()
    private var entries: [(key: Key, listing: Listing, expiry: TimeInterval)] = []
    private var revision = 0

    func invalidate() {
        lock.lock(); defer { lock.unlock() }
        entries.removeAll()
        revision += 1
    }

    func list(root: URL, folder: String, needle: String, sort: String?, refresh: Bool) throws -> Listing {
        let dir = try LibraryBrowser.directory(root, folder)
        var info = stat()
        guard stat(dir.path, &info) == 0 else {
            throw LibraryBrowser.Failure(status: 404, message: "Folder unavailable.")
        }
        let key = Key(root: root, folder: folder, needle: needle, sort: sort ?? "name_asc",
                      volume: info.st_dev, inode: info.st_ino,
                      seconds: info.st_mtimespec.tv_sec, nanos: info.st_mtimespec.tv_nsec)
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock()
        entries.removeAll { $0.expiry <= now }
        if !refresh, let index = entries.firstIndex(where: { $0.key == key }) {
            let hit = entries.remove(at: index)
            entries.append(hit)
            lock.unlock()
            return hit.listing
        }
        if refresh {
            entries.removeAll { $0.key == key }
            revision += 1
        }
        let ticket = revision
        lock.unlock()

        // No lock during filesystem access, particularly on shared volumes.
        let result = try LibraryBrowser.scan(root: root, sub: folder, extensions: LibraryBrowser.imageExtensions,
                                             recursive: !needle.isEmpty, needle: needle)
        let listing = Listing(directories: LibraryBrowser.ordered(result.directories, root: root, sort: sort),
                              files: LibraryBrowser.ordered(result.files, root: root, sort: sort))
        lock.lock(); defer { lock.unlock() }
        if ticket == revision {
            entries.removeAll { $0.key == key }
            entries.append((key, listing, ProcessInfo.processInfo.systemUptime + 30))
            while entries.count > 16 || entries.reduce(0, { $0 + $1.listing.count }) > 150_000 {
                entries.removeFirst()
            }
        }
        return listing
    }
}

enum LibraryBrowser {
    static let imageExtensions: Set<String> = ["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "heic"]

    struct Failure: Error { let status: Int; let message: String }

    /// natural sort ("img2" < "img10")
    static func natural(_ a: String, _ b: String) -> Bool {
        a.compare(b, options: [.numeric, .caseInsensitive]) == .orderedAscending
    }

    /// Order of the browser listings: name_asc (default), name_desc, date_desc (newest first), date_asc.
    /// Date = modification date of the file or folder; equal dates fall back to the name.
    static func ordered(_ paths: [String], root: URL, sort: String?) -> [String] {
        switch sort {
        case "name_desc": return paths.sorted { natural($1, $0) }
        case "date_desc", "date_asc":
            let newest = sort == "date_desc"
            let dates = Dictionary(paths.map { p in
                (p, (try? root.appending(path: p).resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast)
            }, uniquingKeysWith: { a, _ in a })
            return paths.sorted { a, b in
                let da = dates[a]!, db = dates[b]!
                if da != db { return newest ? da > db : da < db }
                return natural(a, b)
            }
        default: return paths.sorted(by: natural)
        }
    }

    static func directory(_ root: URL, _ sub: String) throws -> URL {
        if sub.contains("\\") || sub.contains("\0") || sub.hasPrefix("/") || sub.split(separator: "/").contains("..") {
            throw Failure(status: 400, message: "Folder must be relative to the selected library.")
        }
        let dir = sub.isEmpty ? root : root.appending(path: sub)
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else {
            throw Failure(status: 404, message: "Folder no longer exists.")
        }
        return dir
    }

    private struct DirectoryID: Hashable {
        let volume: dev_t
        let inode: ino_t
        init(_ info: stat) { volume = info.st_dev; inode = info.st_ino }
    }

    /// Keep library-relative names in workflows. Only the filesystem walk follows links.
    /// Track ancestors per branch so two links to the same album both remain usable.
    static func scan(root: URL, sub: String = "", extensions: Set<String>, recursive: Bool,
                     needle: String = "") throws -> (directories: [String], files: [String]) {
        let dir = try directory(root, sub)
        var ancestors = Set<DirectoryID>()
        var parent = root
        var info = stat()
        // Include parents above the current browser folder, even when opened directly.
        for part in [""] + sub.split(separator: "/").map(String.init) {
            if !part.isEmpty { parent.append(path: part) }
            guard stat(parent.path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR,
                  ancestors.insert(DirectoryID(info)).inserted else {
                throw Failure(status: 404, message: "Folder unavailable or circular link.")
            }
        }

        var directories: [String] = [], files: [String] = []
        var pending = [(sub, dir.resolvingSymlinksInPath(), ancestors)]
        let keys: [URLResourceKey] = [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey]
        while let (folder, target, parents) = pending.popLast() {
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: target, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles]) else { continue }
            for url in entries {
                guard let values = try? url.resourceValues(forKeys: Set(keys)) else { continue }
                let name = url.lastPathComponent
                let rel = folder.isEmpty ? name : folder + "/" + name
                if values.isSymbolicLink == true || values.isDirectory == true {
                    // stat follows the entire link chain. Broken and cyclic links fail here.
                    guard stat(url.path, &info) == 0 else { continue }
                    if info.st_mode & S_IFMT == S_IFDIR {
                        let id = DirectoryID(info)
                        guard !parents.contains(id) else { continue }
                        if folder == sub { directories.append(rel) }
                        if recursive {
                            let next = values.isSymbolicLink == true ? url.resolvingSymlinksInPath() : url
                            pending.append((rel, next, parents.union([id])))
                        }
                        continue
                    }
                    guard info.st_mode & S_IFMT == S_IFREG else { continue }
                } else if values.isRegularFile != true { continue }
                if extensions.contains(url.pathExtension.lowercased()), needle.isEmpty || rel.lowercased().contains(needle) {
                    files.append(rel)
                }
            }
        }
        return (directories, files)
    }

    /// GET /sdmlx/image-browser?type=&subfolder=&q=&offset=&limit=
    static func browse(root: URL, kind: String, sub: String, query: String, offset: Int, limit: Int,
                       sort: String?, refresh: Bool, menu: Bool, focus: String?) throws -> JSON {
        guard offset >= 0, (1 ... 100).contains(limit), query.count <= 256 else { throw Failure(status: 400, message: "Invalid page size or offset.") }
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let result = try ImageListings.shared.list(root: root, folder: sub, needle: needle, sort: sort,
                                                   refresh: refresh || (!needle.isEmpty && offset == 0))
        let rows = result.files
        // Combo arrows need the ordered paths only. Never prefetch an entire menu.
        if menu { return ["paths": rows] }
        // Start near the selection without fetching every preceding gallery page.
        var start = offset
        if offset == 0, needle.isEmpty, let focus, let index = rows.firstIndex(of: focus) {
            start = (index / limit) * limit
        }
        let upcoming = rows.dropFirst(start).dropFirst(limit).prefix(limit)
        ThumbnailCache.shared.warm(upcoming.map { root.appending(path: $0) })
        let page: [JSON] = rows.dropFirst(start).prefix(limit).map { rel in
            ["filename": (rel as NSString).lastPathComponent, "subfolder": (rel as NSString).deletingLastPathComponent,
             "type": kind, "value": kind.hasPrefix("pin-") ? "@\(kind)/\(rel)" : rel + (kind == "output" ? " [output]" : "")]
        }
        return ["type": kind, "subfolder": sub, "directories": result.directories, "images": page, "total": rows.count,
                "offset": start, "limit": limit, "warnings": [String]()]
    }

    static func imageFile(root: URL, sub: String, name: String) throws -> URL {
        if name.isEmpty || name == "." || name == ".." || name.contains("/") || name.contains("\\") {
            throw Failure(status: 400, message: "Invalid image name.")
        }
        let f = try directory(root, sub).appending(path: name)
        guard FileManager.default.fileExists(atPath: f.path) else { throw Failure(status: 404, message: "Image no longer exists.") }
        guard imageExtensions.contains(f.pathExtension.lowercased()) else { throw Failure(status: 400, message: "Not an image file.") }
        return f
    }

    /// 320 px JPEG preview (the Suite sends WebP; any image type works in the browser)
    static func thumbnail(_ url: URL) throws -> Data {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                                                   kCGImageSourceCreateThumbnailWithTransform: true,
                                                                   kCGImageSourceShouldCacheImmediately: true,
                                                                   kCGImageSourceThumbnailMaxPixelSize: 320] as CFDictionary)
        else { throw Failure(status: 415, message: "Preview unavailable for this image.") }
        let hasAlpha = cg.alphaInfo != .none && cg.alphaInfo != .noneSkipLast && cg.alphaInfo != .noneSkipFirst
        let out = NSMutableData()
        let type = (hasAlpha ? "public.png" : "public.jpeg") as CFString
        guard let dest = CGImageDestinationCreateWithData(out, type, 1, nil) else { throw Failure(status: 415, message: "Preview unavailable for this image.") }
        // no metadata: the preview does not need embedded prompts / EXIF (like the Suite)
        CGImageDestinationAddImage(dest, cg, hasAlpha ? nil : [kCGImageDestinationLossyCompressionQuality: 0.7] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { throw Failure(status: 415, message: "Preview unavailable for this image.") }
        return out as Data
    }

    static func trash(_ url: URL) throws {
        // Never trash a folder, including one with an image extension or one reached by a link.
        var info = stat()
        guard stat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
            throw Failure(status: 400, message: "Choose an existing file.")
        }
        do { try FileManager.default.trashItem(at: url, resultingItemURL: nil) } catch {
            throw Failure(status: 500, message: "macOS could not move the file to the Trash.")
        }
    }

    // MARK: prompt browser

    static let promptExtensions: Set<String> = ["png", "webp", "jpg", "jpeg", "txt"]

    // Pinned images appear to Comfy as input images under a virtual folder.
    // Only browser reads, image loading and cache signatures resolve this prefix.
    // Upload and deletion routes never map it to an external directory.
    static func mediaFile(_ env: Environment, root: URL, folder: String = "", name: String) -> URL? {
        let path = folder.isEmpty ? name : folder + "/" + name
        if root == env.inputDir, path.hasPrefix("@pin-") {
            let pieces = path.split(separator: "/", maxSplits: 1)
            if let first = pieces.first, first.count == 21, first.dropFirst(5).allSatisfy({ $0.isHexDigit }) {
                guard pieces.count == 2, let dir = BrowserFolders.root(String(first.dropFirst())),
                      let components = try? parts(String(pieces[1])),
                      let filename = components.last, imageExtensions.contains((filename as NSString).pathExtension.lowercased())
                else { return nil }
                return dir.appending(path: components.joined(separator: "/"))
            }
        }
        guard let parent = safeChild(root, folder) else { return nil }
        return safeChild(parent, name)
    }

    static func selectedImage(_ env: Environment, _ value: String) throws -> URL {
        var name = value, root = env.inputDir
        for (tag, dir) in [(" [output]", env.outputDir), (" [input]", env.inputDir), (" [temp]", env.tempDir)]
        where name.hasSuffix(tag) {
            name = String(name.dropLast(tag.count))
            root = dir
            break
        }
        guard !name.isEmpty else { throw NodeError("Select an image in the Load Image node.") }
        guard let url = mediaFile(env, root: root, name: name), FileManager.default.fileExists(atPath: url.path) else {
            if name.hasPrefix("@pin-") { throw NodeError("Image unavailable. Reconnect the drive or pin the original folder again.") }
            throw NodeError("Image not found: \(name)")
        }
        return url
    }

    static func promptRoot(_ env: Environment, _ library: String) throws -> URL {
        switch library {
        case "prompts": return env.inputDir.appending(path: "prompts") // Legacy clients only.
        case "input": return env.inputDir
        case "output": return env.outputDir
        default:
            guard let root = BrowserFolders.root(library) else { throw Failure(status: 400, message: "Invalid library.") }
            return root
        }
    }
    static func parts(_ path: String) throws -> [String] {
        let p = path.isEmpty ? [] : path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        if p.contains(where: { $0.isEmpty || $0.hasPrefix(".") || $0.contains("\\") || $0.contains("\0") }) {
            throw Failure(status: 400, message: "Invalid prompt path.")
        }
        return p
    }
    static func preview(_ url: URL) -> String? {
        guard let h = try? FileHandle(forReadingFrom: url), let d = try? h.read(upToCount: 1536) else { return nil }
        try? h.close()
        let t = String(decoding: d, as: UTF8.self).replacingOccurrences(of: "\u{FEFF}", with: "")
        return t.components(separatedBy: .newlines).prefix(4).joined(separator: "\n")
    }
    /// GET /sdmlx/prompt-browser?library=&folder=&offset= | &view=gallery&q=&limit= | &file=
    static func prompts(_ env: Environment, _ q: [String: String]) throws -> JSON {
        let library = q["library"] ?? "input"
        let root = try promptRoot(env, library)
        if let file = q["file"] {
            let p = try parts(file)
            guard let last = p.last, promptExtensions.contains((last as NSString).pathExtension.lowercased()) else { throw Failure(status: 400, message: "Choose a supported file.") }
            let url = root.appending(path: p.joined(separator: "/"))
            guard FileManager.default.fileExists(atPath: url.path) else { throw Failure(status: 404, message: "Prompt file or folder no longer exists.") }
            if url.pathExtension.lowercased() == "txt" {
                return ["text": (try? String(contentsOf: url, encoding: .utf8))?.replacingOccurrences(of: "\u{FEFF}", with: "") ?? ""]
            }
            return imagePrompts(url, imagePath: library == "output" ? p.joined(separator: "/") : nil)
        }
        let folder = try parts(q["folder"] ?? "")
        let offset = Int(q["offset"] ?? "0") ?? 0
        guard offset >= 0 else { throw Failure(status: 400, message: "Invalid page size or offset.") }
        let dir = folder.isEmpty ? root : root.appending(path: folder.joined(separator: "/"))
        if folder.isEmpty && !library.hasPrefix("pin-") && !FileManager.default.fileExists(atPath: root.path) {
            return q["view"] == "gallery" ? ["directories": [String](), "images": [JSON](), "total": 0, "warnings": [String]()] : ["items": [JSON](), "next": NSNull()]
        }
        guard FileManager.default.fileExists(atPath: dir.path) else { throw Failure(status: 404, message: "Prompt file or folder no longer exists.") }
        let gallery = q["view"] == "gallery"
        let needle = gallery ? (q["q"] ?? "").trimmingCharacters(in: .whitespaces).lowercased() : ""
        let result = try scan(root: root, sub: folder.joined(separator: "/"), extensions: promptExtensions,
                              recursive: !needle.isEmpty, needle: needle)
        if gallery {
            let limit = Int(q["limit"] ?? "48") ?? 48
            guard limit >= 0 else { throw Failure(status: 400, message: "Invalid page size or offset.") }
            let matches = ordered(result.files, root: root, sort: q["sort"])
            let directories = ordered(result.directories, root: root, sort: q["sort"])
            let page = offset < matches.count ? Array(matches[offset ..< min(matches.count, offset + limit)]) : []
            let files: [JSON] = page.map { rel in
                let parent = (rel as NSString).deletingLastPathComponent, name = (rel as NSString).lastPathComponent
                var item: JSON = ["filename": name, "path": rel,
                                  "subfolder": library == "prompts" ? ["prompts", parent].filter { !$0.isEmpty }.joined(separator: "/") : parent,
                                  "type": library == "prompts" ? "input" : library]
                if name.lowercased().hasSuffix(".txt") { item["preview"] = preview(root.appending(path: rel)) ?? "" }
                return item
            }
            return ["directories": directories, "images": files, "total": matches.count, "warnings": [String]()]
        }
        let entries = result.directories.sorted(by: natural).map { (($0 as NSString).lastPathComponent, true) }
            + result.files.sorted(by: natural).map { (($0 as NSString).lastPathComponent, false) }
        let page = offset < entries.count ? Array(entries[offset ..< min(entries.count, offset + 48)]) : []
        let items: [JSON] = page.map { name, isDir in
            var item: JSON = ["name": name, "directory": isDir]
            if !isDir {
                if name.lowercased().hasSuffix(".txt") { item["preview"] = preview(dir.appending(path: name)) ?? "" } else { item["image"] = true }
            }
            return item
        }
        let end = offset + items.count
        return ["items": items, "next": end < entries.count ? end : NSNull()]
    }

    /// Prompts embedded in a ComfyUI image: the API prompt's CLIP text encodes (positive first)
    /// PNG tEXt / iTXt / zTXt chunks (ImageIO does not expose ComfyUI's custom keys)
    static func pngTextChunks(_ url: URL) -> [String: String] {
        guard let d = try? Data(contentsOf: url, options: .mappedIfSafe), d.count > 8,
              d.prefix(8) == Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) else { return [:] }
        var out: [String: String] = [:]
        var i = 8
        let bytes = [UInt8](d)
        while i + 8 <= bytes.count {
            let n = Int(bytes[i]) << 24 | Int(bytes[i + 1]) << 16 | Int(bytes[i + 2]) << 8 | Int(bytes[i + 3])
            let type = String(decoding: bytes[i + 4 ..< i + 8], as: UTF8.self)
            let start = i + 8, end = start + n
            guard end + 4 <= bytes.count else { break }
            let body = Array(bytes[start ..< end])
            if type == "IEND" { break }
            if type == "tEXt" || type == "iTXt" || type == "zTXt", let z = body.firstIndex(of: 0) {
                let key = String(decoding: body[..<z], as: UTF8.self)
                var rest = Array(body[(z + 1)...])
                if type == "tEXt" {
                    out[key] = String(decoding: rest, as: UTF8.self)
                } else if type == "zTXt", rest.count > 1 {
                    rest.removeFirst()
                    if let t = inflateZlib(Data(rest)) { out[key] = String(decoding: t, as: UTF8.self) }
                } else if type == "iTXt", rest.count >= 2 {
                    let compressed = rest[0] == 1
                    rest.removeFirst(2)
                    // language tag and translated keyword, each zero terminated
                    for _ in 0 ..< 2 { if let z2 = rest.firstIndex(of: 0) { rest = Array(rest[(z2 + 1)...]) } }
                    if compressed { if let t = inflateZlib(Data(rest)) { out[key] = String(decoding: t, as: UTF8.self) } }
                    else { out[key] = String(decoding: rest, as: UTF8.self) }
                }
            }
            i = end + 4
        }
        return out
    }

    static func inflateZlib(_ d: Data) -> Data? {
        guard d.count > 6 else { return nil }
        let raw = d.subdata(in: 2 ..< d.count - 4)  // strip zlib header and Adler-32
        return try? (raw as NSData).decompressed(using: .zlib) as Data
    }

    static func imagePrompts(_ url: URL, imagePath: String? = nil) -> JSON {
        var chunks = pngTextChunks(url)
        if chunks.isEmpty, let src = CGImageSourceCreateWithURL(url as CFURL, nil),
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] {
            // ComfyUI stores "prompt" / "workflow" as PNG text chunks (WebP/JPEG: EXIF "prompt:..." strings)
            if let png = props[kCGImagePropertyPNGDictionary] as? [CFString: Any] {
                for (k, v) in png { if let s = v as? String { chunks[k as String] = s } }
            }
            for dictKey in [kCGImagePropertyExifDictionary, kCGImagePropertyTIFFDictionary] {
                for (_, v) in props[dictKey] as? [CFString: Any] ?? [:] {
                    guard let s = v as? String, let r = s.range(of: ":") else { continue }
                    let k = String(s[..<r.lowerBound])
                    if k == "prompt" || k == "workflow" { chunks[k] = String(s[r.upperBound...]) }
                }
            }
        }
        let texts = PromptImage.prompts(chunks: chunks, imagePath: imagePath)
        if texts.isEmpty { return ["error": "No prompt found in this image."] }
        return ["choices": texts]
    }
}
