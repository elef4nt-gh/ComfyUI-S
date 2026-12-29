// Image upload (POST /upload/image), multipart/form-data like ComfyUI.

import Foundation

struct MultipartPart {
    let name: String
    let filename: String?
    let data: Data
}

func parseMultipart(_ body: Data, contentType: String) -> [MultipartPart] {
    guard let range = contentType.range(of: "boundary=") else { return [] }
    var boundary = String(contentType[range.upperBound...])
    if let semi = boundary.firstIndex(of: ";") { boundary = String(boundary[..<semi]) }
    boundary = boundary.trimmingCharacters(in: CharacterSet(charactersIn: "\" "))
    let delimiter = Data(("--" + boundary).utf8)
    let headerEnd = Data("\r\n\r\n".utf8)
    var parts: [MultipartPart] = []
    var cursor = body.startIndex
    while let start = body.range(of: delimiter, in: cursor ..< body.endIndex) {
        let partStart = start.upperBound
        guard let next = body.range(of: delimiter, in: partStart ..< body.endIndex) else { break }
        var chunk = body[partStart ..< next.lowerBound]
        cursor = next.lowerBound
        if chunk.starts(with: Data("\r\n".utf8)) { chunk = chunk.dropFirst(2) }
        if chunk.suffix(2) == Data("\r\n".utf8) { chunk = chunk.dropLast(2) }
        guard let h = chunk.range(of: headerEnd) else { continue }
        let headers = String(decoding: chunk[chunk.startIndex ..< h.lowerBound], as: UTF8.self)
        let content = Data(chunk[h.upperBound...])
        func field(_ key: String) -> String? {
            let token = key + "=\""
            var search = headers.startIndex ..< headers.endIndex
            while let r = headers.range(of: token, range: search) {
                let okBoundary = r.lowerBound == headers.startIndex || {
                    let prev = headers[headers.index(before: r.lowerBound)]
                    return prev == ";" || prev == " " || prev == "\t"
                }()
                if okBoundary {
                    let rest = headers[r.upperBound...]
                    guard let end = rest.firstIndex(of: "\"") else { return nil }
                    return String(rest[..<end])
                }
                search = r.upperBound ..< headers.endIndex
            }
            return nil
        }
        if let name = field("name") { parts.append(MultipartPart(name: name, filename: field("filename"), data: content)) }
    }
    return parts
}

/// Stores an uploaded image like ComfyUI: same name gets "name (1).png" unless overwrite is set.
func storeUpload(_ parts: [MultipartPart], env: Environment) throws -> JSON {
    guard let file = parts.first(where: { $0.name == "image" }), var filename = file.filename, !filename.isEmpty else {
        throw NodeError("No image in upload")
    }
    func text(_ n: String) -> String? { parts.first { $0.name == n }.map { String(decoding: $0.data, as: UTF8.self) } }
    let type = text("type") ?? "input"
    let subfolder = text("subfolder") ?? ""
    let overwrite = ["true", "1"].contains(text("overwrite") ?? "")
    let root = type == "temp" ? env.tempDir : type == "output" ? env.outputDir : env.inputDir
    guard let folder = safeChild(root, subfolder) else { throw NodeError("Invalid folder") }
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    filename = (filename as NSString).lastPathComponent
    var target = folder.appending(path: filename)
    if !overwrite {
        let base = (filename as NSString).deletingPathExtension, ext = (filename as NSString).pathExtension
        var i = 1
        while FileManager.default.fileExists(atPath: target.path) {
            if let existing = try? Data(contentsOf: target), existing == file.data { break }
            filename = ext.isEmpty ? "\(base) (\(i))" : "\(base) (\(i)).\(ext)"
            target = folder.appending(path: filename)
            i += 1
        }
    }
    try file.data.write(to: target)
    return ["name": filename, "subfolder": subfolder, "type": type]
}
