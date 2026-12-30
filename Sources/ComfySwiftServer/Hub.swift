// WebSocket client registry: the frontend connects to /ws?clientId=..., the server pushes JSON events
// and binary preview images.

import Foundation

enum WSOut: Sendable {
    case text(String)
    case binary(Data)
}

final class Hub: @unchecked Sendable {
    private let lock = NSLock()
    private var clients: [String: (token: UUID, continuation: AsyncStream<WSOut>.Continuation)] = [:]
    private let logCapture: LogCapture

    init(logCapture: LogCapture = .shared) {
        self.logCapture = logCapture
    }

    func register(_ id: String) -> (stream: AsyncStream<WSOut>, token: UUID) {
        let (stream, cont) = AsyncStream<WSOut>.makeStream(bufferingPolicy: .bufferingNewest(500))
        let token = UUID()
        lock.lock()
        clients[id]?.continuation.finish()
        clients[id] = (token, cont)
        lock.unlock()
        return (stream, token)
    }

    /// A reconnect with the same clientId can register before the old socket closes: only the connection that
    /// registered last may remove the client and its log subscription.
    func unregister(_ id: String, token: UUID) {
        lock.lock()
        defer { lock.unlock() }
        guard clients[id]?.token == token else { return }
        clients.removeValue(forKey: id)?.continuation.finish()
        // Under the lock so a reconnect cannot register between removal and unsubscribe. Deadlock-safe:
        // LogCapture.append releases its lock before calling deliver, and subscribe never calls into Hub.
        logCapture.subscribe(id, false)
    }

    private func deliver(_ msg: WSOut, to: String?) {
        lock.lock()
        if let to {
            clients[to]?.continuation.yield(msg)
        } else {
            for c in clients.values { c.continuation.yield(msg) }
        }
        lock.unlock()
    }

    /// Sends to one client, or to all if `to` is nil.
    func send(_ type: String, _ data: JSON, to: String? = nil) {
        deliver(.text(jsonString(["type": type, "data": data])), to: to)
    }

    /// PREVIEW_IMAGE_WITH_METADATA (type 4) like current ComfyUI: the frontend shows it on that node, also with
    /// Nodes 2.0; the plain type-1 preview only reaches the node the frontend thinks is running.
    func sendPreview(_ image: Data, to: String?, nodeId: String, promptId: String) {
        let meta: [String: Any] = ["node_id": nodeId, "display_node_id": nodeId, "parent_node_id": NSNull(), "real_node_id": nodeId,
                                   "prompt_id": promptId, "image_type": image.starts(with: "GIF8".utf8) ? "image/gif" : "image/jpeg"]
        let m = (try? JSONSerialization.data(withJSONObject: meta)) ?? Data("{}".utf8)
        var d = Data()
        withUnsafeBytes(of: UInt32(4).bigEndian) { d.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt32(m.count).bigEndian) { d.append(contentsOf: $0) }
        d.append(m)
        d.append(image)
        deliver(.binary(d), to: to)
    }
}
