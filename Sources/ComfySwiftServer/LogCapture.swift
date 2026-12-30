// Server log for the editor's log panel ("Logs" tab at the bottom), like ComfyUI's app/logger.py: everything the
// server writes to stdout/stderr is kept in memory (last 300 writes) and pushed to subscribed clients as "logs" events.
// Only in memory: a server restart (or the app's clean-state button) forgets it.

import Foundation
import ComfyStorage

final class LogCapture: @unchecked Sendable {
    static let shared = LogCapture()
    private let lock = NSLock()
    private var entries: [[String: String]] = []
    private let capacity = 300
    private var live: [String: String]?
    private var subscribers = Set<String>()
    /// Delivers new entries to one client (set once the WebSocket hub exists).
    var deliver: ((_ entries: [[String: String]], _ client: String) -> Void)?
    private let iso: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()

    /// Redirects stdout and stderr through pipes; the output still reaches the original streams (the app's log).
    func start() {
        setvbuf(stdout, nil, _IOLBF, 0)
        for fd in [STDOUT_FILENO, STDERR_FILENO] {
            var p: [Int32] = [0, 0]
            guard pipe(&p) == 0 else { continue }
            let original = dup(fd)
            dup2(p[1], fd)
            close(p[1])
            let reader = p[0]
            let t = Thread { [weak self] in
                var buf = [UInt8](repeating: 0, count: 65536)
                var lines = ServerLogLines()
                while true {
                    let n = read(reader, &buf, buf.count)
                    if n <= 0 { break }
                    _ = buf.withUnsafeBytes { write(original, $0.baseAddress, n) }
                    for line in lines.read(Data(buf.prefix(n))) {
                        self?.append(line.text, transient: line.live)
                    }
                }
            }
            t.name = "log-capture-\(fd)"
            t.start()
        }
    }

    private func append(_ text: String, transient: Bool) {
        lock.lock()
        let stamp = iso.string(from: Date())
        let message = transient ? text : text + "\n"
        let entry = ["t": stamp, "m": message]
        // The editor writes events to xterm. Erase only the previous live line.
        // Snapshots stay plain text and include just the current progress.
        let wire = live == nil ? entry : ["t": stamp, "m": "\r\u{1B}[2K" + message]
        live = transient ? entry : nil
        if !transient {
            entries.append(entry)
            if entries.count > capacity { entries.removeFirst(entries.count - capacity) }
        }
        let subs = subscribers
        lock.unlock()
        for s in subs { deliver?([wire], s) }
    }

    func snapshot() -> [[String: String]] {
        lock.lock(); defer { lock.unlock() }
        return entries + (live.map { [$0] } ?? [])
    }

    func subscribe(_ client: String, _ enabled: Bool) {
        lock.lock()
        if enabled { subscribers.insert(client) } else { subscribers.remove(client) }
        lock.unlock()
    }

    func isSubscribed(_ client: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return subscribers.contains(client)
    }

    func clear() { lock.lock(); entries.removeAll(); live = nil; lock.unlock() }

    static let size: [String: Int] = ["cols": 120, "rows": 40]
}
