import Foundation
import CryptoKit

/// Only the native folder picker writes these preferences. Workflow references
/// contain an opaque local ID and a relative path, never a mounted volume path.
public struct BrowserFolders {
    public static let key = "pinnedBrowserFolders"
    private static let saltKey = "browserFolderSalt"

    public static func pin(_ folder: URL, defaults: UserDefaults = .standard) -> String {
        let path = folder.standardizedFileURL.path
        var entries = defaults.array(forKey: key) as? [[String:String]] ?? []
        if let existing = entries.first(where: { $0["path"] == path })?["id"] { return existing }
        // Re-pinning the same folder restores references without retaining a history of removed paths.
        let salt = defaults.string(forKey: saltKey) ?? UUID().uuidString
        defaults.set(salt, forKey: saltKey)
        let hash = SHA256.hash(data: Data((salt + path).utf8))
        let id = "pin-" + hash.prefix(8).map { String(format: "%02x", $0) }.joined()
        entries.append(["id":id, "path":path])
        defaults.set(entries, forKey: key)
        defaults.synchronize()
        return id
    }

    public static func unpin(_ id: String, defaults: UserDefaults = .standard) {
        let entries = defaults.array(forKey: key) as? [[String:String]] ?? []
        defaults.set(entries.filter { $0["id"] != id }, forKey: key)
        defaults.synchronize()
    }

    public static func tabs(defaults: UserDefaults = .standard) -> [[String:String]] {
        let entries = defaults.array(forKey: key) as? [[String:String]] ?? []
        var labels = Set(["Input", "Output"])
        return entries.compactMap { row in
            guard let id = row["id"], let path = row["path"] else { return nil }
            let name = (path as NSString).lastPathComponent
            var label = name, n = 1
            while !labels.insert(label).inserted { n += 1; label = "\(name) (\(n))" }
            return ["id":id, "label":label]
        }
    }

    public static func root(_ id: String) -> URL? {
        guard id.hasPrefix("pin-"), id.count == 20,
              let domain = ProcessInfo.processInfo.environment[MetadataSettings.domainEnvironmentKey] else { return nil }
        let app = domain as CFString
        guard CFPreferencesAppSynchronize(app),
              let entries = CFPreferencesCopyAppValue(key as CFString, app) as? [[String:String]],
              let path = entries.first(where: { $0["id"] == id })?["path"], path.hasPrefix("/") else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }
}
