import AppKit
import ComfyStorage
import WebKit

/// Available only to the local editor. No filesystem paths are accepted from JavaScript.
@MainActor
final class BrowserFolderPicker: NSObject, WKScriptMessageHandlerWithReply {
    private let origin: URL
    init(origin: URL) { self.origin = origin }

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage,
                               replyHandler: @escaping (Any?, String?) -> Void) {
        let caller = message.frameInfo.securityOrigin
        guard message.frameInfo.isMainFrame, caller.protocol == origin.scheme,
              caller.host == origin.host, caller.port == origin.port,
              let body = message.body as? [String:String] else {
            replyHandler(nil, "Unavailable outside the local editor.")
            return
        }
        var result: [String:Any] = [:]
        switch body["action"] {
        case "list": break
        case "pin":
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.canCreateDirectories = true
            panel.prompt = "Pin Folder"
            panel.message = "Show this folder in the image and prompt browsers. Files stay in place."
            if panel.runModal() == .OK, let url = panel.url {
                let folder = url.resolvingSymlinksInPath().standardizedFileURL
                if folder == ServerController.inputDir.resolvingSymlinksInPath().standardizedFileURL {
                    result["selected"] = "input"
                } else if folder == ServerController.outputDir.resolvingSymlinksInPath().standardizedFileURL {
                    result["selected"] = "output"
                } else {
                    result["selected"] = BrowserFolders.pin(url)
                }
            }
        case "unpin":
            guard let id = body["id"] else { replyHandler(nil, "Missing folder."); return }
            BrowserFolders.unpin(id)
        default:
            replyHandler(nil, "Unknown folder action.")
            return
        }
        result["tabs"] = BrowserFolders.tabs()
        replyHandler(result, nil)
    }
}
