// Window content: the ComfyUI editor (local Swift server or Comfy Cloud), startup status and settings.

import SwiftUI
import ComfyStorage
import WebKit

struct ContentView: View {
    @EnvironmentObject var server: ServerController
    @AppStorage("mode") private var mode = AppMode.local.rawValue
    @State private var showLog = false
    @State private var showSetup = false
    @AppStorage("setupDone") private var setupDone = false

    var body: some View {
        VStack(spacing: 0) {
        UpdateBanner()
        Group {
            if showSetup {
                // Shown instead of the editor: an overlay above the web view would not receive clicks,
                // and a modal sheet would block quitting the app.
                ScrollView {
                    SetupAssistant(onClose: { showSetup = false })
                        .environmentObject(server)
                        .frame(maxWidth: .infinity)
                }
            } else if mode == AppMode.cloud.rawValue {
                WebView(url: URL(string: "https://cloud.comfy.org")!, firstRunWorkflow: nil)
            } else {
                switch server.state {
                case .running(let port):
                    VStack(spacing: 0) {
                        if server.modelCount == 0 { NoModelBanner() }
                        WebView(url: URL(string: "http://127.0.0.1:\(port)")!, firstRunWorkflow: "SDXL Text to Image.json")
                    }
                case .starting, .stopped:
                    StatusView(title: "Starting ComfyUI-S…", detail: "The server will be ready in a moment.",
                               showSpinner: true, showLog: $showLog)
                case .failed(let message):
                    StatusView(title: "Server Stopped", detail: message, showSpinner: false, showLog: $showLog)
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Mode", selection: $mode) {
                    ForEach(AppMode.allCases) { Text($0.label).tag($0.rawValue) }
                }
                .pickerStyle(.segmented)
                .frame(width: 260)
            }
            ToolbarItem {
                Button { NSWorkspace.shared.open(ServerController.outputDir) } label: {
                    Label("Output Folder", systemImage: "folder")
                }
                .help("Open the folder containing your saved images")
            }
            ToolbarItem {
                Button { showLog.toggle() } label: { Label("Log", systemImage: "text.alignleft") }
                    .help("Show server log")
            }
        }
        }
        .sheet(isPresented: $showLog) { LogView().environmentObject(server) }
        .onAppear {
            UpdateChecker.shared.check()
            if !setupDone { showSetup = true }
        }
        .onReceive(NotificationCenter.default.publisher(for: .showSetupAssistant)) { _ in showSetup = true }
    }
}

/// Shown when no image model was found yet. Looks again every few seconds, so it goes away when a download has finished or a
/// file was put into the folder by hand.
struct NoModelBanner: View {
    @EnvironmentObject var server: ServerController
    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
            VStack(alignment: .leading, spacing: 2) {
                Text("No models found").bold()
                Text("Choose your model folders in Settings or download a model. You can also use an external drive.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            SettingsLink { Text("Settings…") }
            Button("Download a Model…") { NotificationCenter.default.post(name: .showSetupAssistant, object: nil) }
            Button("Reload") { server.restart() }
        }
        .padding(10)
        .background(.yellow.opacity(0.12))
        .task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 5_000_000_000)
                server.recount()
            }
        }
    }
}

struct StatusView: View {
    let title: String
    let detail: String
    let showSpinner: Bool
    @Binding var showLog: Bool
    @EnvironmentObject var server: ServerController

    var body: some View {
        VStack(spacing: 14) {
            if showSpinner { ProgressView() }
            Text(title).font(.title2)
            Text(detail).foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 480)
            HStack {
                if !showSpinner { Button("Restart") { server.restart() }.keyboardShortcut(.defaultAction) }
                Button("Log") { showLog = true }
                SettingsLink { Text("Settings…") }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct LogView: View {
    @EnvironmentObject var server: ServerController
    @Environment(\.dismiss) private var dismiss

    @State private var follow = true

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Label("Server Log", systemImage: "terminal").font(.headline)
                Spacer()
                Toggle("Follow output", isOn: $follow).toggleStyle(.checkbox)
            }
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(verbatim: server.log.joined(separator: "\n"))
                            .foregroundStyle(.white.opacity(0.9))
                        if let progress = server.liveProgress {
                            Text(verbatim: progress).foregroundStyle(.mint)
                        }
                        Color.clear.frame(height: 1).id("end")
                    }
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                }
                .background(Color(white: 0.095), in: RoundedRectangle(cornerRadius: 8))
                .onAppear { proxy.scrollTo("end", anchor: .bottom) }
                .onChange(of: server.log.last) { if follow { proxy.scrollTo("end", anchor: .bottom) } }
                .onChange(of: server.liveProgress) { if follow { proxy.scrollTo("end", anchor: .bottom) } }
                .onChange(of: follow) { if follow { proxy.scrollTo("end", anchor: .bottom) } }
            }
            HStack {
                Button("Copy") {
                    let lines = server.log + (server.liveProgress.map { [$0] } ?? [])
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(lines.joined(separator: "\n"), forType: .string)
                }
                Button("Show Log File") { NSWorkspace.shared.open(ServerController.logFolder) }
                Spacer()
                Button("Close") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .padding()
        .frame(width: 840, height: 500)
    }
}

struct SettingsView: View {
    @EnvironmentObject var server: ServerController
    @State private var changed = false
    @State private var folders = ServerController.modelFolders
    @State private var summaries: [URL: String] = [:]
    @AppStorage(MetadataSettings.pngKey) private var embedPNGMetadata = MetadataSettings.defaultValue
    @AppStorage(MetadataSettings.mp4Key) private var embedMP4Metadata = MetadataSettings.defaultValue
    @AppStorage("neuralEngine") private var neuralEngine = "auto"
    @AppStorage("mossSpeedCache") private var mossSpeedCache = false
    @AppStorage("int8GPU") private var int8GPU = false
    @AppStorage("economicalMemory") private var economicalMemory = false
    @AppStorage("qwenVisionBF16") private var qwenVisionBF16 = false
    var body: some View {
        Form {
            Section("Model Folders") {
                ForEach(Array(folders.enumerated()), id: \.element) { index, url in
                    HStack(alignment: .firstTextBaseline) {
                        Image(systemName: FileManager.default.fileExists(atPath: url.path) ? "folder.fill" : "externaldrive.badge.xmark")
                            .foregroundStyle(FileManager.default.fileExists(atPath: url.path) ? Color.accentColor : .orange)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(url.path).textSelection(.enabled).lineLimit(1).truncationMode(.middle)
                            if !FileManager.default.fileExists(atPath: url.path) {
                                Text("Disconnected").font(.caption).foregroundStyle(.orange)
                            } else if let s = summaries[url] {
                                Text(s.isEmpty ? "No model folders found here" : s).font(.caption)
                                    .foregroundStyle(s.isEmpty ? Color.orange : Color.secondary).lineLimit(2)
                            }
                        }
                        Spacer()
                        if index > 0 {
                            Button { move(url, to: index - 1) } label: { Image(systemName: "arrow.up") }
                                .buttonStyle(.borderless).help("Move up. The first folder takes priority if names match.")
                        }
                        Button(role: .destructive) {
                            folders.removeAll { $0 == url }
                            save()
                        } label: { Image(systemName: "minus.circle") }
                            .buttonStyle(.borderless).help("Remove this folder from the list and keep its files")
                    }
                }
                HStack(alignment: .firstTextBaseline) {
                    Image(systemName: "shippingbox.fill").foregroundStyle(Color.accentColor)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Built-in Model Folder")
                        Text(ServerController.ownModels.path).font(.caption).foregroundStyle(.secondary).textSelection(.enabled).lineLimit(1).truncationMode(.middle)
                    }
                    Spacer()
                    Button("Show in Finder") { NSWorkspace.shared.open(ServerController.ownModels) }
                }
                Button("Add Folder…") {
                    let panel = NSOpenPanel()
                    panel.canChooseDirectories = true
                    panel.canChooseFiles = false
                    panel.allowsMultipleSelection = true
                    panel.message = "Choose one or more model folders, such as a ComfyUI models folder on an external drive. The app scans subfolders automatically."
                    if panel.runModal() == .OK {
                        for picked in panel.urls {
                            let u = ServerController.resolveModelsFolder(picked)
                            if !folders.contains(where: { $0.standardizedFileURL == u.standardizedFileURL }) { folders.append(u) }
                        }
                        save()
                    }
                }
                Text("The app always checks its own folder. You can also add existing ComfyUI models folders. The app finds checkpoints, SDMLX packages, LoRAs, text encoders, VAEs and upscalers in subfolders. If names match, the first folder takes priority. Downloads go to the first folder. Existing files stay in place.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Images and Videos") {
                FolderRow(title: "Input Folder", key: "inputDir", current: ServerController.inputDir, changed: $changed)
                FolderRow(title: "Output Folder", key: "outputDir", current: ServerController.outputDir, changed: $changed)
                Toggle("Save prompts, workflows and other metadata in PNGs", isOn: $embedPNGMetadata)
                    .onChange(of: embedPNGMetadata) { UserDefaults.standard.synchronize() }
                Toggle("Save prompts and workflows in MP4 videos", isOn: $embedMP4Metadata)
                    .onChange(of: embedMP4Metadata) { UserDefaults.standard.synchronize() }
                Text("Applies to local exports and previews from the next job. Anyone with the file can read embedded prompts and workflows. Drag a saved file onto the canvas to reopen its workflow. Video Combine also requires save_metadata. Open tabs are saved separately.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            DataSettings()
            Section("Memory") {
                Picker("Memory Usage", selection: $economicalMemory) {
                    Text("Automatic").tag(false)
                    Text("Low Memory").tag(true)
                }
                .onChange(of: economicalMemory) { server.sendMemorySetting() }
                Text("Automatic uses available memory and frees it when needed. Low Memory unloads the text encoder before sampling to leave more room for other apps. A new prompt may take a few seconds longer to start. Applies to the next image.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Neural Engine") {
                Picker("Use Neural Engine", selection: $neuralEngine) {
                    Text("Automatic (on for M1–M4)").tag("auto")
                    Text("On").tag("on")
                    Text("Off").tag("off")
                }
                .onChange(of: neuralEngine) { changed = true }
                Text("Qwen Image 2.1, MOSS, Krea 2, FLUX.2 Klein and FLUX.3 Klein can use the Neural Engine alongside the GPU. Krea and FLUX require an M1–M4 Mac, Automatic memory usage and enough memory for the selected model. Automatic leaves the Neural Engine off on M5. Image details may vary.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("MOSS Image") {
                Toggle("Cache MOSS speed patches in memory", isOn: $mossSpeedCache)
                    .onChange(of: mossSpeedCache) { changed = true }
                Text("For BF16 and FP16 models on all supported Macs. The first run merges one supported patch in memory. The cache uses BF16 unless 8-bit inference is active. Changing the model, patch or strength clears it. Results can change.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("8-bit Inference (M5 or Later)") {
                Toggle("Run image and video models in 8-bit mode", isOn: $int8GPU)
                    .onChange(of: int8GPU) { changed = true }
                Text("Faster and more memory efficient on M5 and later. Fine details and small text may change. This has no effect on earlier Macs.")
                    .font(.caption).foregroundStyle(.secondary)
                Toggle("Read Qwen 2.1 reference images faster (BF16)", isOn: $qwenVisionBF16)
                    .onChange(of: qwenVisionBF16) { changed = true }
                Text("Use BF16 instead of FP32 for the text encoder. This saves about 3–4 seconds with large images (2048 px) and makes little difference at 1024 px. Results may change slightly.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Button("Apply and Restart Server") {
                    server.restart()
                    changed = false
                }
                .disabled(!changed)
            }
        }
        .formStyle(.grouped)
        .frame(width: 640, height: 610)
        .padding()
        .task(id: folders) { await summarize() }
    }

    private func save() {
        ServerController.modelFolders = folders
        changed = true
    }

    private func move(_ url: URL, to index: Int) {
        folders.removeAll { $0 == url }
        folders.insert(url, at: index)
        save()
    }

    /// what each folder holds (read in the background: external drives can be slow)
    private func summarize() async {
        for u in folders where summaries[u] == nil {
            let s = await Task.detached { ServerController.folderSummary(u) }.value
            summaries[u] = s
        }
    }
}

struct FolderRow: View {
    let title: String
    let key: String
    let current: URL
    @Binding var changed: Bool
    @State private var path = ""

    var body: some View {
        HStack {
            VStack(alignment: .leading) {
                Text(title)
                Text(path.isEmpty ? current.path : path).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            Button("Choose…") {
                let panel = NSOpenPanel()
                panel.canChooseDirectories = true
                panel.canChooseFiles = false
                panel.canCreateDirectories = true
                panel.directoryURL = current
                if panel.runModal() == .OK, let url = panel.url {
                    UserDefaults.standard.set(url.path, forKey: key)
                    path = url.path
                    changed = true
                }
            }
        }
    }
}

/// WKWebView with file uploads, downloads and external links handled like a browser.
struct WebView: NSViewRepresentable {
    let url: URL
    /// Workflow (file in the user's workflow list) to open on the very first start.
    let firstRunWorkflow: String?

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        let local = ["127.0.0.1", "localhost"].contains(url.host() ?? "")
        if local {
            config.userContentController.addScriptMessageHandler(BrowserFolderPicker(origin: url),
                contentWorld: .page, name: "comfyBrowserFolders")
        }
        // Local editor: browser storage only in memory (see WebSession); Comfy Cloud keeps its sign-in on disk.
        config.websiteDataStore = local ? WebSession.store : .default()
        // Open tabs and their unsaved state live in localStorage, which is not kept on disk. The editor extension
        // comfyswift/session_restore.js copies them to the server; put them back before the editor starts.
        config.userContentController.addUserScript(WKUserScript(source: """
        (() => {
          try {
            if (!['127.0.0.1', 'localhost'].includes(location.hostname)) return;
            if (Object.keys(localStorage).some(k => k.startsWith('Comfy.Workflow.LastOpenPaths'))) return;
            const x = new XMLHttpRequest();
            x.open('GET', '/api/userdata/comfyswift%2Fstorage.json', false);
            x.send();
            if (x.status !== 200) return;
            const data = JSON.parse(x.responseText);
            for (const [k, v] of Object.entries(data)) if (typeof v === 'string') localStorage.setItem(k, v);
          } catch (e) { console.log('comfyswift restore', e); }
        })();
        """, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        if WebSession.shouldShowFirstWorkflow, let wf = firstRunWorkflow?.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) {
            WebSession.firstWorkflowShown()
            // First start: show the ready-made SDXL workflow instead of the editor's built-in template
            let js = """
            (async () => {
              for (let i = 0; i < 100 && !(window.comfyAPI?.app?.app?.graph); i++) await new Promise(r => setTimeout(r, 200));
              await new Promise(r => setTimeout(r, 1500));
              try {
                const r = await fetch('/api/userdata/workflows%2F\(wf)');
                if (!r.ok) return;
                await window.comfyAPI.app.app.loadGraphData(await r.json(), true, true, 'SDXL Text to Image');
                document.querySelectorAll('.p-dialog-close-button').forEach(b => b.click());
              } catch (e) { console.log('comfyswift first run', e); }
            })();
            """
            config.userContentController.addUserScript(WKUserScript(source: js, injectionTime: .atDocumentEnd, forMainFrameOnly: true))
        }
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")
        let view = WKWebView(frame: .zero, configuration: config)
        context.coordinator.tabShortcuts = WorkflowTabShortcuts(view: view)
        view.uiDelegate = context.coordinator
        view.navigationDelegate = context.coordinator
        view.allowsBackForwardNavigationGestures = false
        if local {
            WebSession.localView = view
            context.coordinator.maskSliders.attach(to: view)
        }
        view.load(URLRequest(url: url))
        context.coordinator.current = url
        return view
    }

    func updateNSView(_ view: WKWebView, context: Context) {
        if context.coordinator.current != url {
            context.coordinator.current = url
            view.load(URLRequest(url: url))
        }
    }

    final class Coordinator: NSObject, WKUIDelegate, WKNavigationDelegate, WKDownloadDelegate {
        var current: URL?
        var tabShortcuts: WorkflowTabShortcuts?
        let maskSliders = MaskEditorSliders()

        func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
            maskSliders.clear()
        }

        func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
            maskSliders.clear()
        }

        // <input type=file>
        func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
            let panel = NSOpenPanel()
            panel.allowsMultipleSelection = parameters.allowsMultipleSelection
            panel.canChooseDirectories = parameters.allowsDirectories
            completionHandler(panel.runModal() == .OK ? panel.urls : nil)
        }

        // window.open / target=_blank: open in the default browser
        func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                     for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
            if let u = navigationAction.request.url { NSWorkspace.shared.open(u) }
            return nil
        }

        func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
            let a = NSAlert(); a.messageText = message; a.runModal(); completionHandler()
        }

        func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
            let a = NSAlert(); a.messageText = message; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel")
            completionHandler(a.runModal() == .alertFirstButtonReturn)
        }

        func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
            let a = NSAlert(); a.messageText = prompt
            let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 300, height: 24)); field.stringValue = defaultText ?? ""
            a.accessoryView = field; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel")
            completionHandler(a.runModal() == .alertFirstButtonReturn ? field.stringValue : nil)
        }

        // Downloads (e.g. "Export workflow", saving images)
        func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
                     preferences: WKWebpagePreferences, decisionHandler: @escaping (WKNavigationActionPolicy, WKWebpagePreferences) -> Void) {
            decisionHandler(navigationAction.shouldPerformDownload ? .download : .allow, preferences)
        }
        func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse,
                     decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
            decisionHandler(navigationResponse.canShowMIMEType ? .allow : .download)
        }
        func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) { download.delegate = self }
        func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) { download.delegate = self }
        func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String,
                      completionHandler: @escaping (URL?) -> Void) {
            let panel = NSSavePanel()
            panel.nameFieldStringValue = suggestedFilename
            completionHandler(panel.runModal() == .OK ? panel.url : nil)
        }
    }
}

extension Notification.Name {
    static let showSetupAssistant = Notification.Name("comfyswift.showSetupAssistant")
}
