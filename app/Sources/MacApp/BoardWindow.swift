import AppKit
import Combine
import MacProtocol
import WebKit

/// "Board and Transcript": what Mac draws and writes while it explains (left, a web view showing
/// `BoardPage`) and the conversation as it is spoken (right, native text).
///
/// An ordinary window. Nothing here exists until it first opens: the window, the web view and the
/// text view are built in `build()`. AppModel keeps the board and the transcript the whole time,
/// so the window only mirrors them: both panes are fed only while it is on screen, and read the
/// model again when it opens.
///
/// The page never sees a script built from data: everything goes in as `callAsyncJavaScript`
/// arguments, it can load nothing (CSP, a block-everything content rule, a store that keeps
/// nothing), and every navigation except our own first load is refused.
@MainActor
final class BoardWindow: NSObject, NSWindowDelegate, WKNavigationDelegate {
    static let transcriptWidth: CGFloat = 300

    private let model: AppModel
    private var window: NSWindow?
    private var web: WKWebView?
    private var transcript: TranscriptView?
    private var stateSub: AnyCancellable?
    private var mayLoad = false              // the navigation delegate lets one load through: ours
    private var pageReady = false
    private var pageRev: Int?                // the board revision the page shows (nil: it needs the whole board)
    private var pageCrashes = 0
    private var penOut = false               // the newest board event is `drawing`
    private var closedByHand = false         // the person closed it: it stays closed until they speak again
    /// MAC_E2E_BOARD=1 (scripts/e2e.sh): build the page at launch, never show the window, and log
    /// counts read back from the page after every change.
    private let offscreen = Paths.flag("MAC_E2E_BOARD")

    init(model: AppModel) {
        self.model = model
        super.init()
        model.onBoard = { [weak self] in self?.boardChanged($0) }
        model.onTranscript = { [weak self] in self?.transcriptChanged($0) }
        if offscreen { build() }
    }

    // MARK: opening and closing

    /// From the menu: open or bring forward, and take the keyboard.
    func show() {
        closedByHand = false
        build()
        guard let window else { return }
        let wasVisible = window.isVisible
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        if !wasVisible { opened() }
    }

    /// Mac is drawing: come up beside the person's work without taking the keyboard or
    /// activating the app. A window they closed or put in the Dock is left alone.
    private func openQuietly() {
        guard AppPrefs.openBoardWhenDrawing, !closedByHand, !offscreen else { return }
        build()
        guard let window, !window.isVisible, !window.isMiniaturized else { return }
        window.orderFrontRegardless()
        opened()
    }

    private func opened() {
        transcript?.reload(model.transcript)
        feedPage()            // what the app has kept, at once
        model.fetchBoard?()   // and the daemon's own answer, which replaces it if they differ
    }

    /// On screen (a closed or minimised window is not kept up to date), or the silent test.
    private var live: Bool { offscreen || window?.isVisible == true }

    func windowWillClose(_ note: Notification) { closedByHand = true }

    func windowDidDeminiaturize(_ note: Notification) { opened() }

    // MARK: following the model

    private func boardChanged(_ change: BoardChange) {
        switch change {
        case .reloaded:
            pageRev = nil
            feedPage()
        case .event(let event):
            if case .clear = event { closedByHand = false }
            penOut = event == .drawing
            // An emptied board is not worth opening a window for.
            if event == .drawing || !model.board.isEmpty { openQuietly() }
            feedPage(event)
        }
    }

    private func transcriptChanged(_ change: TranscriptChange) {
        if case .appended(let entry, _) = change, entry.role == .user { closedByHand = false }  // a new turn
        guard live else { return }
        switch change {
        case .appended(let entry, let dropped): transcript?.append(entry, dropped: dropped)
        case .replaced: transcript?.reload(model.transcript)
        }
    }

    /// Bring the page up to date: the one event when it is exactly one step behind (so the step
    /// draws itself on), otherwise the whole board at once, without animation.
    private func feedPage(_ event: BoardEvent? = nil) {
        guard pageReady, live else { return }
        let rev = model.board.rev
        if let event, let r = event.rev, r == rev, pageRev == r - 1 {
            call("return board.apply(event)", ["event": event.json])
            pageRev = r
            return
        }
        if pageRev != rev {
            call("return board.load(snapshot)", ["snapshot": model.board.json])
            pageRev = rev
        }
        // The pen, also when the page only became ready after `drawing` (the window was opening)
        // and Mac is still at it. The page puts the pen away by itself if nothing follows.
        if penOut, event == .drawing || [.thinking, .speaking].contains(model.state) {
            call("return board.apply(event)", ["event": BoardEvent.drawing.json])
        }
    }

    private func call(_ body: String, _ arguments: [String: Any]) {
        web?.callAsyncJavaScript(body, arguments: arguments, in: nil, in: .page) { [weak self] result in
            MainActor.assumeIsolated {
                guard let self else { return }
                if case .failure(let error) = result {
                    Log.warn("board page: \(error.localizedDescription)", "ui")
                    self.pageRev = nil   // the next change loads the whole board again
                } else if self.offscreen {
                    self.logCounts()
                }
            }
        }
    }

    private func logCounts() {
        web?.callAsyncJavaScript("return board.stats()", arguments: [:], in: nil, in: .page) { result in
            guard case .success(let value) = result, let s = value as? [String: Any] else { return }
            func n(_ key: String) -> Int { (s[key] as? NSNumber)?.intValue ?? -1 }
            Log.info("board rendered blocks=\(n("blocks")) elements=\(n("elements")) scripts=\(n("scripts")) "
                     + "foreign=\(n("foreign")) unsafe=\(n("unsafe"))", "ui")
        }
    }

    // MARK: building (once, when first needed)

    private func build() {
        guard window == nil else { return }
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        let web = BoardWebView(frame: .zero, configuration: config)
        web.navigationDelegate = self
        web.allowsLinkPreview = false
        web.isHidden = true   // until the page is in, so there is no white flash
        web.setAccessibilityLabel("Board")

        let transcript = TranscriptView()
        let rule = NSBox()   // a hairline between the panes (a plain fill: a separator box insists on its own height)
        rule.boxType = .custom
        rule.titlePosition = .noTitle
        rule.borderWidth = 0
        rule.fillColor = .separatorColor
        let content = NSView()
        for v in [web, rule, transcript] as [NSView] {
            v.translatesAutoresizingMaskIntoConstraints = false
            content.addSubview(v)
        }
        NSLayoutConstraint.activate([
            web.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            web.topAnchor.constraint(equalTo: content.topAnchor),
            web.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            web.trailingAnchor.constraint(equalTo: rule.leadingAnchor),
            rule.widthAnchor.constraint(equalToConstant: 1),
            rule.topAnchor.constraint(equalTo: content.topAnchor),
            rule.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            rule.trailingAnchor.constraint(equalTo: transcript.leadingAnchor),
            transcript.widthAnchor.constraint(equalToConstant: Self.transcriptWidth),
            transcript.topAnchor.constraint(equalTo: content.topAnchor),
            transcript.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            transcript.trailingAnchor.constraint(equalTo: content.trailingAnchor),
        ])

        let w = BoardNSWindow(contentRect: NSRect(x: 0, y: 0, width: 980, height: 640),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: true)
        w.title = "Board and Transcript"
        w.contentView = content
        w.contentMinSize = NSSize(width: 760, height: 480)
        w.tabbingMode = .disallowed
        w.isReleasedWhenClosed = false
        w.initialFirstResponder = transcript.textView
        w.delegate = self
        // The first time: at the right edge of the screen being worked on, beside the work.
        // After that: where it was left.
        if let area = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame {
            w.setFrameOrigin(NSPoint(x: area.maxX - w.frame.width - 16, y: area.midY - w.frame.height / 2))
        }
        if !offscreen { w.setFrameAutosaveName("BoardWindow") }   // also restores the remembered frame

        self.window = w
        self.web = web
        self.transcript = transcript
        stateSub = model.$state.sink { [weak transcript] in transcript?.stateChanged($0) }

        // Belt and braces under the page's own CSP: a content rule that blocks every load.
        // The page is loaded once the rule is in place.
        let blockAll = #"[{"trigger": {"url-filter": ".*"}, "action": {"type": "block"}}]"#
        WKContentRuleListStore.default().compileContentRuleList(forIdentifier: "board-no-network",
                                                                encodedContentRuleList: blockAll) { [weak self] list, error in
            MainActor.assumeIsolated {
                if let list {
                    web.configuration.userContentController.add(list)
                } else {
                    Log.warn("board: the block-everything rule did not compile (\(error?.localizedDescription ?? "?")); the page's own policy still applies", "ui")
                }
                self?.loadPage()
            }
        }
    }

    private func loadPage() {
        pageReady = false
        pageRev = nil
        mayLoad = true
        web?.loadHTMLString(BoardPage.html(), baseURL: nil)
    }

    // MARK: WKNavigationDelegate

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        let ours = mayLoad && action.targetFrame?.isMainFrame == true && action.request.url?.absoluteString == "about:blank"
        mayLoad = false
        decisionHandler(ours ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        pageReady = true
        webView.isHidden = false
        feedPage()
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        Log.warn("board page did not load: \(error.localizedDescription)", "ui")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        pageCrashes += 1
        Log.warn("board page: its web process ended (\(pageCrashes))", "ui")
        pageReady = false
        if pageCrashes <= 3 { loadPage() }   // not in a loop if it keeps dying
    }
}

/// The page offers nothing to go back to or reload.
private final class BoardWebView: WKWebView {
    override func willOpenMenu(_ menu: NSMenu, with event: NSEvent) {
        let hidden: Set<String> = ["WKMenuItemIdentifierReload", "WKMenuItemIdentifierGoBack", "WKMenuItemIdentifierGoForward"]
        menu.items.removeAll { hidden.contains($0.identifier?.rawValue ?? "") }
    }
}

/// The app has no main menu (it lives in the menu bar), so the window's usual keys are handled here.
private final class BoardNSWindow: NSWindow {
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if super.performKeyEquivalent(with: event) { return true }
        let key = event.charactersIgnoringModifiers?.lowercased() ?? ""
        switch (event.modifierFlags.intersection([.command, .control, .option, .shift]), key) {
        case (.command, "w"): performClose(nil)
        case (.command, "m"): performMiniaturize(nil)
        case ([.command, .control], "f"): toggleFullScreen(nil)
        case (.command, "c"): return NSApp.sendAction(#selector(NSText.copy(_:)), to: nil, from: self)
        case (.command, "a"): return NSApp.sendAction(#selector(NSResponder.selectAll(_:)), to: nil, from: self)
        default: return false
        }
        return true
    }
}

/// The transcript column: one read-only text view that is appended to in place, so a new sentence
/// costs one small edit however long the conversation is. What you said is in the secondary
/// colour, what Mac says in the primary one, and the sentence being spoken is heavier.
@MainActor
final class TranscriptView: NSView {
    let textView = NSTextView(usingTextLayoutManager: false)
    private let scroll = NSScrollView()
    private let empty = NSTextField(wrappingLabelWithString: "What you and Mac say shows up here.")
    /// Each entry's piece of the text, oldest first: who said it and its length in UTF-16 units,
    /// counting what stands before it (a "You" or "Mac" line, or the gap to the entry before).
    private var pieces: [(role: TranscriptEntry.Role, length: Int)] = []
    private var last: TranscriptEntry?
    private var speaking: NSRange?        // the sentence in the heavier face
    private var state = AgentState.unknown
    private var follow = true             // at the end, so new lines scroll into view
    private var clipSize = NSSize.zero    // to tell a resize from a scroll

    private static let body = NSFont.preferredFont(forTextStyle: .body)
    private static let heavy = NSFont.preferredFont(forTextStyle: .headline)
    private static let small = NSFont.systemFont(ofSize: NSFont.preferredFont(forTextStyle: .subheadline).pointSize, weight: .semibold)
    private static let para: NSParagraphStyle = {
        let p = NSMutableParagraphStyle()
        p.lineSpacing = 2
        p.paragraphSpacing = 6
        return p
    }()
    private static let captionPara: NSParagraphStyle = {
        let p = NSMutableParagraphStyle()
        p.paragraphSpacingBefore = 10
        p.paragraphSpacing = 2
        return p
    }()

    init() {
        super.init(frame: .zero)
        textView.isEditable = false
        textView.isSelectable = true
        textView.drawsBackground = false
        textView.textContainerInset = NSSize(width: 12, height: 10)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainer?.widthTracksTextView = true
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        textView.setAccessibilityLabel("Transcript")

        scroll.documentView = textView
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        scroll.contentView.postsBoundsChangedNotifications = true   // a scroll
        scroll.contentView.postsFrameChangedNotifications = true    // a resize
        for name in [NSView.boundsDidChangeNotification, NSView.frameDidChangeNotification] {
            NotificationCenter.default.addObserver(self, selector: #selector(scrolled), name: name, object: scroll.contentView)
        }

        empty.alignment = .center
        empty.font = Self.body
        empty.textColor = .secondaryLabelColor

        for v in [scroll, empty] as [NSView] {
            v.translatesAutoresizingMaskIntoConstraints = false
            addSubview(v)
        }
        NSLayoutConstraint.activate([
            scroll.leadingAnchor.constraint(equalTo: leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: trailingAnchor),
            scroll.topAnchor.constraint(equalTo: topAnchor),
            scroll.bottomAnchor.constraint(equalTo: bottomAnchor),
            empty.centerYAnchor.constraint(equalTo: centerYAnchor),
            empty.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 24),
            empty.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -24),
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    /// The whole transcript again: when the window opens, and when lines were taken away.
    func reload(_ entries: [TranscriptEntry]) {
        guard let storage = textView.textStorage else { return }
        storage.beginEditing()
        storage.setAttributedString(NSAttributedString())
        pieces = []
        last = nil
        speaking = nil
        for e in entries { add(e, to: storage) }
        if let e = entries.last, e.role == .mac, [.speaking, .confirming].contains(state) { emphasise(e, in: storage) }
        storage.endEditing()
        empty.isHidden = !pieces.isEmpty
        follow = true
        scrollToEnd()
    }

    /// One more entry, after the `dropped` oldest ones have gone to make room.
    func append(_ entry: TranscriptEntry, dropped: Int) {
        guard let storage = textView.textStorage else { return }
        emphasise(nil, in: storage)
        if dropped > 0 { drop(dropped, from: storage) }
        add(entry, to: storage)
        // A line said mid-turn is the one being spoken; a line said out of the blue is not held.
        if entry.role == .mac, [.thinking, .speaking, .confirming, .error].contains(state) { emphasise(entry, in: storage) }
        empty.isHidden = true
        if follow { scrollToEnd() }
    }

    /// The agent's state: once Mac is no longer speaking, no sentence is "the one being spoken".
    func stateChanged(_ s: AgentState) {
        state = s
        if ![.speaking, .confirming, .error].contains(s), let storage = textView.textStorage { emphasise(nil, in: storage) }
    }

    // MARK: text

    private static func caption(_ role: TranscriptEntry.Role) -> NSAttributedString {
        // A small line naming the speaker (also what VoiceOver reads before the words).
        NSAttributedString(string: role == .user ? "You\n" : "Mac\n",
                           attributes: [.font: small, .foregroundColor: NSColor.secondaryLabelColor, .paragraphStyle: captionPara])
    }

    private func add(_ entry: TranscriptEntry, to storage: NSTextStorage) {
        let before = storage.length
        let colour: NSColor = entry.role == .user ? .secondaryLabelColor : .labelColor
        let body: [NSAttributedString.Key: Any] = [.font: Self.body, .foregroundColor: colour, .paragraphStyle: Self.para]
        if last?.role != entry.role {   // a new speaker
            if before > 0 { storage.append(NSAttributedString(string: "\n", attributes: body)) }
            storage.append(Self.caption(entry.role))
        } else if entry.turn != nil, entry.turn == last?.turn {
            storage.append(NSAttributedString(string: " ", attributes: body))    // the same answer goes on
        } else {
            storage.append(NSAttributedString(string: "\n", attributes: body))
        }
        storage.append(NSAttributedString(string: entry.text, attributes: body))
        pieces.append((entry.role, storage.length - before))
        last = entry
    }

    /// Take the oldest `n` entries off the top. What is left starts with its speaker's name,
    /// whether or not its first entry had one.
    private func drop(_ n: Int, from storage: NSTextStorage) {
        let n = min(n, pieces.count)
        guard n > 0 else { return }
        let cut = pieces[..<n].reduce(0) { $0 + $1.length }
        let named = n < pieces.count && pieces[n].role != pieces[n - 1].role
        pieces.removeFirst(n)
        let before = follow ? 0 : textHeight   // measuring lays the whole text out: only when it matters
        storage.beginEditing()
        storage.deleteCharacters(in: NSRange(location: 0, length: min(cut, storage.length)))
        if pieces.isEmpty {
            last = nil
        } else if storage.length > 0 {
            // The piece now on top starts with one character of gap: gone, and its name instead if it had none.
            let name = named ? NSAttributedString() : Self.caption(pieces[0].role)
            storage.replaceCharacters(in: NSRange(location: 0, length: 1), with: name)
            pieces[0].length += name.length - 1
        }
        storage.endEditing()
        if !follow {   // reading further up: the lines must not jump as the oldest ones go
            let clip = scroll.contentView
            clip.scroll(to: NSPoint(x: 0, y: max(0, clip.bounds.minY - (before - textHeight))))
            scroll.reflectScrolledClipView(clip)
        }
    }

    /// Put `entry`, the newest one, in the heavier face (nil: nothing is being spoken).
    private func emphasise(_ entry: TranscriptEntry?, in storage: NSTextStorage) {
        if let old = speaking, NSMaxRange(old) <= storage.length { storage.addAttribute(.font, value: Self.body, range: old) }
        speaking = entry.map {
            let n = min(($0.text as NSString).length, storage.length)
            return NSRange(location: storage.length - n, length: n)
        }
        if let speaking { storage.addAttribute(.font, value: Self.heavy, range: speaking) }
    }

    // MARK: scrolling

    private var textHeight: CGFloat {
        guard let layout = textView.layoutManager, let container = textView.textContainer else { return 0 }
        layout.ensureLayout(for: container)
        return layout.usedRect(for: container).height
    }

    private func scrollToEnd() { textView.scrollRangeToVisible(NSRange(location: textView.textStorage?.length ?? 0, length: 0)) }

    /// The person scrolled (or we did): keep following only while the end is in view.
    /// A resize is not a scroll: it keeps what it had.
    @objc private func scrolled() {
        let clip = scroll.contentView.bounds
        if clip.size != clipSize {
            clipSize = clip.size
            if follow { scrollToEnd() }
        } else {
            follow = clip.maxY >= textView.frame.height - 20
        }
    }
}
