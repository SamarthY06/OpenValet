import AppKit
import Foundation
import MacProtocol
import ServiceManagement
import SwiftUI

enum AgentState: String {
    case idle, listening, thinking, speaking, confirming, followup, error
    case off      // daemon switched off ("Turn Off")
    case unknown  // daemon not connected

    /// The `state` field of a daemon event (any letter case; anything else is `.unknown`).
    init(daemon: String?) { self = AgentState(rawValue: (daemon ?? "").lowercased()) ?? .unknown }

    /// Short status line (menu header, HUD caption). See docs/DESIGN.md "State vocabulary".
    var label: String {
        switch self {
        case .idle: return "Listening for “Hey Mac”"
        case .listening: return "Listening…"
        case .thinking: return "Thinking…"
        case .speaking: return "Speaking"
        case .confirming: return "Yes or no?"
        case .followup: return "Go on, I’m listening"
        case .error: return "Something went wrong"
        case .off: return "Mac is off"
        case .unknown: return "Mac is starting…"
        }
    }

    /// One SF Symbol per state (template-rendered in the menu bar, tinted in the HUD).
    var glyph: String {
        switch self {
        case .idle: return "waveform.circle"
        case .listening, .followup: return "waveform"
        case .thinking: return "ellipsis.circle"
        case .speaking: return "speaker.wave.2.fill"
        case .confirming: return "questionmark.circle"
        case .error: return "exclamationmark.triangle"
        case .off: return "power"
        case .unknown: return "waveform.badge.exclamationmark"
        }
    }

    /// Ongoing activity → continuous motion (listening ripple, thinking pulse, speaking waves).
    var isActive: Bool { [.listening, .followup, .thinking, .speaking].contains(self) }

    /// A turn is in progress (the HUD should stay up).
    var inTurn: Bool { [.listening, .thinking, .speaking, .confirming, .followup, .error].contains(self) }
}

/// A phone (LiveKit) session, ARCHITECTURE §10 / review N7.
struct RemoteSession: Equatable {
    var active = false     // a room exists (link minted) until "End Phone Session" / auto-leave
    var present = false    // the phone actually joined
    var verified = false   // the caller said the PIN
    var pin = ""           // 4 digits the caller must say first (shown while !verified)

    /// Banner text (HUD + menu).
    var banner: String {
        if !present { return "Phone link ready, waiting for your phone" }
        if !verified, !pin.isEmpty { return "Phone connected · PIN \(pin)" }
        return "Phone connected"
    }
}

/// One line of the transcript column: what the person said, or one thing Mac said aloud.
/// Lives in memory only: never logged, never written to disk.
struct TranscriptEntry {
    enum Role { case user, mac }
    var role: Role
    var text: String
    var turn: Int?   // Mac's sentences of one turn read as one paragraph (nil: a line on its own)
}

enum TranscriptChange {
    case appended(TranscriptEntry, dropped: Int)   // `dropped`: how many of the oldest went to make room
    case replaced                                  // read `AppModel.transcript` again
}

enum BoardChange {
    case event(BoardEvent)   // applied to `AppModel.board` (or `drawing`, which changes nothing yet)
    case reloaded            // replaced by a `board_get` snapshot
}

enum ClaudeStage: Int { case install, signIn, connected }
enum ChromeStage: Int { case install, connect, connected }

/// UI state, fed by control.sock events. Main-actor only.
/// Protocol schema: daemon/src/macd/control.py docstring + orchestrator.publish calls.
@MainActor
final class AppModel: ObservableObject {
    @Published var state: AgentState = .unknown
    @Published var muted = false
    /// The single source of truth for "off" (simplicity #33): set from the daemon's state
    /// event when connected, locally (AppDelegate.setPower) when not.
    @Published var off = false
    @Published var connected = false
    @Published var userText = ""
    @Published var assistantText = ""
    @Published var activity = ""
    @Published var errorText = ""
    @Published var errorKind = ""   // auth | rate_limit | network | cli_missing | timeout | internal | model
    @Published var userFromPhone = false   // the current user line came from the phone (N7 mirror)
    @Published var lastTranscript = ""
    @Published var lastReply = ""
    @Published var inputDevice = "none yet"
    @Published var aec = false
    @Published var audioWarning: String?
    @Published var daemonStatus = ""
    @Published var remote = RemoteSession()
    // From the daemon's `status` reply (AppDelegate polls; UX#8/#9/#11):
    @Published var brainAuth = ""            // "ok" | "signed_out" | "missing" | "api_key" | "" unknown
    @Published var chromePaired: Bool?       // Claude in Chrome connected (nil = unknown)
    @Published var voiceUnavailable: String? // reason when speech models are missing/failed, else nil
    @Published var inputSwitchedNote: String?  // one-time line when the mic was switched (N5/UX#11)
    @Published var voiceReason = ""            // `voice_reason` from every state event, shown whenever non-empty
                                               // (e.g. "Phone session: local mic paused" while a phone is present)
    @Published var onboardingVisible = false   // AppDelegate polls status faster while true
    @Published var voiceEngine = ""            // "kokoro" or "clone:<sample>" (from status.voice_engine)
    @Published var statusItemHidden = false    // menu bar icon hidden by the notch / overflow (AppDelegate sets)
    @Published var connect = ConnectCheck()    // Claude Code + Chrome connection state (ConnectCheck.swift)
    @Published var screenLocked = false        // set by AppDelegate from com.apple.screenIsLocked/Unlocked
    static let screenLockedLine = "Screen locked: voice, Chrome and Mail/Calendar still work. Clicking in apps resumes when you unlock."
    var guided: GuidedActions?                 // "Install…/Sign in…/Connect Chrome…" buttons (set by AppDelegate)

    // The board and the transcript, kept from events so nothing is lost while their window is
    // closed. Deliberately not @Published: the HUD and Settings observe this object and must not
    // be invalidated once per sentence. BoardWindow follows the two callbacks instead.
    private(set) var board = BoardState()
    private(set) var transcript: [TranscriptEntry] = []
    static let transcriptCap = 400
    static let transcriptTrim = 50             // at the cap the oldest go a batch at a time, not one per sentence
    var onBoard: ((BoardChange) -> Void)?
    var onTranscript: ((TranscriptChange) -> Void)?
    var fetchBoard: (() -> Void)?              // sends `board_get` (AppDelegate); the reply comes to `loadBoard`
    private var replyDraft = ""                // the assistant `transcript` text so far, for `lastReply`
    private var replySource = ReplySource()    // `spoken`, or `transcript` with a daemon from before it

    var onStateChange: ((AgentState) -> Void)?
    /// While an "off" command is queued for a disconnected daemon, state events must not flip
    /// `off` back (AppDelegate sets this).
    var holdOff = false

    /// Claude stage from `connect` (ConnectCheck.swift), with `status.brain` as the fallback.
    var claudeStage: ClaudeStage? {
        let c = connect.claude
        if c.installed == false { return .install }
        if c.signedIn == true { return .connected }
        if c.signedIn == false || c.installed == true { return .signIn }
        switch brainAuth {
        case "ok", "api_key": return .connected
        case "signed_out": return .signIn
        case "missing": return .install
        default: return nil
        }
    }

    var claudeUsesApiKey: Bool { connect.claude.authMethod == "api_key" || (connect.claude.authMethod.isEmpty && brainAuth == "api_key") }

    var chromeStage: ChromeStage? {
        let ch = connect.chrome
        if ch.extensionInstalled == false { return .install }
        if ch.connected == true { return .connected }
        if ch.connected == false || ch.extensionInstalled == true { return .connect }
        if let p = chromePaired { return p ? .connected : .connect }
        return nil
    }

    /// B2's shape: `status.voice_engine` is "kokoro" | "clone" and `status.clone_sample` is the
    /// sample's full path (or null); command replies also carry `voice_engine: {engine, sample}`.
    func setVoiceEngine(_ v: Any?, sample: Any? = nil) {
        var engine = ""
        var name = ""
        if let d = v as? [String: Any] {
            engine = (d["engine"] as? String ?? "").lowercased()
            name = d["sample"] as? String ?? ""
        } else if let s = v as? String {
            let parts = s.split(separator: ":", maxSplits: 1).map(String.init)
            engine = (parts.first ?? "").lowercased()
            if parts.count > 1 { name = parts[1] }
        }
        if let p = sample as? String, !p.isEmpty { name = (p as NSString).lastPathComponent }
        guard !engine.isEmpty else { return }
        voiceEngine = engine == "clone" || engine == "cloned" ? "clone:\(name)" : engine
    }

    /// "Default (Kokoro)" / "Cloned from recorded-2026-11-07.wav".
    var voiceEngineLabel: String {
        if voiceEngine.hasPrefix("clone") {
            let sample = voiceEngine.split(separator: ":", maxSplits: 1).dropFirst().first.map(String.init) ?? ""
            return sample.isEmpty ? "Cloned voice" : "Cloned from \(sample)"
        }
        return voiceEngine.isEmpty || voiceEngine == "kokoro" ? "Default (Kokoro)" : "Default (\(voiceEngine))"
    }

    // MARK: derived copy

    /// The symbol that represents the current situation, mute/off taking precedence.
    var glyph: String {
        if off { return AgentState.off.glyph }
        if muted { return "mic.slash" }
        if remote.active { return state.inTurn ? state.glyph : "iphone.radiowaves.left.and.right" }
        if voiceUnavailable != nil { return "waveform.badge.exclamationmark" }
        return state.glyph
    }

    /// While a phone is present the daemon sends `voice_reason` on every state event (B2);
    /// fallback copy if it is empty.
    var phoneSessionLine: String {
        voiceReason.isEmpty ? "Phone session: local mic paused" : voiceReason
    }

    /// One-line status for the menu header and HUD caption.
    var statusLine: String {
        if off { return AgentState.off.label }
        if muted { return "Muted. Mac can’t hear you" }
        if let why = voiceUnavailable {
            return why.isEmpty ? "Can’t hear or speak: speech models missing" : "Voice unavailable: \(why)"
        }
        if remote.active, !state.inTurn { return phoneSessionLine }
        if !voiceReason.isEmpty { return voiceReason }
        return state.label
    }

    /// Secondary status line under the header (only when something needs attention).
    var statusDetail: String? {
        if off { return "Choose Turn On to start listening again." }
        if muted { return "Choose Mute again to resume." }
        if !connected {
            // Supervisor labels say "daemon"; people see "Mac's engine".
            return daemonStatus.isEmpty ? "Mac is starting…" : daemonStatus.replacingOccurrences(of: "daemon", with: "engine", options: .caseInsensitive)
        }
        if remote.active { return state.inTurn ? phoneSessionLine : "Choose End Phone Session to resume." }
        if voiceUnavailable != nil { return "Re-run install.sh (it downloads the speech models)." }
        if brainAuth == "signed_out" { return "Not signed in to Claude. Choose Sign in to Claude…" }
        if brainAuth == "missing" { return "Claude Code isn’t installed. Choose Install Claude Code…" }
        if screenLocked { return Self.screenLockedLine }
        if let w = audioWarning, !w.isEmpty { return w }
        if state == .error, !errorText.isEmpty { return errorText }
        return nil
    }

    /// What the person can do about the current error, keyed on the daemon's `kind`
    /// (brain/errors.py; UX#4, decision 14).
    var errorAdvice: String {
        switch errorKind {
        case "auth":
            return brainAuth == "api_key"
                ? "Add your API key, then choose Troubleshoot ▸ Restart Engine:"
                : "Open Terminal and sign in, then ask again:"
        case "rate_limit":
            if Self.resetTime(in: errorText) != nil {
                return "Wait until then, or switch to an API key in the settings file."
            }
            return "Wait a while, or switch to an API key in the settings file."
        case "network": return "Check your internet connection and try again."
        case "cli_missing": return "Install Claude Code (claude.com/claude-code), then Troubleshoot ▸ Restart Engine."
        case "timeout": return "Try a smaller request."
        case "model": return "Pick another model, or the default, in Settings."
        default: return "Try again. If it keeps happening, choose Open Logs."
        }
    }

    /// A command to show (monospaced) under the advice, when there is one.
    var errorCommand: String? {
        guard errorKind == "auth" else { return nil }
        return brainAuth == "api_key" ? "macctl secret set ANTHROPIC_API_KEY" : "claude"
    }

    /// "Try again at 3 PM." → "3 PM" (the daemon already formatted the reset time).
    private static func resetTime(in text: String) -> String? {
        let re = try! NSRegularExpression(pattern: #"\bat ([0-9]{1,2}(?::[0-9]{2})? ?(?:AM|PM|am|pm))"#)
        guard let m = re.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
              let r = Range(m.range(at: 1), in: text) else { return nil }
        return String(text[r])
    }

    // MARK: updates

    func setConnected(_ c: Bool) {
        connected = c
        replySource = ReplySource()   // the next daemon may be an older or a newer one
        if !c { setState(.unknown) }
    }

    func setState(_ s: AgentState) {
        if s != .unknown, !holdOff { off = (s == .off) }
        guard s != state else { return }
        let prev = state
        state = s
        Log.info("state \(prev.rawValue) → \(s.rawValue)", "ui")
        if s == .listening && (prev == .idle || prev == .followup || prev == .unknown) {
            clearExchange()
        }
        if s == .idle || s == .followup { activity = "" }
        onStateChange?(s)
    }

    func clearExchange() {
        userText = ""; assistantText = ""; replyDraft = ""; activity = ""; errorText = ""; errorKind = ""
    }

    func setMuted(_ m: Bool) {
        guard m != muted else { return }
        muted = m
        if !m { clearExchange() }  // UX#20: no stale transcript after unmute
    }

    func handle(event e: [String: Any]) {
        guard let kind = e["event"] as? String else { return }
        switch kind {
        case "state":
            if let m = e["muted"] as? Bool { setMuted(m) }
            if let v = e["voice"] as? Bool {
                let why = (e["voice_reason"] as? String) ?? ""
                voiceUnavailable = v ? nil : (why.isEmpty ? "speech models missing" : UX.noDash(why))
                voiceReason = v ? UX.noDash(why) : ""   // a real voice problem takes precedence (shown above)
            }
            setState(AgentState(daemon: e["state"] as? String))
        case "transcript":
            let text = e["text"] as? String ?? ""
            let role = (e["role"] as? String ?? "user").lowercased()
            let isDelta = (e["delta"] as? Bool) == true
            if role == "user" {
                userText = isDelta ? userText + text : text
                userFromPhone = (e["remote"] as? Bool) == true
                if (e["final"] as? Bool) ?? true {
                    lastTranscript = userText
                    if !userText.isEmpty { appendTranscript(TranscriptEntry(role: .user, text: userText)) }
                }
                assistantText = ""
                replyDraft = ""
                replySource.userSpoke()
            } else {
                // Published when a sentence is queued, ahead of the voice: it feeds the menu's
                // "last exchange". What is on screen follows `spoken`, except with a daemon from
                // before `spoken`, where this is all there is.
                replyDraft = isDelta ? replyDraft + text : text
                if !replyDraft.isEmpty { lastReply = replyDraft }
                if replySource.transcript(text) {
                    assistantText = replyDraft
                    appendTranscript(TranscriptEntry(role: .mac, text: text, turn: e["turn_id"] as? Int))
                }
            }
            Log.info("transcript[\(role)] \(text.count) chars", "ui")
        case "spoken":
            guard let s = SpokenEvent(json: e) else { break }
            retractTranscript(replySource.spokenLine())
            // Turn 0 is a system line ("Stopped.", "Phone connected."): it belongs to no turn, so it
            // goes in the transcript but is never the HUD's line, where it would outlive its moment.
            let system = s.turnID == 0
            if !system { assistantText = s.text }
            appendTranscript(TranscriptEntry(role: .mac, text: s.text, turn: system ? nil : s.turnID))
            Log.info("spoken \(s.text.count) chars", "ui")
        case "board":
            guard let ev = BoardEvent(json: e) else {
                Log.warn("board: an event could not be read, asking for the board", "ui")
                fetchBoard?()
                break
            }
            Log.info("board[\(ev.op)] \(ev.byteCount) bytes", "ui")
            if ev == .drawing {   // the pen: nothing on the board changes yet
                onBoard?(.event(ev))
                break
            }
            switch board.apply(ev) {
            case .applied: onBoard?(.event(ev))
            case .ignored: break
            case .refetch: fetchBoard?()
            }
        case "activity":
            let k = e["kind"] as? String ?? ""
            if k == "remote" {
                applyRemote(e)
            } else if k == "voice_reset" {
                setVoiceEngine("kokoro")   // spoken "use your default voice"
            } else if let t = e["text"] as? String, !t.isEmpty {
                if k == "reset" { clearTranscript() }  // a new conversation (the daemon clears the board itself)
                activity = t  // tool_start narration etc. (UX#6: keep fresh on every tool)
            } else if k == "tool_start", let tool = e["tool"] as? String {
                activity = tool
            }
        case "remote":
            applyRemote(e)
        case "error":
            errorKind = e["kind"] as? String ?? ""
            errorText = UX.noDash(e["message"] as? String ?? "Unknown error")
        default:
            break  // metrics etc.
        }
    }

    /// The reply to `board_get`: what is on the board now, whatever this app had before.
    func loadBoard(_ data: [String: Any]) {
        replySource.daemonHasBoard()
        guard let snapshot = BoardSnapshot(json: data) else { return }
        let next = BoardState(snapshot)
        guard next != board else { return }
        board = next
        Log.info("board loaded rev \(next.rev), \(next.blocks.count) blocks", "ui")
        onBoard?(.reloaded)
    }

    private func appendTranscript(_ entry: TranscriptEntry) {
        let dropped = transcript.count >= Self.transcriptCap ? Self.transcriptTrim : 0
        transcript.removeFirst(dropped)
        transcript.append(entry)
        onTranscript?(.appended(entry, dropped: dropped))
    }

    /// Take back the newest `n` of Mac's lines (see `ReplySource`).
    private func retractTranscript(_ n: Int) {
        let kept = transcript.count
        for _ in 0..<n where transcript.last?.role == .mac { transcript.removeLast() }
        if transcript.count != kept { onTranscript?(.replaced) }
    }

    private func clearTranscript() {
        guard !transcript.isEmpty else { return }
        transcript = []
        onTranscript?(.replaced)
    }

    /// `{"event":"remote","active","present","verified","pin","identity"}` (B2; also fed from the
    /// `status.remote` poll by AppDelegate), or the older activity of kind "remote" with `present`.
    private func applyRemote(_ e: [String: Any]) {
        var r = remote
        if let p = e["present"] as? Bool { r.present = p }
        if let a = e["active"] as? Bool { r.active = a } else if let p = e["present"] as? Bool { r.active = p }
        if let v = e["verified"] as? Bool { r.verified = v }
        if let p = e["pin"] { r.pin = "\(p)" }
        if !r.active { r = RemoteSession() }
        if r != remote { remote = r; Log.info("remote active=\(r.active) present=\(r.present) verified=\(r.verified)", "ui") }
    }

}

/// Shared helpers for motion, text and small system toggles.
enum UX {
    /// System “Reduce Motion” (Accessibility › Display). Continuous effects become static glyphs.
    @MainActor static var reduceMotion: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

    /// House style: no dashes in UI copy. Daemon strings pass through here before display.
    static func noDash(_ s: String) -> String {
        // Dashes as escapes so a text-level "remove all dashes" pass can't blank these patterns.
        let em = "\u{2014}", en = "\u{2013}"
        return s.replacingOccurrences(of: " \(em) ", with: ", ").replacingOccurrences(of: em, with: ", ")
                .replacingOccurrences(of: " \(en) ", with: ", ")
    }

    static func truncate(_ s: String, _ n: Int) -> String {
        let t = s.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "\n", with: " ")
        return t.count <= n ? t : String(t.prefix(n - 1)).trimmingCharacters(in: .whitespaces) + "…"
    }

    @MainActor static var launchAtLogin: Bool { SMAppService.mainApp.status == .enabled }

    /// Registers/unregisters the login item; returns an error message for the UI on failure.
    @MainActor static func setLaunchAtLogin(_ on: Bool) -> String? {
        do {
            if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
            return nil
        } catch {
            Log.error("launch at login: \(error)", "ui")
            return "Couldn’t change Launch at Login: \(error.localizedDescription) You can also add Mac under System Settings › General › Login Items."
        }
    }
}
