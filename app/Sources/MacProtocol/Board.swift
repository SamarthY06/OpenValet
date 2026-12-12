// The board and "what Mac says" on control.sock: decoding and the board's state.
//
//   {"event":"spoken","text":str,"kind":str,"turn_id":int}
//   {"event":"board","op":"drawing"}
//   {"event":"board","op":"add","rev":int,"block":BLOCK}
//   {"event":"board","op":"layer","rev":int,"id":str,"svg":str}
//   {"event":"board","op":"erase","rev":int,"id":str}
//   {"event":"board","op":"clear","rev":int}
//   {"event":"board","op":"title","rev":int,"title":str}
//   command {"cmd":"board_get"} -> data {"rev":int,"title":str,"blocks":[BLOCK]}
//
//   BLOCK = {"id":str,"kind":"figure","layers":[str]}     each layer: inner SVG markup
//         | {"id":str,"kind":"text","lines":[{"style":str,"text":str}]}
//
// Everything here takes an already parsed JSON object and is pure. Unknown fields are ignored;
// anything malformed or larger than `BoardLimits` decodes to nil and is dropped by the caller.
// Layer markup is only measured here: the board page is what parses and filters it.
import Foundation

/// Upper bounds on what the app accepts. Each must stay at least as wide as the daemon's own
/// limit (macd/board.py), or a board the daemon allows would be dropped here.
public enum BoardLimits {
    public static let blocks = 80
    public static let layers = 24             // per figure
    public static let layerBytes = 32 * 1024
    public static let lines = 24              // per text block
    public static let lineChars = 1200
    public static let titleChars = 160
    public static let idChars = 16
    public static let spokenChars = 4000
}

/// A line Mac has just started to say (system lines included).
public struct SpokenEvent: Equatable, Sendable {
    public var text: String
    public var kind: String
    public var turnID: Int?

    public init?(json: [String: Any]) {
        guard let t = json["text"] as? String,
              !t.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        text = String(t.prefix(BoardLimits.spokenChars))
        kind = json["kind"] as? String ?? ""
        turnID = jsonInt(json["turn_id"])
    }
}

/// Which event says what Mac is saying, for one connection to the daemon.
///
/// A daemon with a board sends `spoken` as each line starts to play, and that is the only source.
/// One from before `spoken` sends only the assistant `transcript`, a sentence at a time as it is
/// queued, so that is used until the daemon shows it is the newer kind: it answers `board_get`,
/// or a `spoken` arrives. Lines already taken from `transcript` for the reply in progress are then
/// given back, because `spoken` will say them again.
public struct ReplySource: Equatable, Sendable {
    public private(set) var spoken = false   // this daemon sends `spoken`
    private var borrowed = 0                 // lines taken from `transcript` since the person last spoke

    public init() {}

    /// The daemon answered `board_get`.
    public mutating func daemonHasBoard() { spoken = true }

    /// The person said something: the next reply starts.
    public mutating func userSpoke() { borrowed = 0 }

    /// An assistant `transcript` line. True: show it as what Mac is saying.
    public mutating func transcript(_ text: String) -> Bool {
        guard !spoken, !text.isEmpty else { return false }
        borrowed += 1
        return true
    }

    /// A `spoken` line: always shown. Returns how many lines shown from `transcript` it replaces.
    public mutating func spokenLine() -> Int {
        defer { spoken = true; borrowed = 0 }
        return borrowed
    }
}

public struct BoardLine: Equatable, Sendable {
    public enum Style: String, Sendable { case heading, bullet, plain }
    public var style: Style
    public var text: String

    public init(style: Style, text: String) { self.style = style; self.text = text }

    init?(json: Any?) {
        guard let o = json as? [String: Any], let t = o["text"] as? String,
              t.count <= BoardLimits.lineChars else { return nil }
        style = Style(rawValue: o["style"] as? String ?? "") ?? .plain  // a style we don't know reads as plain
        text = t
    }

    var json: [String: Any] { ["style": style.rawValue, "text": text] }
}

public struct BoardBlock: Equatable, Sendable {
    public enum Content: Equatable, Sendable {
        case figure(layers: [String])
        case text(lines: [BoardLine])
    }
    public var id: String
    public var content: Content

    public init(id: String, content: Content) { self.id = id; self.content = content }

    public init?(json: Any?) {
        guard let o = json as? [String: Any], let id = boardID(o["id"]) else { return nil }
        switch o["kind"] as? String {
        case "figure":
            guard let layers = o["layers"] as? [String], layers.count <= BoardLimits.layers,
                  layers.allSatisfy({ $0.utf8.count <= BoardLimits.layerBytes }) else { return nil }
            content = .figure(layers: layers)
        case "text":
            guard let raw = o["lines"] as? [Any], raw.count <= BoardLimits.lines else { return nil }
            let lines = raw.compactMap { BoardLine(json: $0) }
            guard lines.count == raw.count else { return nil }
            content = .text(lines: lines)
        default:
            return nil
        }
        self.id = id
    }

    public var json: [String: Any] {
        switch content {
        case .figure(let layers): return ["id": id, "kind": "figure", "layers": layers]
        case .text(let lines): return ["id": id, "kind": "text", "lines": lines.map(\.json)]
        }
    }

    var byteCount: Int {
        switch content {
        case .figure(let layers): return layers.reduce(0) { $0 + $1.utf8.count }
        case .text(let lines): return lines.reduce(0) { $0 + $1.text.utf8.count }
        }
    }
}

public enum BoardEvent: Equatable, Sendable {
    case drawing                                  // Mac is preparing a step: nothing has changed yet
    case add(rev: Int, block: BoardBlock)
    case layer(rev: Int, id: String, svg: String)
    case erase(rev: Int, id: String)
    case clear(rev: Int)
    case title(rev: Int, title: String)

    public init?(json: [String: Any]) {
        let op = json["op"] as? String
        if op == "drawing" { self = .drawing; return }
        guard let rev = jsonInt(json["rev"]), rev >= 0 else { return nil }
        switch op {
        case "add":
            guard let block = BoardBlock(json: json["block"]) else { return nil }
            self = .add(rev: rev, block: block)
        case "layer":
            guard let id = boardID(json["id"]), let svg = json["svg"] as? String,
                  svg.utf8.count <= BoardLimits.layerBytes else { return nil }
            self = .layer(rev: rev, id: id, svg: svg)
        case "erase":
            guard let id = boardID(json["id"]) else { return nil }
            self = .erase(rev: rev, id: id)
        case "clear":
            self = .clear(rev: rev)
        case "title":
            guard let title = json["title"] as? String, title.count <= BoardLimits.titleChars else { return nil }
            self = .title(rev: rev, title: title)
        default:
            return nil
        }
    }

    public var op: String {
        switch self {
        case .drawing: return "drawing"
        case .add: return "add"
        case .layer: return "layer"
        case .erase: return "erase"
        case .clear: return "clear"
        case .title: return "title"
        }
    }

    public var rev: Int? {
        switch self {
        case .drawing: return nil
        case .add(let rev, _), .layer(let rev, _, _), .erase(let rev, _), .clear(let rev), .title(let rev, _): return rev
        }
    }

    /// Size of what the event carries, for a log line that never shows the content itself.
    public var byteCount: Int {
        switch self {
        case .add(_, let block): return block.byteCount
        case .layer(_, _, let svg): return svg.utf8.count
        case .title(_, let title): return title.utf8.count
        case .drawing, .erase, .clear: return 0
        }
    }

    /// The same object the daemon sent, rebuilt from the decoded value (known fields only).
    public var json: [String: Any] {
        var o: [String: Any] = ["event": "board", "op": op]
        if let rev { o["rev"] = rev }
        switch self {
        case .add(_, let block): o["block"] = block.json
        case .layer(_, let id, let svg): o["id"] = id; o["svg"] = svg
        case .erase(_, let id): o["id"] = id
        case .title(_, let title): o["title"] = title
        case .drawing, .clear: break
        }
        return o
    }
}

/// The reply to `board_get`. Lenient where an event is strict: a block it cannot read is left
/// out (and an oversized title is blank) so the revision still lands and the board is usable.
public struct BoardSnapshot: Equatable, Sendable {
    public var rev: Int
    public var title: String
    public var blocks: [BoardBlock]

    public init(rev: Int, title: String = "", blocks: [BoardBlock] = []) {
        self.rev = rev; self.title = title; self.blocks = blocks
    }

    public init?(json: [String: Any]) {
        guard let rev = jsonInt(json["rev"]), rev >= 0 else { return nil }
        self.rev = rev
        let t = json["title"] as? String ?? ""
        title = t.count <= BoardLimits.titleChars ? t : ""
        blocks = []
        var seen = Set<String>()
        for raw in json["blocks"] as? [Any] ?? [] where blocks.count < BoardLimits.blocks {
            if let b = BoardBlock(json: raw), seen.insert(b.id).inserted { blocks.append(b) }
        }
    }
}

/// What is on the board, kept from events so it is there whenever the window opens.
public struct BoardState: Equatable, Sendable {
    public private(set) var rev = 0
    public private(set) var title = ""
    public private(set) var blocks: [BoardBlock] = []

    public enum Outcome: Equatable, Sendable {
        case applied
        case ignored   // `drawing`, or the revision this state is already at
        case refetch   // not the next revision, or the event does not fit this board: ask `board_get`
    }

    public init() {}

    public init(_ s: BoardSnapshot) { rev = s.rev; title = s.title; blocks = s.blocks }

    public var isEmpty: Bool { title.isEmpty && blocks.isEmpty }

    /// `rev` goes up by one per event. A revision that skips ahead means an event was missed; one
    /// that goes back means the daemon started again and is counting from 1 (this board is then
    /// somebody else's). On anything but `.applied` the state is unchanged.
    public mutating func apply(_ event: BoardEvent) -> Outcome {
        guard let r = event.rev, r != rev else { return .ignored }
        guard r == rev + 1 else { return .refetch }
        switch event {
        case .drawing:
            return .ignored
        case .add(_, let block):
            guard blocks.count < BoardLimits.blocks, !blocks.contains(where: { $0.id == block.id }) else { return .refetch }
            blocks.append(block)
        case .layer(_, let id, let svg):
            guard let i = blocks.firstIndex(where: { $0.id == id }), case .figure(var layers) = blocks[i].content,
                  layers.count < BoardLimits.layers else { return .refetch }
            layers.append(svg)
            blocks[i].content = .figure(layers: layers)
        case .erase(_, let id):
            guard let i = blocks.firstIndex(where: { $0.id == id }) else { return .refetch }
            blocks.remove(at: i)
        case .clear:
            title = ""
            blocks = []
        case .title(_, let t):
            title = t
        }
        rev = r
        return .applied
    }

    /// The `board_get` shape, for handing the whole board to the page.
    public var json: [String: Any] { ["rev": rev, "title": title, "blocks": blocks.map(\.json)] }
}

// MARK: - helpers

/// A JSON integer (not a bool, not a fraction).
private func jsonInt(_ v: Any?) -> Int? {
    guard let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
    return v as? Int
}

/// A block id: short, letters, digits, `_` and `-` only. It is data (a dictionary key), never a selector.
private func boardID(_ v: Any?) -> String? {
    guard let s = v as? String, !s.isEmpty, s.utf8.count <= BoardLimits.idChars,
          s.utf8.allSatisfy({ ($0 >= 0x30 && $0 <= 0x39) || ($0 >= 0x41 && $0 <= 0x5A) || ($0 >= 0x61 && $0 <= 0x7A) || $0 == 0x5F || $0 == 0x2D })
    else { return nil }
    return s
}
