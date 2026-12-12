import XCTest
@testable import MacProtocol

final class BoardTests: XCTestCase {
    /// Decode the way the app does: JSON text off the socket, then the typed value.
    private func obj(_ s: String) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: Data(s.utf8))) as? [String: Any] ?? [:]
    }
    private func event(_ s: String) -> BoardEvent? { BoardEvent(json: obj(s)) }

    private let figure = BoardBlock(id: "b1", content: .figure(layers: ["<circle cx=\"400\" cy=\"250\" r=\"90\"/>"]))
    private let text = BoardBlock(id: "b2", content: .text(lines: [BoardLine(style: .heading, text: "Orbits"),
                                                                   BoardLine(style: .bullet, text: "An ellipse")]))

    // MARK: which event says what Mac is saying

    func testOlderDaemonIsFollowedByItsTranscript() {
        var source = ReplySource()
        XCTAssertTrue(source.transcript("One."))
        source.userSpoke()
        XCTAssertTrue(source.transcript("Two."))
        XCTAssertFalse(source.transcript(""))
        XCTAssertFalse(source.spoken)
    }

    func testSpokenTakesOverWithoutDoubleLines() {
        var source = ReplySource()
        XCTAssertTrue(source.transcript("An earlier answer."))
        source.userSpoke()
        XCTAssertTrue(source.transcript("One."))      // queued, ahead of the voice
        XCTAssertTrue(source.transcript("Two."))
        XCTAssertEqual(source.spokenLine(), 2)        // "One." starts to play: both are given back, the earlier answer stays
        XCTAssertTrue(source.spoken)
        XCTAssertFalse(source.transcript("Three."))
        XCTAssertEqual(source.spokenLine(), 0)
        source.userSpoke()
        XCTAssertFalse(source.transcript("Four."))
        XCTAssertEqual(source.spokenLine(), 0)
    }

    func testDaemonWithBoardIsFollowedBySpokenFromTheStart() {
        var source = ReplySource()
        XCTAssertTrue(source.transcript("Early."))    // before the answer to `board_get`
        source.daemonHasBoard()
        XCTAssertFalse(source.transcript("One."))
        XCTAssertEqual(source.spokenLine(), 1)
        XCTAssertEqual(source.spokenLine(), 0)
    }

    func testNewConnectionStartsOver() {
        var source = ReplySource()
        _ = source.spokenLine()
        source = ReplySource()                        // AppModel does this on every connect and disconnect
        XCTAssertTrue(source.transcript("One."))
    }

    // MARK: spoken

    func testSpoken() {
        let s = SpokenEvent(json: obj(#"{"event":"spoken","text":"It is three o'clock.","kind":"answer","turn_id":7,"later":1}"#))
        XCTAssertEqual(s?.text, "It is three o'clock.")
        XCTAssertEqual(s?.kind, "answer")
        XCTAssertEqual(s?.turnID, 7)
    }

    func testSpokenLenientAndBounded() {
        let bare = SpokenEvent(json: obj(#"{"event":"spoken","text":"Hi"}"#))
        XCTAssertEqual(bare?.kind, "")
        XCTAssertNil(bare?.turnID)
        XCTAssertNil(SpokenEvent(json: obj(#"{"event":"spoken"}"#)))
        XCTAssertNil(SpokenEvent(json: obj(#"{"event":"spoken","text":"  \n"}"#)))
        XCTAssertNil(SpokenEvent(json: obj(#"{"event":"spoken","text":42}"#)))
        let long = SpokenEvent(json: ["text": String(repeating: "a", count: BoardLimits.spokenChars + 50)])
        XCTAssertEqual(long?.text.count, BoardLimits.spokenChars)
    }

    // MARK: events

    func testDecodeEveryOp() {
        XCTAssertEqual(event(#"{"event":"board","op":"drawing"}"#), .drawing)
        XCTAssertEqual(event(#"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"figure","layers":["<circle cx=\"400\" cy=\"250\" r=\"90\"/>"]}}"#),
                       .add(rev: 1, block: figure))
        XCTAssertEqual(event(#"{"event":"board","op":"add","rev":2,"block":{"id":"b2","kind":"text","lines":[{"style":"heading","text":"Orbits"},{"style":"bullet","text":"An ellipse"}]}}"#),
                       .add(rev: 2, block: text))
        XCTAssertEqual(event(#"{"event":"board","op":"layer","rev":3,"id":"b1","svg":"<path d=\"M 0 0 L 9 9\"/>"}"#),
                       .layer(rev: 3, id: "b1", svg: "<path d=\"M 0 0 L 9 9\"/>"))
        XCTAssertEqual(event(#"{"event":"board","op":"erase","rev":4,"id":"b1"}"#), .erase(rev: 4, id: "b1"))
        XCTAssertEqual(event(#"{"event":"board","op":"clear","rev":5}"#), .clear(rev: 5))
        XCTAssertEqual(event(#"{"event":"board","op":"title","rev":6,"title":"Kepler"}"#), .title(rev: 6, title: "Kepler"))
        XCTAssertEqual(event(#"{"event":"board","op":"title","rev":7,"title":""}"#), .title(rev: 7, title: ""))
    }

    func testUnknownFieldsIgnoredAndUnknownStyleIsPlain() {
        XCTAssertEqual(event(#"{"event":"board","op":"erase","rev":4,"id":"b1","why":"x","n":[1,2]}"#), .erase(rev: 4, id: "b1"))
        let e = event(#"{"event":"board","op":"add","rev":1,"block":{"id":"b9","kind":"text","colour":"red","lines":[{"style":"shout","text":"Hi","x":1}]}}"#)
        XCTAssertEqual(e, .add(rev: 1, block: BoardBlock(id: "b9", content: .text(lines: [BoardLine(style: .plain, text: "Hi")]))))
    }

    func testMalformedEventsAreDropped() {
        let bad = [
            #"{"event":"board"}"#,
            #"{"event":"board","op":"scribble","rev":1}"#,
            #"{"event":"board","op":7,"rev":1}"#,
            #"{"event":"board","op":"clear"}"#,                       // no rev
            #"{"event":"board","op":"clear","rev":"3"}"#,
            #"{"event":"board","op":"clear","rev":true}"#,
            #"{"event":"board","op":"clear","rev":1.5}"#,
            #"{"event":"board","op":"clear","rev":-1}"#,
            #"{"event":"board","op":"title","rev":1}"#,
            #"{"event":"board","op":"title","rev":1,"title":3}"#,
            #"{"event":"board","op":"erase","rev":1}"#,
            #"{"event":"board","op":"erase","rev":1,"id":""}"#,
            #"{"event":"board","op":"erase","rev":1,"id":"b1\"] , body"}"#,
            #"{"event":"board","op":"erase","rev":1,"id":"b12345678901234567"}"#,
            #"{"event":"board","op":"layer","rev":1,"id":"b1"}"#,
            #"{"event":"board","op":"layer","rev":1,"id":"b1","svg":["<g/>"]}"#,
            #"{"event":"board","op":"add","rev":1}"#,
            #"{"event":"board","op":"add","rev":1,"block":"b1"}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"kind":"figure","layers":[]}}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"photo","layers":[]}}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"figure"}}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"figure","layers":["<g/>",5]}}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"text","lines":"hello"}}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"text","lines":[{"style":"plain"}]}}"#,
            #"{"event":"board","op":"add","rev":1,"block":{"id":"b1","kind":"text","lines":["hello"]}}"#,
        ]
        for s in bad { XCTAssertNil(event(s), s) }
    }

    func testOversizedEventsAreDropped() {
        let bigLayer = String(repeating: "x", count: BoardLimits.layerBytes + 1)
        XCTAssertNil(BoardEvent(json: ["op": "layer", "rev": 1, "id": "b1", "svg": bigLayer]))
        XCTAssertNotNil(BoardEvent(json: ["op": "layer", "rev": 1, "id": "b1", "svg": String(bigLayer.dropLast())]))
        XCTAssertNil(BoardEvent(json: ["op": "add", "rev": 1, "block": ["id": "b1", "kind": "figure", "layers": [bigLayer]]]))
        let manyLayers = Array(repeating: "<g/>", count: BoardLimits.layers + 1)
        XCTAssertNil(BoardEvent(json: ["op": "add", "rev": 1, "block": ["id": "b1", "kind": "figure", "layers": manyLayers]]))
        let manyLines = Array(repeating: ["style": "plain", "text": "a"], count: BoardLimits.lines + 1)
        XCTAssertNil(BoardEvent(json: ["op": "add", "rev": 1, "block": ["id": "b1", "kind": "text", "lines": manyLines]]))
        let longLine = [["style": "plain", "text": String(repeating: "a", count: BoardLimits.lineChars + 1)]]
        XCTAssertNil(BoardEvent(json: ["op": "add", "rev": 1, "block": ["id": "b1", "kind": "text", "lines": longLine]]))
        XCTAssertNil(BoardEvent(json: ["op": "title", "rev": 1, "title": String(repeating: "t", count: BoardLimits.titleChars + 1)]))
    }

    func testEventJSONRoundTrip() {
        let events: [BoardEvent] = [
            .drawing, .add(rev: 1, block: figure), .add(rev: 2, block: text), .layer(rev: 3, id: "b1", svg: "<g/>"),
            .erase(rev: 4, id: "b2"), .clear(rev: 5), .title(rev: 6, title: "T"),
        ]
        for e in events {
            XCTAssertEqual(BoardEvent(json: e.json), e)
            XCTAssertTrue(JSONSerialization.isValidJSONObject(e.json))
        }
        XCTAssertEqual(events.map(\.op), ["drawing", "add", "add", "layer", "erase", "clear", "title"])
        XCTAssertEqual(events.map(\.rev), [nil, 1, 2, 3, 4, 5, 6])
    }

    func testByteCountCountsContentOnly() {
        XCTAssertEqual(BoardEvent.drawing.byteCount, 0)
        XCTAssertEqual(BoardEvent.layer(rev: 1, id: "b1", svg: "<g/>").byteCount, 4)
        XCTAssertEqual(BoardEvent.title(rev: 1, title: "é").byteCount, 2)
        XCTAssertEqual(BoardEvent.add(rev: 1, block: text).byteCount, "Orbits".count + "An ellipse".count)
    }

    // MARK: snapshot

    func testSnapshot() {
        let s = BoardSnapshot(json: obj(#"{"rev":9,"title":"Kepler","blocks":[{"id":"b1","kind":"figure","layers":["<circle cx=\"400\" cy=\"250\" r=\"90\"/>"]},{"id":"b2","kind":"text","lines":[{"style":"heading","text":"Orbits"},{"style":"bullet","text":"An ellipse"}]}],"extra":true}"#))
        XCTAssertEqual(s, BoardSnapshot(rev: 9, title: "Kepler", blocks: [figure, text]))
    }

    func testSnapshotNeedsARevAndSkipsWhatItCannotRead() {
        XCTAssertNil(BoardSnapshot(json: [:]))                    // the reply of a daemon without a board
        XCTAssertNil(BoardSnapshot(json: ["rev": "1"]))
        XCTAssertNil(BoardSnapshot(json: ["rev": false]))
        XCTAssertEqual(BoardSnapshot(json: ["rev": 0]), BoardSnapshot(rev: 0))
        let s = BoardSnapshot(json: obj(#"{"rev":3,"title":7,"blocks":[{"id":"b1","kind":"figure","layers":[]},"junk",{"id":"b1","kind":"figure","layers":["<g/>"]},{"id":"b2","kind":"video"}]}"#))
        XCTAssertEqual(s, BoardSnapshot(rev: 3, title: "", blocks: [BoardBlock(id: "b1", content: .figure(layers: []))]))
        XCTAssertEqual(BoardSnapshot(json: ["rev": 1, "blocks": "none"]), BoardSnapshot(rev: 1))
    }

    func testSnapshotIsCapped() {
        let blocks = (0..<(BoardLimits.blocks + 20)).map { ["id": "b\($0)", "kind": "figure", "layers": [String]()] as [String: Any] }
        let s = BoardSnapshot(json: ["rev": 1, "title": String(repeating: "t", count: BoardLimits.titleChars + 1), "blocks": blocks])
        XCTAssertEqual(s?.blocks.count, BoardLimits.blocks)
        XCTAssertEqual(s?.title, "")
    }

    // MARK: state

    func testApplyInOrder() {
        var b = BoardState()
        XCTAssertTrue(b.isEmpty)
        XCTAssertEqual(b.apply(.title(rev: 1, title: "Kepler")), .applied)
        XCTAssertEqual(b.apply(.add(rev: 2, block: figure)), .applied)
        XCTAssertEqual(b.apply(.add(rev: 3, block: text)), .applied)
        XCTAssertEqual(b.apply(.layer(rev: 4, id: "b1", svg: "<g/>")), .applied)
        XCTAssertEqual(b.rev, 4)
        XCTAssertEqual(b.title, "Kepler")
        XCTAssertEqual(b.blocks, [BoardBlock(id: "b1", content: .figure(layers: ["<circle cx=\"400\" cy=\"250\" r=\"90\"/>", "<g/>"])), text])
        XCTAssertEqual(b.apply(.erase(rev: 5, id: "b1")), .applied)
        XCTAssertEqual(b.blocks, [text])
        XCTAssertEqual(b.apply(.clear(rev: 6)), .applied)
        XCTAssertTrue(b.isEmpty)
        XCTAssertEqual(b.apply(.title(rev: 7, title: "")), .applied)  // what the daemon sends after clearing a titled board
        XCTAssertEqual(b.rev, 7)
    }

    func testDrawingAndTheSameRevisionAgainChangeNothing() {
        var b = BoardState(BoardSnapshot(rev: 5, title: "T", blocks: [figure]))
        let before = b
        XCTAssertEqual(b.apply(.drawing), .ignored)
        XCTAssertEqual(b.apply(.clear(rev: 5)), .ignored)
        XCTAssertEqual(b.apply(.clear(rev: 5)), .ignored)   // however often: never a refetch, so never a loop
        XCTAssertEqual(b, before)
    }

    func testRevisionThatWentBackwardsAsksForARefetch() {
        // The daemon started again and counts from 1 while this board is still at 7.
        var b = BoardState(BoardSnapshot(rev: 7, title: "T", blocks: [figure]))
        let before = b
        XCTAssertEqual(b.apply(.title(rev: 1, title: "New")), .refetch)
        XCTAssertEqual(b.apply(.erase(rev: 6, id: "b1")), .refetch)
        XCTAssertEqual(b, before)
        b = BoardState(BoardSnapshot(rev: 1, title: "New"))   // what `board_get` then answers
        XCTAssertEqual(b.apply(.add(rev: 2, block: figure)), .applied)
    }

    func testSkippedRevisionAsksForARefetch() {
        var b = BoardState(BoardSnapshot(rev: 5, title: "T", blocks: [figure]))
        let before = b
        XCTAssertEqual(b.apply(.title(rev: 7, title: "Later")), .refetch)
        XCTAssertEqual(b.apply(.clear(rev: 900)), .refetch)
        XCTAssertEqual(b, before)
        XCTAssertEqual(b.apply(.title(rev: 6, title: "Next")), .applied)
    }

    func testEventThatDoesNotFitAsksForARefetch() {
        var b = BoardState(BoardSnapshot(rev: 1, blocks: [figure, text]))
        let before = b
        XCTAssertEqual(b.apply(.layer(rev: 2, id: "b7", svg: "<g/>")), .refetch)   // no such block
        XCTAssertEqual(b.apply(.layer(rev: 2, id: "b2", svg: "<g/>")), .refetch)   // a written block has no layers
        XCTAssertEqual(b.apply(.erase(rev: 2, id: "b7")), .refetch)
        XCTAssertEqual(b.apply(.add(rev: 2, block: figure)), .refetch)             // an id already on the board
        XCTAssertEqual(b, before)
    }

    func testStateIsBounded() {
        var b = BoardState(BoardSnapshot(rev: 0, blocks: [BoardBlock(id: "f", content: .figure(layers: []))]))
        for i in 1...BoardLimits.layers { XCTAssertEqual(b.apply(.layer(rev: i, id: "f", svg: "<g/>")), .applied) }
        XCTAssertEqual(b.apply(.layer(rev: b.rev + 1, id: "f", svg: "<g/>")), .refetch)
        while b.blocks.count < BoardLimits.blocks {
            XCTAssertEqual(b.apply(.add(rev: b.rev + 1, block: BoardBlock(id: "n\(b.rev)", content: .text(lines: [])))), .applied)
        }
        XCTAssertEqual(b.apply(.add(rev: b.rev + 1, block: BoardBlock(id: "over", content: .text(lines: [])))), .refetch)
    }

    func testStateJSONIsTheSnapshotShape() {
        var b = BoardState(BoardSnapshot(rev: 4, title: "Kepler", blocks: [figure, text]))
        XCTAssertEqual(BoardSnapshot(json: b.json), BoardSnapshot(rev: 4, title: "Kepler", blocks: [figure, text]))
        XCTAssertTrue(JSONSerialization.isValidJSONObject(b.json))
        XCTAssertEqual(b.apply(.clear(rev: 5)), .applied)
        XCTAssertEqual(BoardState(BoardSnapshot(json: b.json)!), b)
    }
}
