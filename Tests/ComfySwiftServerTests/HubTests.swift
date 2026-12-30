import Foundation
import XCTest
@testable import comfyui_s_server

final class HubTests: XCTestCase {
    func testStaleUnregisterDoesNotEvictNewerConnection() async {
        let hub = Hub()
        let (first, firstToken) = hub.register("client-1")
        let (second, secondToken) = hub.register("client-1")

        hub.unregister("client-1", token: firstToken)
        hub.send("status", ["ok": true], to: "client-1")

        var firstIt = first.makeAsyncIterator()
        let firstMsg = await firstIt.next()
        XCTAssertNil(firstMsg)

        var secondIt = second.makeAsyncIterator()
        let msg = await secondIt.next()
        if case .text(let text) = msg {
            XCTAssertTrue(text.contains("\"status\""))
        } else {
            XCTFail("Expected text message on newer connection")
        }

        hub.unregister("client-1", token: secondToken)
        let afterClose = await secondIt.next()
        XCTAssertNil(afterClose)
    }

    func testReconnectKeepsLogSubscriptionUntilLatestConnectionCloses() {
        let logCapture = LogCapture()
        let hub = Hub(logCapture: logCapture)
        let (_, firstToken) = hub.register("client-1")
        logCapture.subscribe("client-1", true)
        let (_, secondToken) = hub.register("client-1")

        hub.unregister("client-1", token: firstToken)
        XCTAssertTrue(logCapture.isSubscribed("client-1"))

        hub.unregister("client-1", token: secondToken)
        XCTAssertFalse(logCapture.isSubscribed("client-1"))
    }
}
