import Foundation
import XCTest
@testable import comfyui_s_server

final class MultipartTests: XCTestCase {
    func testNameIsNotReadFromInsideFilename() {
        let body = Data((
            "--XYZ\r\n" +
            "Content-Disposition: form-data; filename=\"photo.png\"; name=\"image\"\r\n" +
            "Content-Type: image/png\r\n\r\n" +
            "PNGDATA\r\n" +
            "--XYZ--\r\n"
        ).utf8)
        let parts = parseMultipart(body, contentType: "multipart/form-data; boundary=XYZ")
        XCTAssertEqual(parts.count, 1)
        XCTAssertEqual(parts.first?.name, "image")
        XCTAssertEqual(parts.first?.filename, "photo.png")
        XCTAssertEqual(parts.first?.data, Data("PNGDATA".utf8))
    }
}
