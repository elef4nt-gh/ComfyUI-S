import Foundation
import XCTest
@testable import SDXLEngine

final class ParserTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("sdxl-parser-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempDir)
    }

    private func write(_ name: String, _ data: Data) throws -> URL {
        let url = tempDir.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    private func appendLE<T: FixedWidthInteger>(_ v: T, to data: inout Data) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    // MARK: - PthReader

    func testPthReaderRejectsEmptyAndTruncatedFiles() throws {
        let empty = try write("empty.pth", Data())
        XCTAssertThrowsError(try PthReader.load(empty))

        let badZip = try write("bad.pth", Data([0x50, 0x4B, 0x03, 0x04, 0x00, 0x00]))
        XCTAssertThrowsError(try PthReader.load(badZip))

        // Truncated legacy pickle stream
        let truncatedLegacy = try write("legacy.pth", Data([0x80, 0x02, 0x58, 0x10, 0x00]))
        XCTAssertThrowsError(try PthReader.load(truncatedLegacy))
    }

    func testPthReaderZipEntriesRejectsHugeZip64DeflatedEntry() throws {
        var zip = Data()
        // Local file header (offset 0)
        appendLE(UInt32(0x0403_4B50), to: &zip)
        appendLE(UInt16(45), to: &zip) // version
        appendLE(UInt16(0), to: &zip)  // flags
        appendLE(UInt16(8), to: &zip)  // deflate
        appendLE(UInt16(0), to: &zip)  // time
        appendLE(UInt16(0), to: &zip)  // date
        appendLE(UInt32(0), to: &zip)  // crc
        appendLE(UInt32(0), to: &zip)  // csize
        appendLE(UInt32(0), to: &zip)  // usize
        let name = Data("archive/data.pkl".utf8)
        appendLE(UInt16(name.count), to: &zip)
        appendLE(UInt16(0), to: &zip)  // extra len
        zip.append(name)

        // Central directory header
        let cdOffset = UInt32(zip.count)
        var extra = Data()
        appendLE(UInt16(1), to: &extra) // ZIP64 tag
        appendLE(UInt16(8), to: &extra) // payload: 8-byte uncompressed size
        appendLE(UInt64(0x1_0000_0000), to: &extra) // 4 GiB > 2 GiB limit

        appendLE(UInt32(0x0201_4B50), to: &zip)
        appendLE(UInt16(45), to: &zip) // version made by
        appendLE(UInt16(45), to: &zip) // version needed
        appendLE(UInt16(0), to: &zip)  // flags
        appendLE(UInt16(8), to: &zip)  // deflate
        appendLE(UInt16(0), to: &zip)  // time
        appendLE(UInt16(0), to: &zip)  // date
        appendLE(UInt32(0), to: &zip)  // crc
        appendLE(UInt32(0), to: &zip)  // csize
        appendLE(UInt32(0xFFFF_FFFF), to: &zip) // usize sentinel -> read ZIP64 extra
        appendLE(UInt16(name.count), to: &zip)
        appendLE(UInt16(extra.count), to: &zip)
        appendLE(UInt16(0), to: &zip)  // comment len
        appendLE(UInt16(0), to: &zip)  // disk
        appendLE(UInt16(0), to: &zip)  // internal attrs
        appendLE(UInt32(0), to: &zip)  // external attrs
        appendLE(UInt32(0), to: &zip)  // local header offset
        zip.append(name)
        zip.append(extra)

        // End of central directory
        appendLE(UInt32(0x0605_4B50), to: &zip)
        appendLE(UInt16(0), to: &zip)
        appendLE(UInt16(0), to: &zip)
        appendLE(UInt16(1), to: &zip)
        appendLE(UInt16(1), to: &zip)
        appendLE(UInt32(UInt32(zip.count) - cdOffset), to: &zip)
        appendLE(cdOffset, to: &zip)
        appendLE(UInt16(0), to: &zip)

        XCTAssertThrowsError(try PthReader.zipEntries(zip))
    }

    // MARK: - GGUF

    func testGGUFRejectsInvalidMagicAndTruncatedHeader() throws {
        let bad = try write("bad.gguf", Data("NOPE".utf8))
        XCTAssertThrowsError(try GGUFFile(url: bad))

        var short = Data()
        appendLE(UInt32(0x4655_4747), to: &short)
        appendLE(UInt32(3), to: &short)
        let shortURL = try write("short.gguf", short)
        XCTAssertThrowsError(try GGUFFile(url: shortURL))
    }

    func testGGUFRejectsZeroAlignment() throws {
        var d = Data()
        appendLE(UInt32(0x4655_4747), to: &d) // "GGUF"
        appendLE(UInt32(3), to: &d)           // version
        appendLE(UInt64(0), to: &d)           // tensorCount
        appendLE(UInt64(1), to: &d)           // kvCount
        let key = Data("general.alignment".utf8)
        appendLE(UInt64(key.count), to: &d)
        d.append(key)
        appendLE(UInt32(4), to: &d)           // uint32 value type
        appendLE(UInt32(0), to: &d)           // alignment == 0
        let url = try write("zero-align.gguf", d)
        XCTAssertThrowsError(try GGUFFile(url: url))
    }

    func testGGUFRejectsOutOfBoundsTensor() throws {
        var d = Data()
        appendLE(UInt32(0x4655_4747), to: &d) // "GGUF"
        appendLE(UInt32(3), to: &d)           // version
        appendLE(UInt64(1), to: &d)           // tensorCount
        appendLE(UInt64(0), to: &d)           // kvCount
        let name = Data("w".utf8)
        appendLE(UInt64(name.count), to: &d)
        d.append(name)
        appendLE(UInt32(1), to: &d)           // ndims
        appendLE(UInt64(16), to: &d)          // 16 f32 = 64 bytes
        appendLE(UInt32(0), to: &d)           // GGMLType.f32
        appendLE(UInt64(0), to: &d)           // offset 0 (no payload bytes follow)
        let url = try write("oob.gguf", d)
        let file = try GGUFFile(url: url)
        XCTAssertThrowsError(try file.weight("w"))
    }

    // MARK: - BlockStream

    func testBlockStreamRejectsTruncatedHeaderAndOversizedShape() throws {
        let short = try write("short.safetensors", Data([1, 2, 3]))
        XCTAssertThrowsError(try BlockStream(url: short))

        let header = #"{"w":{"dtype":"F32","shape":[10,10],"data_offsets":[0,4]}}"#
        let headerData = Data(header.utf8)
        var d = Data()
        appendLE(UInt64(headerData.count), to: &d)
        d.append(headerData)
        d.append(Data(count: 4))
        let badShape = try write("badshape.safetensors", d)
        XCTAssertThrowsError(try BlockStream(url: badShape))
    }

    func testBlockStreamFlipSignAlignedAndUnaligned() {
        var aligned = [UInt8](repeating: 0, count: 19)
        for i in aligned.indices { aligned[i] = UInt8(i) }
        aligned.withUnsafeMutableBytes { raw in
            BlockStream.flipSign(raw.baseAddress!, raw.count)
        }
        for i in aligned.indices {
            XCTAssertEqual(aligned[i], UInt8(i) ^ 0x80)
        }

        // Unaligned pointer (+1 byte offset)
        var storage = [UInt8](repeating: 0xAA, count: 20)
        for i in 0 ..< 19 { storage[i + 1] = UInt8(i) }
        storage.withUnsafeMutableBytes { raw in
            BlockStream.flipSign(raw.baseAddress! + 1, 19)
        }
        XCTAssertEqual(storage[0], 0xAA)
        for i in 0 ..< 19 {
            XCTAssertEqual(storage[i + 1], UInt8(i) ^ 0x80)
        }
    }

    // MARK: - ONNXLite

    func testONNXLiteRejectsEmptyAndTruncatedFiles() throws {
        let empty = try write("empty.onnx", Data())
        XCTAssertThrowsError(try ONNXLite(url: empty))

        let truncated = try write("trunc.onnx", Data([0x3A, 0x05, 0x0A]))
        XCTAssertThrowsError(try ONNXLite(url: truncated))
    }

    // MARK: - Image

    func testImageHandlesTinyImageAndUnwritableSavePath() throws {
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(
            data: nil, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 16 * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)!
        let cg = ctx.makeImage()!
        let img = Image(image: cg)
        XCTAssertEqual(img.data.shape, [64, 64, 3])
        XCTAssertThrowsError(try img.save(url: tempDir))
    }
}
