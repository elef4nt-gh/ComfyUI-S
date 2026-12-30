import ComfyStorage
// MP4 writing (H.264 video, AAC audio) with AVFoundation, for the video models.

import AVFoundation
import ImageIO
import CoreMedia
import CoreVideo
import Foundation
import MLX

public enum VideoWriter {
    /// frames uint8 [F, H, W, 3]; audio float [C, N] in [-1, 1]
    public static func writeMP4(_ video: LTX2Video, to url: URL, quality: Double = 0.85, hevc: Bool = false,
                                metadata: [String: String] = [:]) throws {
        try? FileManager.default.removeItem(at: url)
        let f = video.frames.dim(0), h = video.frames.dim(1), w = video.frames.dim(2)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        var settings: [String: Any] = [
            AVVideoCodecKey: hevc ? AVVideoCodecType.hevc : AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoCompressionPropertiesKey: hevc ? [AVVideoQualityKey: quality] as [String: Any]
                : [AVVideoQualityKey: quality, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel],
        ]
        // The quality setting needs Apple's hardware encoder. When macOS hands out the software encoder instead
        // (hardware encoder busy, e.g. after sleep or while another app encodes), AVFoundation would abort the
        // whole app with an exception: fall back to a bit rate derived from the quality.
        if !writer.canApply(outputSettings: settings, forMediaType: .video) {
            let bitsPerPixel = 0.05 + 0.45 * quality * quality
            var props: [String: Any] = [AVVideoAverageBitRateKey: Int(Double(w * h) * max(1, video.fps) * bitsPerPixel)]
            if !hevc { props[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel }
            settings[AVVideoCompressionPropertiesKey] = props
            guard writer.canApply(outputSettings: settings, forMediaType: .video) else {
                throw SDXLError.unsupported("No H.264 encoder available for \(w)×\(h).")
            }
            print("  Hardware video encoder unavailable. Using software encoding with a fixed bitrate.")
        }
        let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        vIn.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vIn, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h,
        ])
        writer.add(vIn)
        var aIn: AVAssetWriterInput?
        if let audio = video.audio {
            let ch = audio.dim(0)
            let input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: video.sampleRate, AVNumberOfChannelsKey: ch, AVEncoderBitRateKey: 192_000,
            ])
            input.expectsMediaDataInRealTime = false
            writer.add(input)
            aIn = input
        }
        guard writer.startWriting() else { throw SDXLError.unsupported("Video writer: \(writer.error?.localizedDescription ?? "?")") }
        writer.startSession(atSourceTime: .zero)

        // video and audio interleaved by time: AVAssetWriter waits for the other track and would stall otherwise
        let rgb = video.frames.asArray(UInt8.self)
        let timescale = CMTimeScale(600)
        func appendFrame(_ i: Int) throws {
            var pb: CVPixelBuffer?
            guard let pool = adaptor.pixelBufferPool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb) == kCVReturnSuccess, let buf = pb else {
                throw SDXLError.unsupported("Video writer: no pixel buffer")
            }
            CVPixelBufferLockBaseAddress(buf, [])
            let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRow(buf)
            let off = i * h * w * 3
            for y in 0 ..< h {
                let row = base + y * stride
                for x in 0 ..< w {
                    let s = off + (y * w + x) * 3
                    row[x * 4] = rgb[s + 2]; row[x * 4 + 1] = rgb[s + 1]; row[x * 4 + 2] = rgb[s]; row[x * 4 + 3] = 255
                }
            }
            CVPixelBufferUnlockBaseAddress(buf, [])
            adaptor.append(buf, withPresentationTime: CMTime(value: CMTimeValue((Double(i) / video.fps * Double(timescale)).rounded()), timescale: timescale))
        }
        var fmt: CMAudioFormatDescription?
        var inter: [Float] = []
        var ch = 0, n = 0
        if let audio = video.audio {
            ch = audio.dim(0); n = audio.dim(1)
            inter = audio.transposed(1, 0).asType(.float32).asArray(Float.self)
            var asbd = AudioStreamBasicDescription(mSampleRate: Float64(video.sampleRate), mFormatID: kAudioFormatLinearPCM,
                                                   mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, mBytesPerPacket: UInt32(4 * ch),
                                                   mFramesPerPacket: 1, mBytesPerFrame: UInt32(4 * ch), mChannelsPerFrame: UInt32(ch), mBitsPerChannel: 32, mReserved: 0)
            let formatStatus = CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil,
                                                              extensions: nil, formatDescriptionOut: &fmt)
            guard formatStatus == noErr, fmt != nil else { throw SDXLError.unsupported("Video writer: audio format failed (\(formatStatus))") }
        }
        func appendAudio(_ start: Int, _ count: Int) throws {
            guard count > 0 else { return }
            guard let aIn, let fmt, ch > 0 else { throw SDXLError.unsupported("Video writer: audio track not set up") }
            var block: CMBlockBuffer?
            let bytes = count * ch * 4
            let status = CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes, blockAllocator: nil, customBlockSource: nil,
                                                            offsetToData: 0, dataLength: bytes, flags: 0, blockBufferOut: &block)
            guard status == kCMBlockBufferNoErr, let block else { throw SDXLError.unsupported("Video writer: audio buffer failed (\(status))") }
            let copied: Bool = inter.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return false }
                let offset = start * ch * 4
                guard offset >= 0, bytes <= raw.count - offset else { return false }
                return CMBlockBufferReplaceDataBytes(with: base + offset, blockBuffer: block, offsetIntoDestination: 0, dataLength: bytes) == kCMBlockBufferNoErr
            }
            guard copied else { throw SDXLError.unsupported("Video writer: audio copy failed") }
            var sb: CMSampleBuffer?
            let sampleStatus = CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: block, formatDescription: fmt, sampleCount: count,
                                                                 presentationTimeStamp: CMTime(value: CMTimeValue(start), timescale: CMTimeScale(video.sampleRate)),
                                                                 packetDescriptions: nil, sampleBufferOut: &sb)
            guard sampleStatus == noErr, let sb else { throw SDXLError.unsupported("Video writer: audio sample buffer failed (\(sampleStatus))") }
            guard aIn.append(sb) else { throw SDXLError.unsupported("Video writer: \(writer.error?.localizedDescription ?? "failed to append audio")") }
        }
        var frame = 0, sample = 0
        let chunk = 4800  // 0.1 s
        while frame < f || (aIn != nil && sample < n) {
            let vt = frame < f ? Double(frame) / video.fps : .infinity
            let at = aIn != nil && sample < n ? Double(sample) / Double(video.sampleRate) : .infinity
            let videoReady = frame < f && vIn.isReadyForMoreMediaData
            let audioReady = sample < n && (aIn?.isReadyForMoreMediaData ?? false)
            if videoReady && (vt <= at || !audioReady) {
                try appendFrame(frame); frame += 1
                if frame == f { vIn.markAsFinished() }
            } else if audioReady, let aIn {
                let c = min(chunk, n - sample); try appendAudio(sample, c); sample += c
                if sample >= n { aIn.markAsFinished() }
            } else {
                guard writer.status == .writing else {
                    throw SDXLError.unsupported("Video writer: \(writer.error?.localizedDescription ?? "Status \(writer.status.rawValue)")")
                }
                Thread.sleep(forTimeInterval: 0.002)
            }
        }
        if f == 0 { vIn.markAsFinished() }
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        if writer.status != .completed { throw SDXLError.unsupported("Video writer: \(writer.error?.localizedDescription ?? "Status \(writer.status.rawValue)")") }
        if !metadata.isEmpty { try MP4Metadata.append(metadata, to: url) }
    }

    /// H.264 round trip of one frame (the LTX image preprocessing: libx264 CRF 33 in the reference, here VideoToolbox
    /// at a quality calibrated to a similar error). uint8 [H, W, 3] -> uint8 [H, W, 3]
    public static func h264RoundTrip(_ rgb: MLXArray, quality: Double = 0.3) throws -> MLXArray {
        var img = rgb
        let h = img.dim(0), w = img.dim(1)
        let ph = h + (h & 1), pw = w + (w & 1)
        if ph != h || pw != w { img = padded(img, widths: [[0, ph - h], [0, pw - w], 0]) }
        let directory = AppDataPaths.server?.video ?? FileManager.default.temporaryDirectory
        let url = directory.appending(path: "ltx-crf-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: url) }
        try writeMP4(LTX2Video(frames: img.expandedDimensions(axis: 0), audio: nil, fps: 1), to: url, quality: quality)
        let asset = AVURLAsset(url: url)
        let sem = DispatchSemaphore(value: 0)
        var track: AVAssetTrack?
        asset.loadTracks(withMediaType: .video) { t, _ in track = t?.first; sem.signal() }
        sem.wait()
        guard let track else { throw SDXLError.unsupported("H.264 round trip: no track") }
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(out)
        reader.startReading()
        guard let sb = out.copyNextSampleBuffer(), let buf = CMSampleBufferGetImageBuffer(sb) else { throw SDXLError.unsupported("H.264 round trip: no frame") }
        CVPixelBufferLockBaseAddress(buf, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(buf)
        var px = [UInt8](repeating: 0, count: h * w * 3)
        for y in 0 ..< h {
            let row = base + y * stride
            for x in 0 ..< w {
                let d = (y * w + x) * 3
                px[d] = row[x * 4 + 2]; px[d + 1] = row[x * 4 + 1]; px[d + 2] = row[x * 4]
            }
        }
        return MLXArray(px, [h, w, 3])
    }

    /// animated GIF (loop 0 = forever)
    public static func writeGIF(_ frames: MLXArray, fps: Double, loop: Int, to url: URL) throws {
        try? FileManager.default.removeItem(at: url)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "com.compuserve.gif" as CFString, frames.dim(0), nil) else {
            throw SDXLError.unsupported("Could not write GIF")
        }
        try encodeGIF(frames, fps: fps, loop: loop, to: dest)
    }

    /// Short preview loop in memory, never written to the user's output folder.
    public static func previewGIF(_ frames: MLXArray, fps: Double) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, "com.compuserve.gif" as CFString, frames.dim(0), nil),
              (try? encodeGIF(frames, fps: fps, loop: 0, to: dest)) != nil else { return nil }
        return data as Data
    }

    private static func encodeGIF(_ frames: MLXArray, fps: Double, loop: Int, to dest: CGImageDestination) throws {
        CGImageDestinationSetProperties(dest, [kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFLoopCount: loop]] as CFDictionary)
        let rgb = frames.asType(.uint8)
        for i in 0 ..< frames.dim(0) {
            let img = Image(rgb[i]).asCGImage()
            CGImageDestinationAddImage(dest, img, [kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFDelayTime: 1 / fps]] as CFDictionary)
        }
        guard CGImageDestinationFinalize(dest) else { throw SDXLError.unsupported("Could not write GIF") }
    }
}
