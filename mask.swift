// mask.swift: write a full-size single-channel mask PNG of all foreground subjects (Apple Vision).
// Usage: mask <photo> <out-mask.png>. White = subject, black = background, same pixel size as the photo.
// Exit 0 ok (subject mask), 3 no clear subject so the PNG is Apple's "what stands out" map instead
// (a soft heat map, to be refined by the caller), 1 cannot read / Vision error, 2 nothing found at all.
//
// WHY THE FALLBACK: the subject request has no settings to tune (only a revision number), and on a
// close-up with no single object (the jade plant test photo) it returns nothing. The saliency map
// still says where the eye goes, which is enough to seed a colour-based cut.
import Vision
import CoreImage
import Foundation

func fail(_ msg: String, _ code: Int32) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!); exit(code)
}

/// Write a CIImage as an 8-bit grey PNG at exactly width x height. Input: image, size, path. Output: none.
func writeGrey(_ img: CIImage, width: Int, height: Int, to path: String) throws {
    let sx = CGFloat(width) / img.extent.width, sy = CGFloat(height) / img.extent.height
    let scaled = img.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    try CIContext().writePNGRepresentation(of: scaled, to: URL(fileURLWithPath: path), format: .L8,
                                           colorSpace: CGColorSpaceCreateDeviceGray())
}

let args = CommandLine.arguments
guard args.count >= 3 else { fail("usage: mask <photo> <out.png>", 1) }
guard let ci = CIImage(contentsOf: URL(fileURLWithPath: args[1]), options: [.applyOrientationProperty: true]) else {
    fail("Could not read the photo.", 1)
}
let width = Int(ci.extent.width), height = Int(ci.extent.height)
let handler = VNImageRequestHandler(ciImage: ci)

let subject = VNGenerateForegroundInstanceMaskRequest()
do { try handler.perform([subject]) } catch { fail("Apple Vision failed: \(error)", 1) }

if let obs = subject.results?.first, !obs.allInstances.isEmpty {
    do {
        let buf = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
        try writeGrey(CIImage(cvPixelBuffer: buf), width: width, height: height, to: args[2])
        print("ok instances=\(obs.allInstances.count)")
        exit(0)
    } catch { fail("Mask failed: \(error)", 1) }
}

// No subject. Fall back to the attention saliency heat map (the objectness one came back
// almost empty on the plant: mean 2.6 of 255, zero objects).
let saliency = VNGenerateAttentionBasedSaliencyImageRequest()
do { try handler.perform([saliency]) } catch { fail("Apple Vision failed: \(error)", 1) }
guard let sal = saliency.results?.first else { fail("No subject found in the photo.", 2) }
do {
    try writeGrey(CIImage(cvPixelBuffer: sal.pixelBuffer), width: width, height: height, to: args[2])
    print("saliency objects=\(sal.salientObjects?.count ?? 0)")
    exit(3)
} catch { fail("Saliency map failed: \(error)", 1) }
