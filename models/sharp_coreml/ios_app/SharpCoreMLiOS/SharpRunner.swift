import CoreGraphics
import CoreImage
import CoreML
import Darwin
import Foundation
import ImageIO
import UIKit

enum SharpTryoutError: LocalizedError {
    case missingResource(String)
    case imageLoadFailed
    case invalidImage
    case missingFeature(String)
    case invalidShape(String)
    case unsupportedMultiArrayType(MLMultiArrayDataType)
    case fileCreateFailed(String)

    var errorDescription: String? {
        switch self {
        case .missingResource(let name):
            return "Missing bundled resource: \(name)"
        case .imageLoadFailed:
            return "Could not load image data."
        case .invalidImage:
            return "The image has an invalid extent."
        case .missingFeature(let name):
            return "Missing Core ML output feature: \(name)"
        case .invalidShape(let message):
            return message
        case .unsupportedMultiArrayType(let dataType):
            return "Unsupported Core ML output type: \(dataType.rawValue)"
        case .fileCreateFailed(let path):
            return "Could not create output file: \(path)"
        }
    }
}

enum SharpModelOption: String, CaseIterable, Identifiable {
    case fp16
    case palettize4
    case int8
    case int4

    var id: String { rawValue }

    var title: String {
        switch self {
        case .fp16:
            return "FP16"
        case .palettize4:
            return "Palettize 4-bit"
        case .int8:
            return "Linear int8"
        case .int4:
            return "Linear int4"
        }
    }

    var resourceName: String {
        switch self {
        case .fp16:
            return "SharpGaussianPredictor"
        case .palettize4:
            return "SharpGaussianPredictor-palettize4"
        case .int8:
            return "SharpGaussianPredictor-int8"
        case .int4:
            return "SharpGaussianPredictor-int4"
        }
    }
}

enum ComputeUnitOption: String, CaseIterable, Identifiable {
    case cpuAndGPU
    case cpuOnly
    case cpuAndNeuralEngine
    case all

    var id: String { rawValue }

    var title: String {
        switch self {
        case .cpuAndGPU:
            return "CPU + GPU"
        case .cpuOnly:
            return "CPU only"
        case .cpuAndNeuralEngine:
            return "CPU + Neural Engine"
        case .all:
            return "All"
        }
    }

    var coreMLValue: MLComputeUnits {
        switch self {
        case .cpuAndGPU:
            return .cpuAndGPU
        case .cpuOnly:
            return .cpuOnly
        case .cpuAndNeuralEngine:
            return .cpuAndNeuralEngine
        case .all:
            return .all
        }
    }
}

struct SharpRunResult {
    let modelTitle: String
    let compileMs: Double
    let loadMs: Double
    let preprocessMs: Double
    let predictionMs: [Double]
    let plyWriteMs: Double
    let gaussianCount: Int
    let meanVectorsShape: String
    let plyURL: URL
    let peakResidentBytes: UInt64
    let peakFootprintBytes: UInt64
}

struct PreparedImage {
    let array: MLMultiArray
    let originalWidth: Int
    let originalHeight: Int
    let focalLengthPixels: Float
}

struct MemorySnapshot {
    let residentBytes: UInt64
    let footprintBytes: UInt64
}

struct SharpRunner {
    static func run(
        model option: SharpModelOption,
        computeUnit: ComputeUnitOption,
        predictionCount: Int,
        imageData: Data
    ) throws -> SharpRunResult {
        let imageSize = 1536
        let metrics = Metrics()
        let modelURL = try resourceURL(name: option.resourceName, extensions: ["mlmodelc", "mlpackage"])

        let prepared = try metrics.measure("preprocess") {
            try prepareImage(data: imageData, imageSize: imageSize)
        }

        var compileMs = 0.0
        var compiledURL = modelURL
        if modelURL.pathExtension != "mlmodelc" {
            let compiled = try metrics.measure("compile") {
                try MLModel.compileModel(at: modelURL)
            }
            compileMs = compiled.ms
            compiledURL = compiled.value
        }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnit.coreMLValue
        let loaded = try metrics.measure("load") {
            try MLModel(contentsOf: compiledURL, configuration: configuration)
        }
        let model = loaded.value

        let disparityFactor = try MLMultiArray(shape: [1], dataType: .float32)
        disparityFactor.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] =
            prepared.value.focalLengthPixels / Float(prepared.value.originalWidth)

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: prepared.value.array),
            "disparity_factor": MLFeatureValue(multiArray: disparityFactor),
        ])

        var predictionTimes = [Double]()
        var lastOutput: MLFeatureProvider?
        for _ in 0..<max(1, predictionCount) {
            let prediction = try metrics.measure("prediction") {
                try model.prediction(from: provider)
            }
            predictionTimes.append(prediction.ms)
            lastOutput = prediction.value
        }

        guard let lastOutput else {
            throw SharpTryoutError.missingFeature("prediction")
        }
        let outputs = try GaussianOutputs(prediction: lastOutput)
        let plyURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("sharp-\(option.resourceName).ply")
        let plyWrite = try metrics.measure("write ply") {
            try writePLY(
                outputs: outputs,
                focalLengthPixels: prepared.value.focalLengthPixels,
                originalWidth: prepared.value.originalWidth,
                originalHeight: prepared.value.originalHeight,
                outputURL: plyURL
            )
        }

        return SharpRunResult(
            modelTitle: option.title,
            compileMs: compileMs,
            loadMs: loaded.ms,
            preprocessMs: prepared.ms,
            predictionMs: predictionTimes,
            plyWriteMs: plyWrite.ms,
            gaussianCount: outputs.count,
            meanVectorsShape: outputs.meanVectors.shape.map(String.init).joined(separator: "x"),
            plyURL: plyURL,
            peakResidentBytes: metrics.peakResidentBytes,
            peakFootprintBytes: metrics.peakFootprintBytes
        )
    }

    private static func resourceURL(name: String, extensions: [String]) throws -> URL {
        for ext in extensions {
            if let url = Bundle.main.url(forResource: name, withExtension: ext) {
                return url
            }
        }
        throw SharpTryoutError.missingResource("\(name).mlpackage")
    }

}

final class Metrics {
    private(set) var peakResidentBytes: UInt64 = 0
    private(set) var peakFootprintBytes: UInt64 = 0

    init() {
        updatePeaks()
    }

    func measure<T>(_ name: String, _ work: () throws -> T) rethrows -> (value: T, ms: Double) {
        let start = DispatchTime.now().uptimeNanoseconds
        let value = try work()
        let end = DispatchTime.now().uptimeNanoseconds
        updatePeaks()
        return (value, Double(end - start) / 1_000_000.0)
    }

    @discardableResult
    private func updatePeaks() -> MemorySnapshot {
        let memory = currentMemorySnapshot()
        peakResidentBytes = max(peakResidentBytes, memory.residentBytes)
        peakFootprintBytes = max(peakFootprintBytes, memory.footprintBytes)
        return memory
    }
}

private func prepareImage(data: Data, imageSize: Int) throws -> PreparedImage {
    guard let source = CGImageSourceCreateWithData(data as CFData, nil) else {
        throw SharpTryoutError.imageLoadFailed
    }
    let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
    guard let orientedImage = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
        throw SharpTryoutError.imageLoadFailed
    }

    let extent = orientedImage.extent.integral
    let originalWidth = max(1, Int(extent.width.rounded()))
    let originalHeight = max(1, Int(extent.height.rounded()))
    guard originalWidth > 0, originalHeight > 0 else {
        throw SharpTryoutError.invalidImage
    }
    let focalLength = focalLengthPixels(properties: properties, width: originalWidth, height: originalHeight)

    let normalized = orientedImage.transformed(
        by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y)
    )
    let scaled = normalized.transformed(
        by: CGAffineTransform(
            scaleX: CGFloat(imageSize) / CGFloat(originalWidth),
            y: CGFloat(imageSize) / CGFloat(originalHeight)
        )
    )

    var rgba = [UInt8](repeating: 0, count: imageSize * imageSize * 4)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let context = CIContext(options: [.workingColorSpace: colorSpace, .outputColorSpace: colorSpace])
    rgba.withUnsafeMutableBytes { bytes in
        context.render(
            scaled,
            toBitmap: bytes.baseAddress!,
            rowBytes: imageSize * 4,
            bounds: CGRect(x: 0, y: 0, width: imageSize, height: imageSize),
            format: .RGBA8,
            colorSpace: colorSpace
        )
    }

    let array = try MLMultiArray(
        shape: [1, 3, NSNumber(value: imageSize), NSNumber(value: imageSize)],
        dataType: .float32
    )
    let pointer = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
    let strides = array.strides.map { $0.intValue }
    let channelStride = strides[1]
    let rowStride = strides[2]
    let colStride = strides[3]

    for y in 0..<imageSize {
        for x in 0..<imageSize {
            let pixel = (y * imageSize + x) * 4
            let offset = y * rowStride + x * colStride
            pointer[offset] = Float(rgba[pixel]) / 255.0
            pointer[channelStride + offset] = Float(rgba[pixel + 1]) / 255.0
            pointer[2 * channelStride + offset] = Float(rgba[pixel + 2]) / 255.0
        }
    }

    return PreparedImage(
        array: array,
        originalWidth: originalWidth,
        originalHeight: originalHeight,
        focalLengthPixels: Float(focalLength)
    )
}

private func focalLengthPixels(properties: [CFString: Any]?, width: Int, height: Int) -> Double {
    let exif = properties?[kCGImagePropertyExifDictionary] as? [CFString: Any]

    func number(_ key: CFString) -> Double? {
        if let value = exif?[key] as? NSNumber {
            return value.doubleValue
        }
        if let value = exif?[key] as? Double {
            return value
        }
        return nil
    }

    var focal35 = number(kCGImagePropertyExifFocalLenIn35mmFilm)
    if focal35 == nil || focal35! < 1.0 {
        focal35 = number(kCGImagePropertyExifFocalLength)
        if focal35 == nil {
            focal35 = 30.0
        }
        if focal35! < 10.0 {
            focal35! *= 8.4
        }
    }

    let diagonalPixels = sqrt(Double(width * width + height * height))
    let diagonal35mm = sqrt(36.0 * 36.0 + 24.0 * 24.0)
    return focal35! * diagonalPixels / diagonal35mm
}

struct GaussianOutputs {
    let meanVectors: MultiArrayReader
    let singularValues: MultiArrayReader
    let quaternions: MultiArrayReader
    let colors: MultiArrayReader
    let opacities: MultiArrayReader
    let count: Int

    init(prediction: MLFeatureProvider) throws {
        func array(_ name: String) throws -> MLMultiArray {
            guard let value = prediction.featureValue(for: name)?.multiArrayValue else {
                throw SharpTryoutError.missingFeature(name)
            }
            return value
        }

        meanVectors = try MultiArrayReader(array("mean_vectors"))
        singularValues = try MultiArrayReader(array("singular_values"))
        quaternions = try MultiArrayReader(array("quaternions"))
        colors = try MultiArrayReader(array("colors"))
        opacities = try MultiArrayReader(array("opacities"))

        guard meanVectors.shape.count == 3, meanVectors.shape[0] == 1, meanVectors.shape[2] == 3 else {
            throw SharpTryoutError.invalidShape("mean_vectors must have shape [1, N, 3], got \(meanVectors.shape)")
        }
        count = meanVectors.shape[1]
    }
}

final class MultiArrayReader {
    let shape: [Int]
    private let strides: [Int]
    private let dataType: MLMultiArrayDataType
    private let pointer: UnsafeMutableRawPointer

    init(_ array: MLMultiArray) throws {
        shape = array.shape.map { $0.intValue }
        strides = array.strides.map { $0.intValue }
        dataType = array.dataType
        pointer = array.dataPointer
        switch dataType {
        case .float16, .float32, .double:
            break
        default:
            throw SharpTryoutError.unsupportedMultiArrayType(dataType)
        }
    }

    func value(_ indices: Int...) -> Float {
        var offset = 0
        for (index, stride) in zip(indices, strides) {
            offset += index * stride
        }

        switch dataType {
        case .float32:
            return pointer.bindMemory(to: Float.self, capacity: 1)[offset]
        case .float16:
            let bits = pointer.bindMemory(to: UInt16.self, capacity: 1)[offset]
            return Float(Float16(bitPattern: bits))
        case .double:
            return Float(pointer.bindMemory(to: Double.self, capacity: 1)[offset])
        default:
            return .nan
        }
    }
}

struct Vector3 {
    var x: Float
    var y: Float
    var z: Float
}

struct Quaternion {
    var w: Float
    var x: Float
    var y: Float
    var z: Float
}

private func writePLY(
    outputs: GaussianOutputs,
    focalLengthPixels: Float,
    originalWidth: Int,
    originalHeight: Int,
    outputURL: URL
) throws {
    let n = outputs.count
    let parent = outputURL.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    FileManager.default.createFile(atPath: outputURL.path, contents: nil)
    guard let handle = FileHandle(forWritingAtPath: outputURL.path) else {
        throw SharpTryoutError.fileCreateFailed(outputURL.path)
    }
    defer {
        try? handle.close()
    }

    let header = """
    ply
    format binary_little_endian 1.0
    element vertex \(n)
    property float x
    property float y
    property float z
    property float f_dc_0
    property float f_dc_1
    property float f_dc_2
    property float opacity
    property float scale_0
    property float scale_1
    property float scale_2
    property float rot_0
    property float rot_1
    property float rot_2
    property float rot_3
    element extrinsic 16
    property float extrinsic
    element intrinsic 9
    property float intrinsic
    element image_size 2
    property uint image_size
    element frame 2
    property int frame
    element disparity 2
    property float disparity
    element color_space 1
    property uchar color_space
    element version 3
    property uchar version
    end_header
    """
    handle.write(Data((header + "\n").utf8))

    let xScale = Float(originalWidth) / (2.0 * focalLengthPixels)
    let yScale = Float(originalHeight) / (2.0 * focalLengthPixels)
    let sh0 = Float(sqrt(1.0 / (4.0 * Double.pi)))
    var disparities = [Float]()
    disparities.reserveCapacity(n)
    let writer = BinaryWriter(handle: handle)

    for i in 0..<n {
        let mean = Vector3(
            x: outputs.meanVectors.value(0, i, 0) * xScale,
            y: outputs.meanVectors.value(0, i, 1) * yScale,
            z: outputs.meanVectors.value(0, i, 2)
        )
        disparities.append(1.0 / mean.z)

        let sourceScales = Vector3(
            x: max(outputs.singularValues.value(0, i, 0), 1e-12),
            y: max(outputs.singularValues.value(0, i, 1), 1e-12),
            z: max(outputs.singularValues.value(0, i, 2), 1e-12)
        )
        let sourceQuaternion = Quaternion(
            w: outputs.quaternions.value(0, i, 0),
            x: outputs.quaternions.value(0, i, 1),
            y: outputs.quaternions.value(0, i, 2),
            z: outputs.quaternions.value(0, i, 3)
        )
        let decomposed = transformedScalesAndRotation(
            scales: sourceScales,
            quaternion: sourceQuaternion,
            xScale: xScale,
            yScale: yScale
        )

        let srgb = (
            linearToSRGB(outputs.colors.value(0, i, 0)),
            linearToSRGB(outputs.colors.value(0, i, 1)),
            linearToSRGB(outputs.colors.value(0, i, 2))
        )
        let fdc0 = (srgb.0 - 0.5) / sh0
        let fdc1 = (srgb.1 - 0.5) / sh0
        let fdc2 = (srgb.2 - 0.5) / sh0
        let opacity = logit(outputs.opacities.value(0, i))

        writer.writeFloat(mean.x)
        writer.writeFloat(mean.y)
        writer.writeFloat(mean.z)
        writer.writeFloat(fdc0)
        writer.writeFloat(fdc1)
        writer.writeFloat(fdc2)
        writer.writeFloat(opacity)
        writer.writeFloat(log(max(decomposed.scales.x, 1e-12)))
        writer.writeFloat(log(max(decomposed.scales.y, 1e-12)))
        writer.writeFloat(log(max(decomposed.scales.z, 1e-12)))
        writer.writeFloat(decomposed.quaternion.w)
        writer.writeFloat(decomposed.quaternion.x)
        writer.writeFloat(decomposed.quaternion.y)
        writer.writeFloat(decomposed.quaternion.z)
    }

    writer.flush()
    disparities.sort()
    let q10 = disparities[max(0, min(n - 1, Int(Float(n - 1) * 0.1)))]
    let q90 = disparities[max(0, min(n - 1, Int(Float(n - 1) * 0.9)))]

    let metadata = BinaryWriter(handle: handle)
    for i in 0..<16 {
        metadata.writeFloat(i == 0 || i == 5 || i == 10 || i == 15 ? 1.0 : 0.0)
    }
    metadata.writeFloat(focalLengthPixels)
    metadata.writeFloat(0.0)
    metadata.writeFloat(Float(originalWidth) * 0.5)
    metadata.writeFloat(0.0)
    metadata.writeFloat(focalLengthPixels)
    metadata.writeFloat(Float(originalHeight) * 0.5)
    metadata.writeFloat(0.0)
    metadata.writeFloat(0.0)
    metadata.writeFloat(1.0)
    metadata.writeUInt32(UInt32(originalWidth))
    metadata.writeUInt32(UInt32(originalHeight))
    metadata.writeInt32(1)
    metadata.writeInt32(Int32(n))
    metadata.writeFloat(q10)
    metadata.writeFloat(q90)
    metadata.writeUInt8(0)
    metadata.writeUInt8(1)
    metadata.writeUInt8(5)
    metadata.writeUInt8(0)
    metadata.flush()
}

private func transformedScalesAndRotation(
    scales: Vector3,
    quaternion: Quaternion,
    xScale: Float,
    yScale: Float
) -> (scales: Vector3, quaternion: Quaternion) {
    let rotation = rotationMatrix(from: quaternion)
    let s2 = [scales.x * scales.x, scales.y * scales.y, scales.z * scales.z]
    var covariance = [Float](repeating: 0, count: 9)
    for row in 0..<3 {
        for col in 0..<3 {
            var value: Float = 0
            for k in 0..<3 {
                value += rotation[row * 3 + k] * s2[k] * rotation[col * 3 + k]
            }
            covariance[row * 3 + col] = value
        }
    }

    let transform = [xScale, yScale, Float(1)]
    for row in 0..<3 {
        for col in 0..<3 {
            covariance[row * 3 + col] *= transform[row] * transform[col]
        }
    }

    let eigen = jacobiEigenSymmetric3x3(covariance)
    return (
        Vector3(
            x: sqrt(max(eigen.values[0], 1e-12)),
            y: sqrt(max(eigen.values[1], 1e-12)),
            z: sqrt(max(eigen.values[2], 1e-12))
        ),
        quaternionFromRotationMatrix(eigen.vectors)
    )
}

private func rotationMatrix(from quaternion: Quaternion) -> [Float] {
    let norm = sqrt(
        quaternion.w * quaternion.w + quaternion.x * quaternion.x
            + quaternion.y * quaternion.y + quaternion.z * quaternion.z
    )
    let w = quaternion.w / norm
    let x = quaternion.x / norm
    let y = quaternion.y / norm
    let z = quaternion.z / norm

    return [
        1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w,
        2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w,
        2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y,
    ]
}

private func jacobiEigenSymmetric3x3(_ input: [Float]) -> (values: [Float], vectors: [Float]) {
    var a = input
    var v: [Float] = [
        1, 0, 0,
        0, 1, 0,
        0, 0, 1,
    ]

    for _ in 0..<10 {
        jacobiRotate(&a, &v, 0, 1)
        jacobiRotate(&a, &v, 0, 2)
        jacobiRotate(&a, &v, 1, 2)
    }

    var pairs = [
        (a[0], [v[0], v[3], v[6]]),
        (a[4], [v[1], v[4], v[7]]),
        (a[8], [v[2], v[5], v[8]]),
    ]
    pairs.sort { $0.0 > $1.0 }

    var values = [Float](repeating: 0, count: 3)
    var vectors = [Float](repeating: 0, count: 9)
    for col in 0..<3 {
        values[col] = pairs[col].0
        vectors[0 * 3 + col] = pairs[col].1[0]
        vectors[1 * 3 + col] = pairs[col].1[1]
        vectors[2 * 3 + col] = pairs[col].1[2]
    }

    if determinant3x3(vectors) < 0 {
        vectors[2] *= -1
        vectors[5] *= -1
        vectors[8] *= -1
    }

    return (values, vectors)
}

private func jacobiRotate(_ a: inout [Float], _ v: inout [Float], _ p: Int, _ q: Int) {
    let apq = a[p * 3 + q]
    if abs(apq) < 1e-10 {
        return
    }

    let app = a[p * 3 + p]
    let aqq = a[q * 3 + q]
    let tau = (aqq - app) / (2 * apq)
    let sign: Float = tau >= 0 ? 1 : -1
    let t = sign / (abs(tau) + sqrt(1 + tau * tau))
    let c = 1 / sqrt(1 + t * t)
    let s = t * c

    for k in 0..<3 where k != p && k != q {
        let akp = a[k * 3 + p]
        let akq = a[k * 3 + q]
        let newKP = c * akp - s * akq
        let newKQ = s * akp + c * akq
        a[k * 3 + p] = newKP
        a[p * 3 + k] = newKP
        a[k * 3 + q] = newKQ
        a[q * 3 + k] = newKQ
    }

    a[p * 3 + p] = c * c * app - 2 * s * c * apq + s * s * aqq
    a[q * 3 + q] = s * s * app + 2 * s * c * apq + c * c * aqq
    a[p * 3 + q] = 0
    a[q * 3 + p] = 0

    for k in 0..<3 {
        let vkp = v[k * 3 + p]
        let vkq = v[k * 3 + q]
        v[k * 3 + p] = c * vkp - s * vkq
        v[k * 3 + q] = s * vkp + c * vkq
    }
}

private func determinant3x3(_ m: [Float]) -> Float {
    m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

private func quaternionFromRotationMatrix(_ m: [Float]) -> Quaternion {
    let trace = m[0] + m[4] + m[8]
    let q: Quaternion
    if trace > 0 {
        let s = sqrt(trace + 1.0) * 2.0
        q = Quaternion(
            w: 0.25 * s,
            x: (m[7] - m[5]) / s,
            y: (m[2] - m[6]) / s,
            z: (m[3] - m[1]) / s
        )
    } else if m[0] > m[4], m[0] > m[8] {
        let s = sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0
        q = Quaternion(
            w: (m[7] - m[5]) / s,
            x: 0.25 * s,
            y: (m[1] + m[3]) / s,
            z: (m[2] + m[6]) / s
        )
    } else if m[4] > m[8] {
        let s = sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0
        q = Quaternion(
            w: (m[2] - m[6]) / s,
            x: (m[1] + m[3]) / s,
            y: 0.25 * s,
            z: (m[5] + m[7]) / s
        )
    } else {
        let s = sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0
        q = Quaternion(
            w: (m[3] - m[1]) / s,
            x: (m[2] + m[6]) / s,
            y: (m[5] + m[7]) / s,
            z: 0.25 * s
        )
    }
    let norm = sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
    return Quaternion(w: q.w / norm, x: q.x / norm, y: q.y / norm, z: q.z / norm)
}

private func linearToSRGB(_ value: Float) -> Float {
    if value <= 0.0031308 {
        return value * 12.92
    }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055
}

private func logit(_ value: Float) -> Float {
    let clamped = min(max(value, 1e-6), 1.0 - 1e-6)
    return log(clamped / (1.0 - clamped))
}

final class BinaryWriter {
    private let handle: FileHandle
    private var buffer = Data()
    private let flushThreshold = 1 << 20

    init(handle: FileHandle) {
        self.handle = handle
        buffer.reserveCapacity(flushThreshold)
    }

    func writeFloat(_ value: Float) {
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { buffer.append(contentsOf: $0) }
        flushIfNeeded()
    }

    func writeUInt32(_ value: UInt32) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { buffer.append(contentsOf: $0) }
        flushIfNeeded()
    }

    func writeInt32(_ value: Int32) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { buffer.append(contentsOf: $0) }
        flushIfNeeded()
    }

    func writeUInt8(_ value: UInt8) {
        buffer.append(value)
        flushIfNeeded()
    }

    func flush() {
        if !buffer.isEmpty {
            handle.write(buffer)
            buffer.removeAll(keepingCapacity: true)
        }
    }

    private func flushIfNeeded() {
        if buffer.count >= flushThreshold {
            flush()
        }
    }
}

private func currentMemorySnapshot() -> MemorySnapshot {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
    )
    let result = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }

    if result == KERN_SUCCESS {
        return MemorySnapshot(
            residentBytes: UInt64(info.resident_size),
            footprintBytes: UInt64(info.phys_footprint)
        )
    }

    return MemorySnapshot(residentBytes: 0, footprintBytes: 0)
}
