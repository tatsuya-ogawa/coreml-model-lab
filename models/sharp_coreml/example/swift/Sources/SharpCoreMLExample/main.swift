import CoreGraphics
import CoreImage
import CoreML
import Darwin
import Foundation
import ImageIO

struct Arguments {
    var model: URL?
    var input: URL?
    var output: URL?
    var computeUnit = "cpu_and_gpu"
    var imageSize = 1536
    var benchmarkOnly = false
    var predictionCount = 1
}

enum ExampleError: Error, CustomStringConvertible {
    case usage(String)
    case missingFeature(String)
    case unsupportedMultiArrayType(MLMultiArrayDataType)
    case invalidShape(String)
    case imageLoadFailed(String)
    case fileCreateFailed(String)

    var description: String {
        switch self {
        case .usage(let message), .imageLoadFailed(let message), .invalidShape(let message):
            return message
        case .missingFeature(let name):
            return "Missing Core ML output feature: \(name)"
        case .unsupportedMultiArrayType(let type):
            return "Unsupported MLMultiArray data type: \(type.rawValue)"
        case .fileCreateFailed(let path):
            return "Could not create output file: \(path)"
        }
    }
}

struct PreparedImage {
    let array: MLMultiArray
    let originalWidth: Int
    let originalHeight: Int
    let focalLengthPixels: Float
}

struct HardwareInfo {
    let platform: String
    let cpu: String

    static func current() -> HardwareInfo {
        return HardwareInfo(
            platform: platformName(),
            cpu: sysctlString("machdep.cpu.brand_string") ?? "unknown"
        )
    }
}

@main
struct SharpCoreMLExample {
    static func main() {
        do {
            let args = try parseArguments()
            guard let modelURL = args.model, let inputURL = args.input else {
                throw ExampleError.usage(Self.usage)
            }
            if !args.benchmarkOnly, args.output == nil {
                throw ExampleError.usage(Self.usage)
            }

            let metrics = Metrics()
            printHardwareInfo()

            print("[swift-example] preparing image: \(inputURL.path)")
            let image = try metrics.measure("prepare image") {
                try prepareImage(url: inputURL, imageSize: args.imageSize)
            }
            let disparityFactor = try metrics.measure("create inputs") {
                let array = try MLMultiArray(shape: [1], dataType: .float32)
                array.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] =
                    image.focalLengthPixels / Float(image.originalWidth)
                return array
            }

            print("[swift-example] loading model: \(modelURL.path)")
            let model = try metrics.measure("compile/load model") {
                try loadModel(url: modelURL, computeUnit: args.computeUnit)
            }

            print("[swift-example] running Core ML prediction")
            let input = try metrics.measure("create feature provider") {
                try MLDictionaryFeatureProvider(dictionary: [
                    "image": MLFeatureValue(multiArray: image.array),
                    "disparity_factor": MLFeatureValue(multiArray: disparityFactor),
                ])
            }
            var prediction: MLFeatureProvider?
            for index in 0..<args.predictionCount {
                prediction = try metrics.measure("prediction \(index + 1)/\(args.predictionCount)") {
                    try model.prediction(from: input)
                }
            }

            let gaussians = try metrics.measure("read outputs") {
                try GaussianOutputs(prediction: prediction!)
            }
            if args.benchmarkOnly {
                print("[swift-example] benchmark-only: skipping PLY write")
            } else {
                let outputURL = args.output!
                print("[swift-example] writing PLY: \(outputURL.path)")
                try metrics.measure("write ply") {
                    try writePLY(
                        outputs: gaussians,
                        focalLengthPixels: image.focalLengthPixels,
                        originalWidth: image.originalWidth,
                        originalHeight: image.originalHeight,
                        outputURL: outputURL
                    )
                }
                print("[swift-example] wrote \(outputURL.path)")
            }
            metrics.finish()
        } catch {
            fputs("error: \(error)\n", stderr)
            exit(1)
        }
    }

    static let usage = """
    Usage:
      SharpCoreMLExample --model SharpGaussianPredictor.mlpackage --input image.jpg --output out.ply
      SharpCoreMLExample --model SharpGaussianPredictor.mlpackage --input image.jpg --benchmark-only

    Options:
      --compute-unit all|cpu_only|cpu_and_gpu|cpu_and_ne   Default: cpu_and_gpu
      --image-size 1536                                    Default: 1536
      --prediction-count N                                 Default: 1
      --benchmark-only                                     Skip PLY postprocessing/write
    """

    static func parseArguments() throws -> Arguments {
        var args = Arguments()
        var iterator = CommandLine.arguments.dropFirst().makeIterator()

        while let option = iterator.next() {
            func nextValue() throws -> String {
                guard let value = iterator.next() else {
                    throw ExampleError.usage("Missing value for \(option)\n\n\(usage)")
                }
                return value
            }

            switch option {
            case "--":
                continue
            case "--model":
                args.model = URL(fileURLWithPath: try nextValue())
            case "--input":
                args.input = URL(fileURLWithPath: try nextValue())
            case "--output":
                args.output = URL(fileURLWithPath: try nextValue())
            case "--compute-unit":
                args.computeUnit = try nextValue()
            case "--image-size":
                guard let imageSize = Int(try nextValue()), imageSize > 0 else {
                    throw ExampleError.usage("Invalid --image-size\n\n\(usage)")
                }
                args.imageSize = imageSize
            case "--prediction-count":
                guard let predictionCount = Int(try nextValue()), predictionCount > 0 else {
                    throw ExampleError.usage("Invalid --prediction-count\n\n\(usage)")
                }
                args.predictionCount = predictionCount
            case "--benchmark-only":
                args.benchmarkOnly = true
            case "-h", "--help":
                print(usage)
                exit(0)
            default:
                throw ExampleError.usage("Unknown option: \(option)\n\n\(usage)")
            }
        }

        if args.model == nil || args.input == nil || (!args.benchmarkOnly && args.output == nil) {
            throw ExampleError.usage(usage)
        }
        return args
    }
}

struct MemorySnapshot {
    let residentBytes: UInt64
    let footprintBytes: UInt64
}

func printHardwareInfo() {
    let hardware = HardwareInfo.current()
    print("hardware_platform: \(hardware.platform)")
    print("hardware_cpu: \(hardware.cpu)")
}

func platformName() -> String {
    #if os(macOS)
    return "macOS"
    #elseif os(iOS)
    return "iOS"
    #elseif os(tvOS)
    return "tvOS"
    #elseif os(watchOS)
    return "watchOS"
    #else
    return "unknown"
    #endif
}

func sysctlString(_ name: String) -> String? {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
        return nil
    }
    var buffer = [CChar](repeating: 0, count: size)
    let result = buffer.withUnsafeMutableBufferPointer { pointer in
        sysctlbyname(name, pointer.baseAddress, &size, nil, 0)
    }
    guard result == 0 else {
        return nil
    }
    let value = String(cString: buffer).trimmingCharacters(in: .whitespacesAndNewlines)
    return value.isEmpty ? nil : value
}

final class Metrics {
    private let start = DispatchTime.now().uptimeNanoseconds
    private var peakResidentBytes: UInt64 = 0
    private var peakFootprintBytes: UInt64 = 0

    init() {
        updatePeaks()
    }

    func measure<T>(_ name: String, _ work: () throws -> T) rethrows -> T {
        let before = DispatchTime.now().uptimeNanoseconds
        let result = try work()
        let after = DispatchTime.now().uptimeNanoseconds
        let memory = updatePeaks()
        print(
            "[metrics] \(name): \(formatSeconds(after - before))"
                + " | resident \(formatBytes(memory.residentBytes))"
                + " | footprint \(formatBytes(memory.footprintBytes))"
        )
        return result
    }

    func finish() {
        let elapsed = DispatchTime.now().uptimeNanoseconds - start
        let memory = updatePeaks()
        print("[metrics] total: \(formatSeconds(elapsed))")
        print(
            "[metrics] final resident \(formatBytes(memory.residentBytes))"
                + " | final footprint \(formatBytes(memory.footprintBytes))"
        )
        print(
            "[metrics] peak resident \(formatBytes(peakResidentBytes))"
                + " | peak footprint \(formatBytes(peakFootprintBytes))"
        )
    }

    @discardableResult
    private func updatePeaks() -> MemorySnapshot {
        let memory = currentMemorySnapshot()
        peakResidentBytes = max(peakResidentBytes, memory.residentBytes)
        peakFootprintBytes = max(peakFootprintBytes, memory.footprintBytes)
        return memory
    }
}

func currentMemorySnapshot() -> MemorySnapshot {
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

    var basicInfo = mach_task_basic_info()
    var basicCount = mach_msg_type_number_t(
        MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size
    )
    let basicResult = withUnsafeMutablePointer(to: &basicInfo) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(basicCount)) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &basicCount)
        }
    }

    if basicResult == KERN_SUCCESS {
        let resident = UInt64(basicInfo.resident_size)
        return MemorySnapshot(residentBytes: resident, footprintBytes: resident)
    }

    return MemorySnapshot(residentBytes: 0, footprintBytes: 0)
}

func formatSeconds(_ nanoseconds: UInt64) -> String {
    String(format: "%.3f s", Double(nanoseconds) / 1_000_000_000.0)
}

func formatBytes(_ bytes: UInt64) -> String {
    let gib = Double(bytes) / 1_073_741_824.0
    let mib = Double(bytes) / 1_048_576.0
    if gib >= 1.0 {
        return String(format: "%.2f GiB", gib)
    }
    return String(format: "%.1f MiB", mib)
}

func loadModel(url: URL, computeUnit: String) throws -> MLModel {
    let compiledURL: URL
    if url.pathExtension == "mlmodelc" {
        compiledURL = url
    } else {
        compiledURL = try MLModel.compileModel(at: url)
    }

    let configuration = MLModelConfiguration()
    switch computeUnit {
    case "all":
        configuration.computeUnits = .all
    case "cpu_only":
        configuration.computeUnits = .cpuOnly
    case "cpu_and_gpu":
        configuration.computeUnits = .cpuAndGPU
    case "cpu_and_ne":
        if #available(macOS 13.0, *) {
            configuration.computeUnits = .cpuAndNeuralEngine
        } else {
            throw ExampleError.usage("cpu_and_ne requires a newer macOS runtime")
        }
    default:
        throw ExampleError.usage("Invalid --compute-unit: \(computeUnit)")
    }
    return try MLModel(contentsOf: compiledURL, configuration: configuration)
}

func prepareImage(url: URL, imageSize: Int) throws -> PreparedImage {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        throw ExampleError.imageLoadFailed("Could not open image: \(url.path)")
    }

    let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
    let imageOptions: [CIImageOption: Any] = [.applyOrientationProperty: true]
    guard let orientedImage = CIImage(contentsOf: url, options: imageOptions) else {
        throw ExampleError.imageLoadFailed("Could not decode image: \(url.path)")
    }

    let extent = orientedImage.extent.integral
    let originalWidth = max(1, Int(extent.width.rounded()))
    let originalHeight = max(1, Int(extent.height.rounded()))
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
    let context = CIContext(options: [
        .workingColorSpace: colorSpace,
        .outputColorSpace: colorSpace,
    ])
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

func focalLengthPixels(properties: [CFString: Any]?, width: Int, height: Int) -> Double {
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
                throw ExampleError.missingFeature(name)
            }
            return value
        }

        meanVectors = try MultiArrayReader(array("mean_vectors"))
        singularValues = try MultiArrayReader(array("singular_values"))
        quaternions = try MultiArrayReader(array("quaternions"))
        colors = try MultiArrayReader(array("colors"))
        opacities = try MultiArrayReader(array("opacities"))

        guard meanVectors.shape.count == 3, meanVectors.shape[0] == 1, meanVectors.shape[2] == 3 else {
            throw ExampleError.invalidShape("mean_vectors must have shape [1, N, 3], got \(meanVectors.shape)")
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
            throw ExampleError.unsupportedMultiArrayType(dataType)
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

func writePLY(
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
        throw ExampleError.fileCreateFailed(outputURL.path)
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
    metadata.writeUInt8(0) // sRGB
    metadata.writeUInt8(1)
    metadata.writeUInt8(5)
    metadata.writeUInt8(0)
    metadata.flush()
}

func transformedScalesAndRotation(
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

func rotationMatrix(from quaternion: Quaternion) -> [Float] {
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

func jacobiEigenSymmetric3x3(_ input: [Float]) -> (values: [Float], vectors: [Float]) {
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

func jacobiRotate(_ a: inout [Float], _ v: inout [Float], _ p: Int, _ q: Int) {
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

func determinant3x3(_ m: [Float]) -> Float {
    m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

func quaternionFromRotationMatrix(_ m: [Float]) -> Quaternion {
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

func linearToSRGB(_ value: Float) -> Float {
    if value <= 0.0031308 {
        return value * 12.92
    }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055
}

func logit(_ value: Float) -> Float {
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
