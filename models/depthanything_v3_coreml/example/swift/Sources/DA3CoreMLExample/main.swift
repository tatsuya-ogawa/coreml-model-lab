import CoreGraphics
import CoreImage
import CoreML
import Darwin
import Foundation
import ImageIO
import UniformTypeIdentifiers

enum CLIError: Error, CustomStringConvertible {
    case message(String)

    var description: String {
        switch self {
        case .message(let text):
            return text
        }
    }
}

struct Arguments {
    var modelPath: String?
    var inputPath: String?
    var predictionCount = 2
    var computeUnit = "cpu_and_gpu"
    var imageSize = 504
    var inputName = "image"
    var outputName = "depth"
    var focalName: String?
    var focalPixels: Float?
    var previewPath: String?
    var skipPreview = false

    static func parse(_ rawArgs: [String]) throws -> Arguments {
        var args = Arguments()
        var index = 1
        while index < rawArgs.count {
            let flag = rawArgs[index]
            switch flag {
            case "--model":
                args.modelPath = try value(after: flag, in: rawArgs, at: &index)
            case "--input":
                args.inputPath = try value(after: flag, in: rawArgs, at: &index)
            case "--prediction-count":
                args.predictionCount = try intValue(after: flag, in: rawArgs, at: &index)
            case "--compute-unit":
                args.computeUnit = try value(after: flag, in: rawArgs, at: &index)
            case "--image-size":
                args.imageSize = try intValue(after: flag, in: rawArgs, at: &index)
            case "--input-name":
                args.inputName = try value(after: flag, in: rawArgs, at: &index)
            case "--output-name":
                args.outputName = try value(after: flag, in: rawArgs, at: &index)
            case "--focal-name":
                args.focalName = try value(after: flag, in: rawArgs, at: &index)
            case "--focal-pixels":
                args.focalPixels = try floatValue(after: flag, in: rawArgs, at: &index)
            case "--preview":
                args.previewPath = try value(after: flag, in: rawArgs, at: &index)
            case "--skip-preview":
                args.skipPreview = true
            case "-h", "--help":
                throw CLIError.message(usage(exitCode: 0))
            default:
                throw CLIError.message("Unknown argument: \(flag)\n\n\(usage(exitCode: 2))")
            }
            index += 1
        }

        guard args.modelPath != nil else {
            throw CLIError.message("Missing --model\n\n\(usage(exitCode: 2))")
        }
        guard args.inputPath != nil else {
            throw CLIError.message("Missing --input\n\n\(usage(exitCode: 2))")
        }
        guard args.predictionCount > 0 else {
            throw CLIError.message("--prediction-count must be greater than 0")
        }
        guard args.imageSize > 0 else {
            throw CLIError.message("--image-size must be greater than 0")
        }
        return args
    }

    private static func value(after flag: String, in args: [String], at index: inout Int) throws -> String {
        let nextIndex = index + 1
        guard nextIndex < args.count else {
            throw CLIError.message("Missing value after \(flag)")
        }
        index = nextIndex
        return args[nextIndex]
    }

    private static func intValue(after flag: String, in args: [String], at index: inout Int) throws -> Int {
        let text = try value(after: flag, in: args, at: &index)
        guard let value = Int(text) else {
            throw CLIError.message("Expected integer after \(flag), got \(text)")
        }
        return value
    }

    private static func floatValue(after flag: String, in args: [String], at index: inout Int) throws -> Float {
        let text = try value(after: flag, in: args, at: &index)
        guard let value = Float(text) else {
            throw CLIError.message("Expected number after \(flag), got \(text)")
        }
        return value
    }

    private static func usage(exitCode: Int32) -> String {
        let text = """
        Usage:
          DA3CoreMLExample --model MODEL --input IMAGE [options]

        Options:
          --prediction-count N       Number of predictions to run. Default: 2
          --compute-unit NAME        cpu_only, cpu_and_gpu, cpu_and_ne, all. Default: cpu_and_gpu
          --image-size N             Square input size. Default: 504
          --input-name NAME          Core ML input feature name. Default: image
          --output-name NAME         Preferred depth output feature name. Default: depth
          --focal-name NAME          Optional focal-length input feature name.
          --focal-pixels VALUE       Optional average focal length in processed-image pixels.
          --preview PATH             Save normalized depth preview PNG.
          --skip-preview             Do not save a preview PNG.
        """
        if exitCode == 0 {
            print(text)
            Darwin.exit(0)
        }
        return text
    }
}

struct MemorySnapshot {
    let resident: UInt64
    let residentPeak: UInt64
    let footprint: UInt64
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

struct DepthPayload {
    let values: [Float]
    let width: Int
    let height: Int
}

struct DepthStats {
    let min: Float
    let max: Float
    let mean: Double
    let finiteCount: Int
    let totalCount: Int
}

@main
struct DA3CoreMLExample {
    static func main() {
        do {
            let args = try Arguments.parse(CommandLine.arguments)
            try run(args)
        } catch let error as CLIError {
            fputs("error: \(error.description)\n", stderr)
            Darwin.exit(1)
        } catch {
            fputs("error: \(error)\n", stderr)
            Darwin.exit(1)
        }
    }

    static func run(_ args: Arguments) throws {
        let modelURL = URL(fileURLWithPath: args.modelPath!)
        let inputURL = URL(fileURLWithPath: args.inputPath!)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = try computeUnits(named: args.computeUnit)

        let startMemory = currentMemory()
        var sampledResidentPeak = startMemory?.resident ?? 0
        var sampledFootprintPeak = startMemory?.footprint ?? 0

        print("model: \(modelURL.path)")
        print("input: \(inputURL.path)")
        print("compute_unit: \(args.computeUnit)")
        print("image_size: \(args.imageSize)")
        printHardwareInfo()

        var compiledURL = modelURL
        if modelURL.pathExtension != "mlmodelc" {
            let result = try timed {
                try MLModel.compileModel(at: modelURL)
            }
            compiledURL = result.value
            print("compile_ms: \(formatMs(result.ms))")
            print("compiled_model: \(compiledURL.path)")
        }

        let loadResult = try timed {
            try MLModel(contentsOf: compiledURL, configuration: configuration)
        }
        let model = loadResult.value
        print("load_ms: \(formatMs(loadResult.ms))")

        let preprocessResult = try timed {
            try makeInputArray(from: inputURL, imageSize: args.imageSize)
        }
        let inputArray = preprocessResult.value
        print("preprocess_ms: \(formatMs(preprocessResult.ms))")

        var inputFeatures: [String: Any] = [args.inputName: inputArray]
        if let focalName = args.focalName {
            guard let focalPixels = args.focalPixels else {
                throw CLIError.message("--focal-pixels is required when --focal-name is set")
            }
            inputFeatures[focalName] = try makeScalarArray(focalPixels)
            print("focal_pixels: \(formatFloat(focalPixels))")
        }
        let inputProvider = try MLDictionaryFeatureProvider(dictionary: inputFeatures)
        var lastDepth: MLMultiArray?

        for index in 0..<args.predictionCount {
            let predictionResult = try timed {
                try autoreleasepool {
                    let output = try model.prediction(from: inputProvider)
                    return try depthOutput(from: output, preferredName: args.outputName)
                }
            }
            lastDepth = predictionResult.value
            if let memory = currentMemory() {
                sampledResidentPeak = max(sampledResidentPeak, memory.resident)
                sampledResidentPeak = max(sampledResidentPeak, memory.residentPeak)
                sampledFootprintPeak = max(sampledFootprintPeak, memory.footprint)
            }
            print("prediction_\(index + 1)_ms: \(formatMs(predictionResult.ms))")
        }

        guard let depthArray = lastDepth else {
            throw CLIError.message("No prediction output was produced")
        }
        let payload = try readDepthPayload(depthArray)
        let stats = depthStats(payload.values)
        print("depth_shape: \(payload.height)x\(payload.width)")
        print("depth_min: \(formatFloat(stats.min))")
        print("depth_max: \(formatFloat(stats.max))")
        print("depth_mean: \(String(format: "%.6f", stats.mean))")
        print("depth_finite_count: \(stats.finiteCount)/\(stats.totalCount)")

        if !args.skipPreview {
            let previewURL = URL(fileURLWithPath: args.previewPath ?? "runs/depth_preview.png")
            try saveDepthPreview(payload, stats: stats, to: previewURL)
            print("preview: \(previewURL.path)")
        }

        let endMemory = currentMemory()
        if let memory = startMemory {
            print("resident_start: \(formatBytes(memory.resident))")
            print("footprint_start: \(formatBytes(memory.footprint))")
        }
        if let memory = endMemory {
            sampledResidentPeak = max(sampledResidentPeak, memory.resident)
            sampledResidentPeak = max(sampledResidentPeak, memory.residentPeak)
            sampledFootprintPeak = max(sampledFootprintPeak, memory.footprint)
            print("resident_end: \(formatBytes(memory.resident))")
            print("resident_peak_kernel: \(formatBytes(memory.residentPeak))")
            print("footprint_end: \(formatBytes(memory.footprint))")
        }
        print("resident_peak_sampled: \(formatBytes(sampledResidentPeak))")
        print("footprint_peak_sampled: \(formatBytes(sampledFootprintPeak))")
    }
}

func computeUnits(named name: String) throws -> MLComputeUnits {
    switch name {
    case "cpu_only":
        return .cpuOnly
    case "cpu_and_gpu":
        return .cpuAndGPU
    case "cpu_and_ne":
        return .cpuAndNeuralEngine
    case "all":
        return .all
    default:
        throw CLIError.message("Unsupported compute unit: \(name)")
    }
}

func timed<T>(_ work: () throws -> T) rethrows -> (value: T, ms: Double) {
    let start = DispatchTime.now().uptimeNanoseconds
    let value = try work()
    let end = DispatchTime.now().uptimeNanoseconds
    return (value, Double(end - start) / 1_000_000.0)
}

func makeInputArray(from url: URL, imageSize: Int) throws -> MLMultiArray {
    guard let image = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else {
        throw CLIError.message("Could not load image: \(url.path)")
    }

    let width = image.extent.width
    let height = image.extent.height
    guard width > 0, height > 0 else {
        throw CLIError.message("Image has empty extent: \(url.path)")
    }

    let scaleX = CGFloat(imageSize) / width
    let scaleY = CGFloat(imageSize) / height
    let scaled = image.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
    let normalized = scaled.transformed(
        by: CGAffineTransform(translationX: -scaled.extent.minX, y: -scaled.extent.minY)
    )

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let context = CIContext(options: [.workingColorSpace: colorSpace, .outputColorSpace: colorSpace])
    var rgba = [UInt8](repeating: 0, count: imageSize * imageSize * 4)
    try rgba.withUnsafeMutableBytes { buffer in
        guard let baseAddress = buffer.baseAddress else {
            throw CLIError.message("Could not allocate image buffer")
        }
        context.render(
            normalized,
            toBitmap: baseAddress,
            rowBytes: imageSize * 4,
            bounds: CGRect(x: 0, y: 0, width: imageSize, height: imageSize),
            format: .RGBA8,
            colorSpace: colorSpace
        )
    }

    let shape: [NSNumber] = [
        NSNumber(value: 1),
        NSNumber(value: 3),
        NSNumber(value: imageSize),
        NSNumber(value: imageSize)
    ]
    let array = try MLMultiArray(shape: shape, dataType: .float32)
    let pointer = array.dataPointer.bindMemory(to: Float32.self, capacity: array.count)
    let strides = array.strides.map { $0.intValue }
    let channelStride = strides[1]
    let rowStride = strides[2]
    let colStride = strides[3]

    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]

    for y in 0..<imageSize {
        for x in 0..<imageSize {
            let pixelOffset = (y * imageSize + x) * 4
            let channels = [
                Float(rgba[pixelOffset]) / 255.0,
                Float(rgba[pixelOffset + 1]) / 255.0,
                Float(rgba[pixelOffset + 2]) / 255.0
            ]
            for channel in 0..<3 {
                let offset = channel * channelStride + y * rowStride + x * colStride
                pointer[offset] = (channels[channel] - mean[channel]) / std[channel]
            }
        }
    }
    return array
}

func makeScalarArray(_ value: Float) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: [NSNumber(value: 1)], dataType: .float32)
    let pointer = array.dataPointer.bindMemory(to: Float32.self, capacity: 1)
    pointer[0] = value
    return array
}

func depthOutput(from output: MLFeatureProvider, preferredName: String) throws -> MLMultiArray {
    if let feature = output.featureValue(for: preferredName), let array = feature.multiArrayValue {
        return array
    }

    for name in output.featureNames.sorted() {
        if let array = output.featureValue(for: name)?.multiArrayValue {
            return array
        }
    }

    throw CLIError.message("No MLMultiArray output found. Output names: \(output.featureNames.sorted())")
}

func readDepthPayload(_ array: MLMultiArray) throws -> DepthPayload {
    let shape = array.shape.map { $0.intValue }
    let height = shape.count >= 2 ? shape[shape.count - 2] : 1
    let width = shape.count >= 1 ? shape[shape.count - 1] : array.count
    let count = array.count
    var values = [Float](repeating: 0, count: count)

    switch array.dataType {
    case .float32:
        let pointer = array.dataPointer.bindMemory(to: Float32.self, capacity: count)
        for index in 0..<count {
            values[index] = Float(pointer[index])
        }
    case .float16:
        let pointer = array.dataPointer.bindMemory(to: UInt16.self, capacity: count)
        for index in 0..<count {
            values[index] = Float(Float16(bitPattern: pointer[index]))
        }
    case .double:
        let pointer = array.dataPointer.bindMemory(to: Double.self, capacity: count)
        for index in 0..<count {
            values[index] = Float(pointer[index])
        }
    case .int32:
        let pointer = array.dataPointer.bindMemory(to: Int32.self, capacity: count)
        for index in 0..<count {
            values[index] = Float(pointer[index])
        }
    default:
        throw CLIError.message("Unsupported depth MLMultiArray type: \(array.dataType.rawValue)")
    }

    return DepthPayload(values: values, width: width, height: height)
}

func depthStats(_ values: [Float]) -> DepthStats {
    var minValue = Float.greatestFiniteMagnitude
    var maxValue = -Float.greatestFiniteMagnitude
    var sum = 0.0
    var finiteCount = 0

    for value in values where value.isFinite {
        minValue = min(minValue, value)
        maxValue = max(maxValue, value)
        sum += Double(value)
        finiteCount += 1
    }

    if finiteCount == 0 {
        return DepthStats(min: .nan, max: .nan, mean: .nan, finiteCount: 0, totalCount: values.count)
    }
    return DepthStats(
        min: minValue,
        max: maxValue,
        mean: sum / Double(finiteCount),
        finiteCount: finiteCount,
        totalCount: values.count
    )
}

func saveDepthPreview(_ payload: DepthPayload, stats: DepthStats, to url: URL) throws {
    guard payload.width > 0, payload.height > 0 else {
        throw CLIError.message("Cannot save preview for empty depth payload")
    }
    try FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )

    let denominator = stats.max - stats.min
    var gray = [UInt8](repeating: 0, count: payload.width * payload.height)
    for index in 0..<gray.count {
        let value = payload.values[index]
        if value.isFinite && denominator > 0 {
            let normalized = max(0.0, min(1.0, (value - stats.min) / denominator))
            gray[index] = UInt8((normalized * 255.0).rounded())
        }
    }

    let data = Data(gray)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw CLIError.message("Could not create CGDataProvider for preview")
    }
    guard let image = CGImage(
        width: payload.width,
        height: payload.height,
        bitsPerComponent: 8,
        bitsPerPixel: 8,
        bytesPerRow: payload.width,
        space: CGColorSpaceCreateDeviceGray(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else {
        throw CLIError.message("Could not create preview CGImage")
    }
    guard let destination = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw CLIError.message("Could not create PNG destination: \(url.path)")
    }
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else {
        throw CLIError.message("Could not write PNG: \(url.path)")
    }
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

func currentMemory() -> MemorySnapshot? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride
    )
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard result == KERN_SUCCESS else {
        return nil
    }
    return MemorySnapshot(
        resident: UInt64(info.resident_size),
        residentPeak: UInt64(info.resident_size_peak),
        footprint: UInt64(info.phys_footprint)
    )
}

func formatMs(_ ms: Double) -> String {
    String(format: "%.3f", ms)
}

func formatFloat(_ value: Float) -> String {
    String(format: "%.6f", Double(value))
}

func formatBytes(_ bytes: UInt64) -> String {
    let mib = Double(bytes) / 1_048_576.0
    return "\(bytes) bytes (\(String(format: "%.1f", mib)) MiB)"
}
