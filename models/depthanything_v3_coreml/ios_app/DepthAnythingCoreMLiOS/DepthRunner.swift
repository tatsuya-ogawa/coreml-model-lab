import CoreGraphics
import CoreImage
import CoreML
import Foundation
import UIKit

enum DepthTryoutError: LocalizedError {
    case missingResource(String)
    case imageLoadFailed
    case invalidImage
    case missingDepthOutput([String])
    case unsupportedMultiArrayType(MLMultiArrayDataType)
    case previewFailed

    var errorDescription: String? {
        switch self {
        case .missingResource(let name):
            return "Missing bundled resource: \(name)"
        case .imageLoadFailed:
            return "Could not load image data."
        case .invalidImage:
            return "The image has an invalid extent."
        case .missingDepthOutput(let names):
            return "No depth MLMultiArray output found. Outputs: \(names.joined(separator: ", "))"
        case .unsupportedMultiArrayType(let type):
            return "Unsupported MLMultiArray type: \(type.rawValue)"
        case .previewFailed:
            return "Could not create preview image."
        }
    }
}

enum DepthModelOption: String, CaseIterable, Identifiable {
    case small
    case metricLarge

    var id: String { rawValue }

    var title: String {
        switch self {
        case .small:
            return "DA3 Small Depth"
        case .metricLarge:
            return "DA3 Metric Large"
        }
    }

    var resourceName: String {
        switch self {
        case .small:
            return "DA3SmallDepth"
        case .metricLarge:
            return "DA3MetricLargeDepth"
        }
    }

    var outputName: String {
        switch self {
        case .small:
            return "depth"
        case .metricLarge:
            return "metric_depth"
        }
    }

    var focalInputName: String? {
        switch self {
        case .small:
            return nil
        case .metricLarge:
            return "focal_pixels"
        }
    }

    var focalPixels: Float? {
        switch self {
        case .small:
            return nil
        case .metricLarge:
            return 300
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

struct DepthRunResult {
    let modelTitle: String
    let compileMs: Double
    let loadMs: Double
    let preprocessMs: Double
    let predictionMs: [Double]
    let width: Int
    let height: Int
    let minDepth: Float
    let maxDepth: Float
    let meanDepth: Double
    let preview: UIImage
}

struct DepthPayload {
    let values: [Float]
    let width: Int
    let height: Int
}

struct DepthRunner {
    static func run(
        model option: DepthModelOption,
        computeUnit: ComputeUnitOption,
        predictionCount: Int,
        imageData: Data
    ) throws -> DepthRunResult {
        let imageSize = 504
        let modelURL = try resourceURL(name: option.resourceName, extensions: ["mlmodelc", "mlpackage"])

        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnit.coreMLValue

        var compileMs = 0.0
        var compiledURL = modelURL
        if modelURL.pathExtension != "mlmodelc" {
            let compiled = try timed {
                try MLModel.compileModel(at: modelURL)
            }
            compileMs = compiled.ms
            compiledURL = compiled.value
        }

        let loaded = try timed {
            try MLModel(contentsOf: compiledURL, configuration: configuration)
        }
        let model = loaded.value

        let preprocessed = try timed {
            try makeInputArray(from: imageData, imageSize: imageSize)
        }

        var features: [String: Any] = ["image": preprocessed.value]
        if let focalName = option.focalInputName, let focalPixels = option.focalPixels {
            features[focalName] = try makeScalarArray(focalPixels)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: features)

        var predictionTimes = [Double]()
        var lastDepth: MLMultiArray?
        for _ in 0..<max(1, predictionCount) {
            let prediction = try timed {
                let output = try model.prediction(from: provider)
                return try depthOutput(from: output, preferredName: option.outputName)
            }
            predictionTimes.append(prediction.ms)
            lastDepth = prediction.value
        }

        guard let depthArray = lastDepth else {
            throw DepthTryoutError.missingDepthOutput([])
        }
        let payload = try readDepthPayload(depthArray)
        let stats = depthStats(payload.values)
        let preview = try makeDepthPreview(payload: payload, minValue: stats.min, maxValue: stats.max)

        return DepthRunResult(
            modelTitle: option.title,
            compileMs: compileMs,
            loadMs: loaded.ms,
            preprocessMs: preprocessed.ms,
            predictionMs: predictionTimes,
            width: payload.width,
            height: payload.height,
            minDepth: stats.min,
            maxDepth: stats.max,
            meanDepth: stats.mean,
            preview: preview
        )
    }

    private static func resourceURL(name: String, extensions: [String]) throws -> URL {
        for ext in extensions {
            if let url = Bundle.main.url(forResource: name, withExtension: ext) {
                return url
            }
        }
        throw DepthTryoutError.missingResource("\(name).mlpackage")
    }

}

private func timed<T>(_ work: () throws -> T) rethrows -> (value: T, ms: Double) {
    let start = DispatchTime.now().uptimeNanoseconds
    let value = try work()
    let end = DispatchTime.now().uptimeNanoseconds
    return (value, Double(end - start) / 1_000_000.0)
}

private func makeInputArray(from data: Data, imageSize: Int) throws -> MLMultiArray {
    guard let image = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
        throw DepthTryoutError.imageLoadFailed
    }
    let width = image.extent.width
    let height = image.extent.height
    guard width > 0, height > 0 else {
        throw DepthTryoutError.invalidImage
    }

    let scaled = image.transformed(
        by: CGAffineTransform(scaleX: CGFloat(imageSize) / width, y: CGFloat(imageSize) / height)
    )
    let normalized = scaled.transformed(
        by: CGAffineTransform(translationX: -scaled.extent.minX, y: -scaled.extent.minY)
    )

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let context = CIContext(options: [.workingColorSpace: colorSpace, .outputColorSpace: colorSpace])
    var rgba = [UInt8](repeating: 0, count: imageSize * imageSize * 4)
    rgba.withUnsafeMutableBytes { buffer in
        context.render(
            normalized,
            toBitmap: buffer.baseAddress!,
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

private func makeScalarArray(_ value: Float) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: [1], dataType: .float32)
    array.dataPointer.bindMemory(to: Float32.self, capacity: 1)[0] = value
    return array
}

private func depthOutput(from output: MLFeatureProvider, preferredName: String) throws -> MLMultiArray {
    if let feature = output.featureValue(for: preferredName), let array = feature.multiArrayValue {
        return array
    }
    for name in output.featureNames.sorted() {
        if let array = output.featureValue(for: name)?.multiArrayValue {
            return array
        }
    }
    throw DepthTryoutError.missingDepthOutput(output.featureNames.sorted())
}

private func readDepthPayload(_ array: MLMultiArray) throws -> DepthPayload {
    let shape = array.shape.map { $0.intValue }
    let height = shape.count >= 2 ? shape[shape.count - 2] : 1
    let width = shape.count >= 1 ? shape[shape.count - 1] : array.count
    let count = array.count
    var values = [Float](repeating: 0, count: count)

    switch array.dataType {
    case .float32:
        let pointer = array.dataPointer.bindMemory(to: Float32.self, capacity: count)
        for index in 0..<count {
            values[index] = pointer[index]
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
        throw DepthTryoutError.unsupportedMultiArrayType(array.dataType)
    }
    return DepthPayload(values: values, width: width, height: height)
}

private func depthStats(_ values: [Float]) -> (min: Float, max: Float, mean: Double) {
    var minValue = Float.greatestFiniteMagnitude
    var maxValue = -Float.greatestFiniteMagnitude
    var sum = 0.0
    var count = 0
    for value in values where value.isFinite {
        minValue = min(minValue, value)
        maxValue = max(maxValue, value)
        sum += Double(value)
        count += 1
    }
    if count == 0 {
        return (.nan, .nan, .nan)
    }
    return (minValue, maxValue, sum / Double(count))
}

private func makeDepthPreview(payload: DepthPayload, minValue: Float, maxValue: Float) throws -> UIImage {
    let denominator = maxValue - minValue
    var gray = [UInt8](repeating: 0, count: payload.width * payload.height)
    for index in 0..<gray.count {
        let value = payload.values[index]
        if value.isFinite && denominator > 0 {
            let normalized = max(0.0, min(1.0, (value - minValue) / denominator))
            gray[index] = UInt8((normalized * 255.0).rounded())
        }
    }
    guard let provider = CGDataProvider(data: Data(gray) as CFData) else {
        throw DepthTryoutError.previewFailed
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
        throw DepthTryoutError.previewFailed
    }
    return UIImage(cgImage: image)
}
