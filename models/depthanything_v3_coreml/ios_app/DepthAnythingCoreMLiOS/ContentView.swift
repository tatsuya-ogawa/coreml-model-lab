import PhotosUI
import SwiftUI

struct ContentView: View {
    @State private var selectedModel = DepthModelOption.small
    @State private var computeUnit = ComputeUnitOption.cpuAndGPU
    @State private var predictionCount = 1
    @State private var photoItem: PhotosPickerItem?
    @State private var selectedImageData: Data?
    @State private var selectedImage: UIImage?
    @State private var sampleImageData: Data?
    @State private var sampleImage: UIImage?
    @State private var result: DepthRunResult?
    @State private var status = "Ready"
    @State private var isRunning = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Input") {
                    Picker("Model", selection: $selectedModel) {
                        ForEach(DepthModelOption.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }

                    Picker("Compute", selection: $computeUnit) {
                        ForEach(ComputeUnitOption.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }

                    Stepper("Predictions: \(predictionCount)", value: $predictionCount, in: 1...5)

                    PhotosPicker(selection: $photoItem, matching: .images) {
                        Label("Choose Image", systemImage: "photo")
                    }
                    .onChange(of: photoItem) { _, item in
                        Task {
                            await loadPhoto(item)
                        }
                    }

                    if let selectedImage {
                        Image(uiImage: selectedImage)
                            .resizable()
                            .scaledToFit()
                            .frame(maxHeight: 180)
                    } else if let sampleImage {
                        Image(uiImage: sampleImage)
                            .resizable()
                            .scaledToFit()
                            .frame(maxHeight: 180)
                    } else {
                        Text("Downloading coala.jpg on launch.")
                            .foregroundStyle(.secondary)
                    }
                }

                Section {
                    Button {
                        Task {
                            await run()
                        }
                    } label: {
                        if isRunning {
                            ProgressView()
                        } else {
                            Label("Run Inference", systemImage: "play.fill")
                        }
                    }
                    .disabled(isRunning)
                }

                Section("Status") {
                    Text(status)
                        .font(.footnote.monospaced())
                }

                if let result {
                    Section("Result") {
                        LabeledContent("Model", value: result.modelTitle)
                        LabeledContent("Compile", value: formatMs(result.compileMs))
                        LabeledContent("Load", value: formatMs(result.loadMs))
                        LabeledContent("Preprocess", value: formatMs(result.preprocessMs))
                        LabeledContent("Predictions", value: result.predictionMs.map(formatMs).joined(separator: ", "))
                        LabeledContent("Depth", value: "\(result.width)x\(result.height)")
                        LabeledContent("Min", value: formatFloat(result.minDepth))
                        LabeledContent("Max", value: formatFloat(result.maxDepth))
                        LabeledContent("Mean", value: String(format: "%.6f", result.meanDepth))
                    }

                    Section("Preview") {
                        Image(uiImage: result.preview)
                            .resizable()
                            .interpolation(.none)
                            .scaledToFit()
                    }
                }
            }
            .navigationTitle("DA3 Core ML")
            .task {
                await prepareSampleImage()
            }
        }
    }

    @MainActor
    private func loadPhoto(_ item: PhotosPickerItem?) async {
        guard let item else {
            return
        }
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                status = "Could not load selected image data."
                return
            }
            selectedImageData = data
            selectedImage = UIImage(data: data)
            result = nil
            status = "Image selected."
        } catch {
            status = "Image load failed: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func run() async {
        isRunning = true
        result = nil
        status = "Running..."
        let model = selectedModel
        let unit = computeUnit
        let count = predictionCount
        let imageData: Data
        if let selectedImageData {
            imageData = selectedImageData
        } else {
            do {
                status = "Preparing sample image..."
                imageData = try await SampleImageStore.imageData()
                sampleImageData = imageData
                sampleImage = UIImage(data: imageData)
            } catch {
                status = "Sample download failed: \(error.localizedDescription)"
                isRunning = false
                return
            }
        }

        do {
            let output = try await Task.detached(priority: .userInitiated) {
                try DepthRunner.run(
                    model: model,
                    computeUnit: unit,
                    predictionCount: count,
                    imageData: imageData
                )
            }.value
            result = output
            status = "Done."
        } catch {
            status = "Failed: \(error.localizedDescription)"
        }
        isRunning = false
    }

    @MainActor
    private func prepareSampleImage() async {
        guard sampleImageData == nil else {
            return
        }
        status = "Downloading coala.jpg..."
        do {
            let data = try await SampleImageStore.imageData()
            sampleImageData = data
            sampleImage = UIImage(data: data)
            status = "Ready"
        } catch {
            status = "Sample download failed: \(error.localizedDescription)"
        }
    }
}

private func formatMs(_ value: Double) -> String {
    String(format: "%.1f ms", value)
}

private func formatFloat(_ value: Float) -> String {
    String(format: "%.6f", Double(value))
}
