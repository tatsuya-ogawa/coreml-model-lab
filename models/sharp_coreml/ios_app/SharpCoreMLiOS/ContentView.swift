import PhotosUI
import SwiftUI

struct ContentView: View {
    @State private var selectedModel = SharpModelOption.fp16
    @State private var computeUnit = ComputeUnitOption.cpuAndGPU
    @State private var predictionCount = 1
    @State private var photoItem: PhotosPickerItem?
    @State private var selectedImageData: Data?
    @State private var selectedImage: UIImage?
    @State private var sampleImageData: Data?
    @State private var sampleImage: UIImage?
    @State private var result: SharpRunResult?
    @State private var status = "Ready"
    @State private var isRunning = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Input") {
                    Picker("Model", selection: $selectedModel) {
                        ForEach(SharpModelOption.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }

                    Picker("Compute", selection: $computeUnit) {
                        ForEach(ComputeUnitOption.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }

                    Stepper("Predictions: \(predictionCount)", value: $predictionCount, in: 1...3)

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
                } footer: {
                    Text("SHARP is memory-heavy. If the app is killed, that is still useful device compatibility data.")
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
                        LabeledContent("Write PLY", value: formatMs(result.plyWriteMs))
                        LabeledContent("Gaussians", value: "\(result.gaussianCount)")
                        LabeledContent("Mean vectors", value: result.meanVectorsShape)
                        LabeledContent("PLY", value: result.plyURL.lastPathComponent)
                        LabeledContent("Peak resident", value: formatBytes(result.peakResidentBytes))
                        LabeledContent("Peak footprint", value: formatBytes(result.peakFootprintBytes))
                    }

                    Section("Render") {
                        NavigationLink {
                            SplatRenderScreen(plyURL: result.plyURL)
                        } label: {
                            Label("Render PLY", systemImage: "rotate.3d")
                        }
                    }
                }
            }
            .navigationTitle("SHARP Core ML")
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
                try SharpRunner.run(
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

private func formatBytes(_ bytes: UInt64) -> String {
    let gib = Double(bytes) / 1_073_741_824.0
    if gib >= 1.0 {
        return String(format: "%.2f GiB", gib)
    }
    let mib = Double(bytes) / 1_048_576.0
    return String(format: "%.1f MiB", mib)
}
