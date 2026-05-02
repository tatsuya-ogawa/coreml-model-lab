import Metal
import MetalKit
import MetalSplatter
import SplatIO
import SwiftUI
import UIKit
import simd

struct SplatRenderScreen: View {
    let plyURL: URL
    @State private var status = "Loading PLY..."

    var body: some View {
        ZStack(alignment: .top) {
            SplatMetalView(plyURL: plyURL, status: $status)
                .ignoresSafeArea()

            Text(status)
                .font(.footnote.monospaced())
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(.top, 12)
        }
        .navigationTitle("Gaussian Splat")
        .navigationBarTitleDisplayMode(.inline)
    }
}

private struct SplatMetalView: UIViewRepresentable {
    let plyURL: URL
    @Binding var status: String

    final class Coordinator: NSObject {
        var renderer: SplatMetalRenderer?
        private var previousPan = CGPoint.zero

        @MainActor
        @objc func handlePan(_ recognizer: UIPanGestureRecognizer) {
            let translation = recognizer.translation(in: recognizer.view)
            defer {
                previousPan = translation
            }
            guard recognizer.state != .began else {
                return
            }
            renderer?.orbit(
                deltaX: translation.x - previousPan.x,
                deltaY: translation.y - previousPan.y
            )
        }

        @MainActor
        @objc func handlePinch(_ recognizer: UIPinchGestureRecognizer) {
            guard recognizer.state != .began else {
                recognizer.scale = 1.0
                return
            }
            renderer?.zoom(scale: Float(recognizer.scale))
            recognizer.scale = 1.0
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        guard let device = MTLCreateSystemDefaultDevice() else {
            status = "Metal is unavailable on this device."
            return view
        }

        view.device = device
        view.preferredFramesPerSecond = 60
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = 1
        view.clearColor = MTLClearColor(red: 0.02, green: 0.02, blue: 0.025, alpha: 1.0)
        view.isPaused = false
        view.enableSetNeedsDisplay = false

        let renderer = SplatMetalRenderer(view: view, plyURL: plyURL) { newStatus in
            status = newStatus
        }
        context.coordinator.renderer = renderer
        view.delegate = renderer

        let pan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePan(_:)))
        pan.maximumNumberOfTouches = 1
        view.addGestureRecognizer(pan)

        let pinch = UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePinch(_:)))
        view.addGestureRecognizer(pinch)

        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {}
}

@MainActor
private final class SplatMetalRenderer: NSObject, MTKViewDelegate {
    private enum Constants {
        static let maxSimultaneousRenders = 3
        static let fieldOfViewRadians = Float.pi / 3.0
        static let nearZ: Float = 0.01
        static let farZ: Float = 100.0
    }

    private let view: MTKView
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let inFlightSemaphore = DispatchSemaphore(value: Constants.maxSimultaneousRenders)
    private let onStatus: @MainActor (String) -> Void

    private var renderer: SplatRenderer?
    private var drawableSize = CGSize(width: 1, height: 1)
    private var yaw: Float = 0.0
    private var pitch: Float = 0.0
    private var distance: Float = 3.0

    init?(view: MTKView, plyURL: URL, onStatus: @escaping @MainActor (String) -> Void) {
        guard let device = view.device, let commandQueue = device.makeCommandQueue() else {
            return nil
        }
        self.view = view
        self.device = device
        self.commandQueue = commandQueue
        self.onStatus = onStatus
        super.init()

        Task {
            do {
                try await loadPLY(plyURL)
                onStatus("Drag to orbit. Pinch to zoom.")
            } catch {
                onStatus("Render load failed: \(error.localizedDescription)")
            }
        }
    }

    func orbit(deltaX: CGFloat, deltaY: CGFloat) {
        yaw += Float(deltaX) * 0.008
        pitch = min(max(pitch + Float(deltaY) * 0.008, -1.2), 1.2)
    }

    func zoom(scale: Float) {
        guard scale > 0 else {
            return
        }
        distance = min(max(distance / scale, 0.6), 20.0)
    }

    private func loadPLY(_ url: URL) async throws {
        onStatus("Reading \(url.lastPathComponent)...")
        let splatRenderer = try SplatRenderer(
            device: device,
            colorFormat: view.colorPixelFormat,
            depthFormat: view.depthStencilPixelFormat,
            sampleCount: view.sampleCount,
            maxViewCount: 1,
            maxSimultaneousRenders: Constants.maxSimultaneousRenders,
            highQualityDepth: false,
            clearColor: view.clearColor
        )
        let reader = try AutodetectSceneReader(url)
        let points = try await reader.readAll()
        onStatus("Preparing \(points.count) splats...")
        let chunk = try SplatChunk(device: device, from: points)
        await splatRenderer.addChunk(chunk)
        renderer = splatRenderer
    }

    private var viewport: SplatRenderer.ViewportDescriptor {
        let width = max(1.0, drawableSize.width)
        let height = max(1.0, drawableSize.height)
        let projectionMatrix = matrixPerspectiveRightHand(
            fovyRadians: Constants.fieldOfViewRadians,
            aspectRatio: Float(width / height),
            nearZ: Constants.nearZ,
            farZ: Constants.farZ
        )
        let rotationMatrix =
            matrix4x4Rotation(radians: pitch, axis: SIMD3<Float>(1, 0, 0))
            * matrix4x4Rotation(radians: yaw, axis: SIMD3<Float>(0, 1, 0))
        let viewMatrix =
            matrix4x4Translation(0, 0, -distance)
            * rotationMatrix
            * matrix4x4Rotation(radians: .pi, axis: SIMD3<Float>(0, 0, 1))

        return SplatRenderer.ViewportDescriptor(
            viewport: MTLViewport(
                originX: 0,
                originY: 0,
                width: width,
                height: height,
                znear: 0,
                zfar: 1
            ),
            projectionMatrix: projectionMatrix,
            viewMatrix: viewMatrix,
            screenSize: SIMD2<Int>(x: Int(width), y: Int(height))
        )
    }

    func draw(in view: MTKView) {
        guard let renderer, renderer.isReadyToRender else {
            return
        }
        guard let drawable = view.currentDrawable, let commandBuffer = commandQueue.makeCommandBuffer() else {
            return
        }

        _ = inFlightSemaphore.wait(timeout: .distantFuture)
        let semaphore = inFlightSemaphore
        commandBuffer.addCompletedHandler { _ in
            semaphore.signal()
        }

        let didRender: Bool
        do {
            didRender = try renderer.render(
                viewports: [viewport],
                colorTexture: view.multisampleColorTexture ?? drawable.texture,
                colorStoreAction: view.multisampleColorTexture == nil ? .store : .multisampleResolve,
                depthTexture: view.depthStencilTexture,
                rasterizationRateMap: nil,
                renderTargetArrayLength: 0,
                to: commandBuffer
            )
        } catch {
            onStatus("Render failed: \(error.localizedDescription)")
            commandBuffer.commit()
            return
        }

        if didRender {
            commandBuffer.present(drawable)
        }
        commandBuffer.commit()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
    }
}

private func matrix4x4Rotation(radians: Float, axis: SIMD3<Float>) -> matrix_float4x4 {
    let unitAxis = normalize(axis)
    let ct = cosf(radians)
    let st = sinf(radians)
    let ci = 1 - ct
    let x = unitAxis.x
    let y = unitAxis.y
    let z = unitAxis.z

    return matrix_float4x4(
        columns: (
            vector_float4(ct + x * x * ci, y * x * ci + z * st, z * x * ci - y * st, 0),
            vector_float4(x * y * ci - z * st, ct + y * y * ci, z * y * ci + x * st, 0),
            vector_float4(x * z * ci + y * st, y * z * ci - x * st, ct + z * z * ci, 0),
            vector_float4(0, 0, 0, 1)
        )
    )
}

private func matrix4x4Translation(_ x: Float, _ y: Float, _ z: Float) -> matrix_float4x4 {
    matrix_float4x4(
        columns: (
            vector_float4(1, 0, 0, 0),
            vector_float4(0, 1, 0, 0),
            vector_float4(0, 0, 1, 0),
            vector_float4(x, y, z, 1)
        )
    )
}

private func matrixPerspectiveRightHand(
    fovyRadians fovy: Float,
    aspectRatio: Float,
    nearZ: Float,
    farZ: Float
) -> matrix_float4x4 {
    let ys = 1 / tanf(fovy * 0.5)
    let xs = ys / aspectRatio
    let zs = farZ / (nearZ - farZ)

    return matrix_float4x4(
        columns: (
            vector_float4(xs, 0, 0, 0),
            vector_float4(0, ys, 0, 0),
            vector_float4(0, 0, zs, -1),
            vector_float4(0, 0, zs * nearZ, 0)
        )
    )
}
