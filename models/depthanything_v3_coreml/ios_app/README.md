# Depth Anything 3 iOS Tryout App

This is a minimal SwiftUI iOS app for trying the generated Depth Anything 3 Core ML models on a real device.

It is intentionally separate from the macOS SwiftPM benchmark example. The app lets you:

- select `DA3SmallDepth` or `DA3MetricLargeDepth`
- select a compute unit
- download `coala.jpg` to the app temporary directory on launch or pick a photo
- run Core ML inference from a button
- view timing, depth stats, and a normalized depth preview

## Prerequisites

Build or copy the Core ML packages first:

```bash
cd ..
make build
make build-metric
```

The Xcode project references these files:

```text
../dist/DA3SmallDepth.mlpackage
../dist/DA3MetricLargeDepth.mlpackage
```

The app downloads `coala.jpg` at launch from Unsplash into its temporary directory. `dist/*.mlpackage` files are generated artifacts and are not tracked by git.

## Run On iPhone

1. Open `DepthAnythingCoreMLiOS.xcodeproj` in Xcode.
2. Select the `DepthAnythingCoreMLiOS` target.
3. Set your development team for signing.
4. Select a connected iPhone.
5. Build and run.

Start with `DA3 Small Depth` and `CPU + GPU`. The metric-large model is heavier and should be treated as an experiment.
