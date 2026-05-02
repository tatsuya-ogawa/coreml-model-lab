# SHARP iOS Tryout App

This is a minimal SwiftUI iOS app for trying the generated SHARP Core ML models on a real device.

It is intentionally separate from the macOS SwiftPM benchmark example. The app lets you:

- select a SHARP `.mlpackage` variant
- select a compute unit
- download `coala.jpg` to the app temporary directory on launch or pick a photo
- run Core ML inference from a button
- write the predicted Gaussian splats to a temporary `.ply`
- render that `.ply` in-app with MetalSplatter
- view timing, memory, Gaussian output shape, and PLY write time

## Prerequisites

The app now depends on [MetalSplatter](https://github.com/scier/MetalSplatter) for iOS Gaussian Splat rendering. MetalSplatter requires iOS 18+, so this tryout target also uses iOS 18.0 as its deployment target.

Build or copy the Core ML packages first:

```bash
cd ..
make
make convert-palettize4
```

Optional variants:

```bash
make convert-int8
make convert-int4
```

The Xcode project references these files:

```text
../dist/SharpGaussianPredictor.mlpackage
../dist/SharpGaussianPredictor-palettize4.mlpackage
../dist/SharpGaussianPredictor-int8.mlpackage
../dist/SharpGaussianPredictor-int4.mlpackage
```

The app downloads `coala.jpg` at launch from Unsplash into its temporary directory. `dist/*.mlpackage` files are generated artifacts and are not tracked by git.

## Run On iPhone

1. Open `SharpCoreMLiOS.xcodeproj` in Xcode.
2. Select the `SharpCoreMLiOS` target.
3. Set your development team for signing.
4. Select a connected iPhone.
5. Build and run.

Start with `FP16` or `Palettize 4-bit` and `CPU + GPU`. SHARP is much heavier than Depth Anything Small; crashes or memory pressure on iPhone are useful validation outcomes, not unexpected failures.

After a successful run, open `Render PLY` from the result section. The app loads the temporary PLY with MetalSplatter; drag to orbit and pinch to zoom.
