# Clash AI rebuild

This branch is based on `clash-bot-engine`; the original branches and model files remain unchanged. The Android app uses the 187-class Release ONNX model as its only active detector. `units_tiles.onnx` and its previous Kotlin decoder remain in the repository for comparison, but are not loaded or fused: their class-channel order has not been verified.

## Build

The GitHub Actions workflow on `clash-ai-rebuild` downloads the pinned Release model, verifies its SHA-256, runs the tracker unit tests and Android lint, then builds an installable debug APK. Download the `Clash-AI-debug-*` artifact from that workflow run. A local build also needs Java 17, Android SDK 35, Gradle 8.9, and the same model asset at `app/src/main/assets/clash_v10_best.onnx`.

The app requests overlay permission and Android screen-capture consent for each capture session. It starts analysis only after consent, initializes ONNX Runtime off the UI thread, and processes frames locally. No Internet permission is declared. The persistent notification can show/hide the floating controls or stop analysis.

## Current boundaries

- The detector validates the model's 187 labels, float input `[1,3,800,800]`, and float output `[1,191,13125]` before use.
- Only labels that map to non-building units in the supplied `game_data.json` can be drawn. Unsupported classes and non-troop objects are omitted instead of being assigned a guessed troop name.
- The database contains card metadata and summoned-unit mappings, but no licensed reference images are present. The app does not download or fabricate images.
- Enemy elixir always displays **«إكسير الخصم غير متاح حتى التحقق»**.
- The Release model metadata declares AGPL-3.0. See [MODEL-NOTICE.txt](MODEL-NOTICE.txt) and review the release terms before redistributing an APK.
- The committed tracker tests exercise identity continuity, duplicate-track prevention, uncertainty, and disappearance using synthetic detections. No annotated Clash Royale test set is bundled, so these tests do not establish detector accuracy.
- Android build/lint and unit tests do not prove MediaProjection, overlay behavior, recognition accuracy, long-session stability, or S25 performance. Those require physical-device testing with labeled game footage.

## Model provenance

`clash_v10_best.onnx` is fetched from the repository Release during CI; it is not duplicated in the source tree. The older `best.onnx` with eight classes is not used. Original model artifacts remain preserved in Git history.
