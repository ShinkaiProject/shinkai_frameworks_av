# AudioFlinger Neural Voice Conversion Plugin (`libvoicechanger_neural`)

Optional ONNX Runtime backend for 1:1 Neural Voice Conversion on the **WOMAN (`af_heart`)** and **GIRL (`jf_alpha`)** presets.

## How It Works
- `AudioFlinger`'s `VoiceChangerNeuralBridge` dynamically loads `libvoicechanger_neural.so` via `dlopen()` on a background worker thread (zero link-time dependency in `libaudioflinger`, zero blocking in `RecordThread::threadLoop()`).
- Audio frames pass through lock-free SPSC ring buffers (`48 kHz <-> model sample rate`) with Hann overlap-add crossfading between streaming chunks.
- If `libvoicechanger_neural.so`, `libonnxruntime.so`, or the `.onnx` model is not present—or if the user turns off **AI Neural Voice (1:1)** in GameSpace—`VoiceChangerProcessor` automatically uses the calibrated low-latency DSP fallback.

## Deployment Checklist
1. **ONNX Runtime C API header**: Place `onnxruntime_c_api.h` in `frameworks/av/services/audioflinger/neural/include/`.
2. **ONNX Runtime Android shared library**: Ship `libonnxruntime.so` (`arm64-v8a`) to `/system_ext/lib64/libonnxruntime.so`.
3. **Build plugin**: Include `libvoicechanger_neural` in `PRODUCT_PACKAGES`.
4. **Ship models & sidecar configs** to `/system_ext/etc/voicechanger/` (or `/vendor/etc/voicechanger/`):
   - `af_heart.onnx` + `af_heart.conf` (for `WOMAN`)
   - `jf_alpha.onnx` + `jf_alpha.conf` (for `GIRL`)
5. **SELinux**: Ensure `audioserver` has `r_file_perms` on `/system_ext/etc/voicechanger` (usually covered by `system_file`).
