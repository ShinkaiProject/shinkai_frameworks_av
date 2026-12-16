#!/usr/bin/env python3
"""
Export zero-shot / speaker-baked streaming Neural Voice Conversion ONNX models
for AudioFlinger's libvoicechanger_neural.so (af_heart.onnx & jf_alpha.onnx).

Contract required by VoiceChangerNeuralOnnx.cpp:
  - Input tensor  : "audio_in"  float32 [1, T]  (mono PCM in [-1.0, 1.0] at sample_rate)
  - Output tensor : "audio_out" float32 [1, T]  (converted mono PCM in [-1.0, 1.0])

Usage (on a workstation with PyTorch + ONNX + onnxruntime installed):
  python3 export_vc_onnx.py \
      --ref-audio /home/mnskkyy/voice/af_heart.mp3 \
      --output af_heart.onnx \
      --sample-rate 16000 \
      --quantize-int8

  python3 export_vc_onnx.py \
      --ref-audio /home/mnskkyy/voice/jf_alpha.mp3 \
      --output jf_alpha.onnx \
      --sample-rate 16000 \
      --quantize-int8
"""

import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Bake target speaker reference into streaming VC ONNX.")
    p.add_argument("--ref-audio", required=True, help="Target voice reference clip (e.g. af_heart.mp3)")
    p.add_argument("--output", required=True, help="Output ONNX path (e.g. af_heart.onnx)")
    p.add_argument("--checkpoint", default="", help="Path to pretrained FreeVC/QuickVC/RVC PyTorch checkpoint")
    p.add_argument("--sample-rate", type=int, default=16000, help="Model sample rate (default: 16000)")
    p.add_argument("--chunk-ms", type=int, default=160, help="Streaming chunk size in ms")
    p.add_argument("--context-ms", type=int, default=80, help="Left context size in ms")
    p.add_argument("--quantize-int8", action="store_true", help="Apply dynamic INT8 quantization for ARM64")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        sys.exit(
            "PyTorch is required to export ONNX models.\n"
            "Install on your build host: pip install torch torchaudio onnx onnxruntime"
        )

    if not os.path.isfile(args.ref_audio):
        sys.exit(f"Reference audio not found: {args.ref_audio}")

    if not args.checkpoint:
        print(
            "[INFO] --checkpoint not provided.\n"
            "To bake a real 1:1 neural voice conversion model from your reference clip:\n"
            "  1. Obtain a streaming zero-shot VC checkpoint (recommended: QuickVC or FreeVC-16k,\n"
            "     or a single-speaker RVC v2 32k/40k model trained on af_heart / jf_alpha).\n"
            "  2. Extract the fixed target speaker embedding `spk_emb` once from --ref-audio.\n"
            "  3. Wrap `content_encoder(audio_in) -> generator(content, spk_emb) -> audio_out`\n"
            "     into a single nn.Module so Android only runs one ONNX graph.\n"
            "  4. Re-run this script with --checkpoint <path> to export and INT8-quantize.\n"
        )
        return

    # Template wrapper showing the exact ONNX I/O signature expected by VoiceChangerNeuralOnnx.cpp:
    class StreamingVCExportWrapper(nn.Module):
        def __init__(self, vc_model, baked_speaker_embedding):
            super().__init__()
            self.vc_model = vc_model
            self.register_buffer("spk_emb", baked_speaker_embedding)

        def forward(self, audio_in: torch.Tensor) -> torch.Tensor:
            # audio_in: [1, T] -> audio_out: [1, T]
            return self.vc_model.infer_streaming(audio_in, self.spk_emb)

    # Load user checkpoint (must expose extract_speaker(ref_path) and infer_streaming(wav, spk_emb))
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if not hasattr(ckpt, "extract_speaker") or not hasattr(ckpt, "infer_streaming"):
        sys.exit(
            "Checkpoint object must implement extract_speaker(path) and infer_streaming(audio, spk_emb). "
            "Adapt StreamingVCExportWrapper in export_vc_onnx.py to your chosen VC repo (QuickVC/FreeVC/RVC)."
        )

    spk_emb = ckpt.extract_speaker(args.ref_audio)
    wrapper = StreamingVCExportWrapper(ckpt, spk_emb).eval()

    total_samples = int(args.sample_rate * (args.chunk_ms + args.context_ms) / 1000)
    dummy_in = torch.zeros(1, total_samples, dtype=torch.float32)

    raw_onnx = args.output + ".fp32.onnx" if args.quantize_int8 else args.output
    torch.onnx.export(
        wrapper,
        (dummy_in,),
        raw_onnx,
        opset_version=17,
        input_names=["audio_in"],
        output_names=["audio_out"],
        dynamic_axes={"audio_in": {1: "num_samples"}, "audio_out": {1: "num_samples"}},
    )
    print(f"Exported ONNX graph to {raw_onnx}")

    if args.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(raw_onnx, args.output, weight_type=QuantType.QUInt8)
        os.remove(raw_onnx)
        print(f"Quantized INT8 ONNX saved to {args.output}")


if __name__ == "__main__":
    main()
