#!/usr/bin/env python3
"""Photoreal path — free open-source video models via HuggingFace diffusers.

Run on a FREE GPU (Google Colab / Kaggle T4) — a CPU-only PC cannot do this
in usable time (hours per second of video). Models are Apache-2.0 / open:
  wan13b : Wan2.1-T2V-1.3B   (~8GB VRAM, best free-GPU default)
  ltx    : LTX-Video         (fast, ~8-12GB VRAM)
  cog    : CogVideoX-2b      (~16GB VRAM, use fp8/offload on T4)
Install:  pip install diffusers transformers accelerate torch
Usage:    python3 generate_diffusers.py --model wan13b --prompt "..." --out clip.mp4
"""
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["wan13b", "ltx", "cog"], default="wan13b")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="blurry, distorted hands, extra fingers, watermark, text, jitter, morphing face")
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--out", default="clip.mp4")
    a = ap.parse_args()
    import torch
    from diffusers.utils import export_to_video
    if a.model == "wan13b":
        from diffusers import WanPipeline
        pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        frames = pipe(prompt=a.prompt, negative_prompt=a.negative, num_frames=a.frames,
                      height=480, width=832, guidance_scale=5.0).frames[0]
    elif a.model == "ltx":
        from diffusers import LTXPipeline
        pipe = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        frames = pipe(prompt=a.prompt, negative_prompt=a.negative, num_frames=a.frames,
                      height=512, width=768, guidance_scale=3.0).frames[0]
    else:
        from diffusers import CogVideoXPipeline
        pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16)
        pipe.enable_model_cpu_offload(); pipe.vae.enable_tiling()
        frames = pipe(prompt=a.prompt, num_frames=a.frames, guidance_scale=6.0).frames[0]
    export_to_video(frames, a.out, fps=16)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
