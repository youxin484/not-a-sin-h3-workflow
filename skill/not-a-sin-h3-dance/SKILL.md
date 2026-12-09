---
name: not-a-sin-h3-dance
description: >-
  End-to-end local ComfyUI MiniMax-H3 Ref2VA 1080p cel-shaded dance character-swap
  workflow (battle-tested on 5 characters on RTX 3060 12GB for "不是罪过 / 低皮质醇摇").
  Covers 128 BPM 222-frame A(107f)+B(124f) closed-loop splitting, 640x352 reference token
  compression, straight-line pure-black logo scrubbing, strict 2-image + 1-video conditioning,
  dual MiniMaxH3AddGuide seam/loop locking, 2-pass 3D latent upscaling (864x480 -> 1280x704),
  and RealESRGAN_x4plus_anime_6B 4x crisp cel grading to true 1920x1080.
---

# Not-a-Sin MiniMax-H3 Ref2VA 1080p Cel Dance Workflow

Battle-tested on **RTX 3060 12GB** across 5 characters (`seam PSNR 32.6–35.3 dB`, `loop PSNR 30.3–31.9 dB`).

## 1. Model Chain
- **UNET**: `minimax_h3_ref2va_pruned_int8_convrot.safetensors`
- **CLIP**: `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`CLIPLoader` with `type="minimax"`)
- **Video / Audio VAE**: `minimax_h3_video_vae_fp16.safetensors` + `minimax_h3_audio_vae_fp32.safetensors`
- **Turbo LoRA**: `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` (`1.0` Pass 1 / `0.85` Pass 2)
- **3D Latent Upscaler**: `minimax_h3_latent_upscaler_3d_fp16.safetensors`
- **Anime SR**: `RealESRGAN_x4plus_anime_6B.pth`

## 2. Beat & Closed-Loop Segment Math
- Reference song (`128.00 BPM`, 5-shot loop) = exact **222 unique frames** (`9.250s @ 24fps`).
- Pre-scale reference clip to **`640×352 @ 24fps`** (~72% fewer reference tokens, ~2.8× faster) and split on valid `17k + 5` lengths:
  - **Seg A**: `107 frames` (`17×6 + 5`) = `[0..106]`
  - **Seg B**: `124 frames` (`17×7 + 5`) = `[102..221] + [0..3]` (5-frame head overlap + 4-frame loop wrap)
- Final splice: `A[0:102] + B[0:120] = 222 unique frames`.

## 3. Non-Negotiable Iron Rules
1. **Strictly 2 Images + 1 Video ONLY**: `<Picture 1>` hard-edge cel 3-view character sheet + `<Picture 2>` medium-high saturation solid color card + `<Video 1>` watermark-free reference clip. **NEVER** add a `<Picture 3>` closeup headshot (dilutes color card/rhythm & triggers extra corner faces).
2. **No Pale/White Color Cards**: Avoid pale backgrounds (causes drift back to original blue-gray stage). Use `#DC9668` (Warm Apricot), `#C97872` (Dusty Rose), `#7BC8A4` (Rich Mint), or `#74B4E0` (Sky Azure).
3. **Pure-Black Straight-Line Logo Scrubbing**: Fit a straight line to the top black-bar edge and fill `(0,0,0)` over top-right watermarks. **NEVER** Gaussian-blur into a gray smudge (H3 hallucinates faces into corner gray patches).
4. **Prompt Guardrails**: Place bilingual hard-edge cel locks at the top of Seg A prompt, explicitly requiring full-opacity entry from frame 1 (no solid-color fade-in) and single protagonist with zero corner faces.

## 4. Two-Pass + Dual-Guide + 1080p SR Loop
1. **Pass 1 (`864×480`)**: `res_multistep` / `beta` / `steps=4` / `denoise=1.0` / `LoRA=1.0` / `ref_image_size="match"`. Seg B chains two `MiniMaxH3AddGuide` nodes (`A[102..106]` at `frame_idx=0`, `A[0]` at `frame_idx=-1`). Inspect 8-frame QA sheet; re-roll seed if unsatisfactory.
2. **Pass 2 (`1280×704`)**: `VAEEncodeTiled` → `MiniMaxH3LatentUpscaleWithModel(1280×704)` → `LTXVSeparateAVLatent` + `LTXVConcatAVLatent` → `steps=3` / `denoise=0.38` / `LoRA=0.85` / `beta` (Seg B uses HD `A_pass2` anchors).
3. **VRAM Hygiene**: Call `POST /free` (`unload_models=True, free_memory=True`) after every pass and before RealESRGAN.
4. **1080p Cel Master**: Downscale 222 frames to `960×528` → `RealESRGAN_x4plus_anime_6B` 4× → Lanczos `1920×1056` → crisp grade `(arr-5)*255/248`, `contrast=1.06`, `color=1.05`, `sharpness=1.18` → pad 12px pure black top/bottom = true `1920×1080` → concatenate characters alternating warm/cool palettes + mux continuous 48kHz AAC BGM.
