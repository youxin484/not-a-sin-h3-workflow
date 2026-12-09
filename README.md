# 「不是罪过 / 低皮质醇摇」MiniMax-H3 Ref2VA 1080P 赛璐璐舞蹈复刻工作流

> **RTX 3060 12GB 全量实测 · 两采双锁帧无缝闭环（接缝 32.6–35.3 dB / 闭环 30.3–31.9 dB）· RealESRGAN 1080p 清澈赛璐璐超分**

<p align="center">
  <img src="showcase/cover_not_a_sin_bundle_1080p.png" alt="不是罪过 MiniMax-H3 1080p 赛璐璐工作流" width="860" />
</p>

- **B 站 2P 合集（P1 流程拆解 + P2 五角色连播演示）**：[BV1TYCBz7EJz](https://www.bilibili.com/video/BV1TYCBz7EJz)
- **GitHub Releases 一键压缩包**：[v1.0.0 (`not-a-sin-h3-workflow-v1.0.0.zip`)](https://github.com/youxin484/not-a-sin-h3-workflow/releases/latest)

本仓库完整开源 **「不是罪过 / 低皮质醇摇」**（原曲《Ai Đưa Em Về (Cukak Remix)》，精确 `128.00 BPM`）的本地 **ComfyUI MiniMax-H3 Ref2VA** 赛璐璐角色换装动作复刻全链路工作流，已在 **RTX 3060 12GB** 上完成 5 角色全量验证。

无需云端付费 API，只需一张角色硬边赛璐璐三视图 + 一张纯色卡 + 无水印动作参考切片，即可全自动跑通：**切段 → 一采 864×480 抽卡审核 → 双 `MiniMaxH3AddGuide` 闭环锁帧 → 3D 潜空间二采 1280×704 去雾 → RealESRGAN 4× 二次元超分与清澈调色 → 真 1920×1080 无缝多角色合片**。

---

## 核心技术配方（RTX 3060 12GB 实测）

### 1. 模型链清单
| 组件 | 推荐模型文件 | 备注 |
| :--- | :--- | :--- |
| **UNET** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 12GB 显存友好 |
| **CLIP** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `CLIPLoader(type="minimax")` |
| **Video / Audio VAE** | `minimax_h3_video_vae_fp16.safetensors` / `minimax_h3_audio_vae_fp32.safetensors` | 官方配套 |
| **加速 LoRA** | `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | 一采 `1.0` / 二采 `0.85` |
| **3D 潜空间放大器** | `minimax_h3_latent_upscaler_3d_fp16.safetensors` | `864×480 → 1280×704` |
| **二次元超分** | `RealESRGAN_x4plus_anime_6B.pth` | `960×528 → 4x → 1920×1056` |

### 2. 节拍与两段闭环切分数学
- 完整 5 镜头编排（大头入场 + `BLEK` 挥手 + 斜切比耶 + `BLEK` 叉腰 + `8.0s` 贴脸 wink 收尾）精确为 **222 帧（9.250s @ 24fps，128.00 BPM）**。
- 参考视频预缩至 **`640×352 @ 24fps`**（省约 **72%** 参考 token、提速 **2.8 倍**）并按 MiniMax H3 合法帧数公式 `17k + 5` 拆成两段：
  - **A 段**：`107 帧`（`17×6 + 5`，原片 `[0..106]`）
  - **B 段**：`124 帧`（`17×7 + 5`，原片 `[102..221] + [0..3]`，头 5 帧重叠 `A[102..106]`，尾 4 帧闭环回扣 `A[0..3]`）
- 最终无损拼接取 **`A[0:102] + B[0:120] = 222` 唯一帧**，实现段间无缝衔接 + 首尾循环闭环！

### 3. 关键排雷铁律（踩坑血泪总结）
1. **严禁超过 2 图 + 1 视频**：严格仅喂 `<Picture 1>`（硬边赛璐璐三视图）+ `<Picture 2>`（贴发色中高饱和纯色卡）+ `<Video 1>`（无水印参考切片）。**严禁另加 `<Picture 3>` 独立大头图**，否则会稀释色卡与节奏并在画面边角诱发多脸！
2. **严禁浅白/过淡色卡**：太浅的背景色卡会让模型漂回原片蓝灰底。本仓库 `color_cards/` 已内置 4 张实测黄金色卡：
   - 暖杏橘 `#DC9668`（`warm_apricot_DC9668.png`）
   - 豆沙玫瑰 `#C97872`（`dusty_rose_C97872.png`）
   - 浓郁薄荷 `#7BC8A4`（`rich_mint_7BC8A4.png`）
   - 天青蓝 `#74B4E0`（`sky_azure_74B4E0.png`）
3. **直线拟合纯黑去台标**：擦除原片右上角台标必须用**直线拟合黑边边缘填纯黑 `(0,0,0)`**（已封装在 `tools/prep_reference.py --scrub-logo`），**严禁高斯模糊留灰块**，否则模型会往灰块里脑补出奇怪人脸！
4. **防开场淡入 & 防边角多脸**：A 段提示词置顶中英双语硬边赛璐璐锁风格词，并强制写入「第1帧起主角即清晰满不透明度登场，严禁开场纯色淡入」与「画面仅一名主角禁边角多余人脸」（见 `prompts/segA_prompt.txt`）。
5. **二采 3 步去雾提速 2/3**：`BasicScheduler` 按字面步数运行，二采只需 `steps=3 / denoise=0.38 / LoRA=0.85 / beta`，B 段换用高清 `A_pass2` 锚点串联双 `MiniMaxH3AddGuide`（实测接缝 **32.6–35.3 dB**、闭环 **30.3–31.9 dB**）。

---

## 目录结构

```text
not-a-sin-h3-workflow/
├── workflows/                                # 4 份验证过的 ComfyUI API 工作流 JSON
│   ├── pass1_segA_864x480_api.json           # 一采 A 段 (107f, 864x480, 4步)
│   ├── pass1_segB_dual_guide_api.json        # 一采 B 段 (124f, 双 AddGuide 闭环锁帧)
│   ├── pass2_segA_upscale_1280x704_api.json  # 二采 A 段 (3D Latent Upscale 1280x704, 3步)
│   └── pass2_segB_upscale_1280x704_api.json  # 二采 B 段 (高清 A 锚点双锁帧)
├── tools/                                    # 一键 Python 自动化流水线
│   ├── prep_reference.py                     # 缩 640x352@24fps + 直线纯黑去台标 + 切 A(107f)/B(124f)
│   ├── make_color_cards.py                   # 生成高饱和色卡（带防过浅漂色门禁）
│   ├── run_ref2va_pipeline.py                # 驱动 ComfyUI API 跑两采+抽8帧审图+自动 /free 清显存+PSNR 质检
│   ├── upscale_realesrgan_1080p.py           # 960x528 -> RealESRGAN 4x -> 1920x1056 清澈调色 + 12px黑边 -> 1080p
│   └── stitch_multi_char.py                  # 多角色按冷暖交替顺序拼接 + 混入连续 48kHz BGM
├── color_cards/                              # 4 张实测高饱和纯色卡 (1024x1024)
├── prompts/                                  # A/B 段中英双语硬边赛璐璐防翻车提示词模板
├── skill/not-a-sin-h3-dance/                 # 可直接装入 Agent 的标准 Skill (SKILL.md)
├── showcase/                                 # 5 角色实测效果拼图
└── source/                                   # 自备动作参考视频、角色三视图与 BGM 目录（不含版权素材）
```

---

## 四步快速上手

### 1. 安装依赖
```bash
pip install -r requirements.txt
```
确保本地 ComfyUI 已启动在 `http://127.0.0.1:8188`，并已放入上述 MiniMax H3 模型与 `ComfyUI-VideoHelperSuite` 节点。

### 2. 切出 640×352 无水印参考切片 A / B
```bash
python tools/prep_reference.py \
  --input source/ref_dance.mp4 \
  --start-sec 0.0 \
  --scrub-logo \
  --out-dir work/ref_clips
```

### 3. 跑一采审核 → 二采双锁帧（自动 `/free` 清显存）
```bash
# 第一步：先只跑一采抽 8 帧过审（不满意换 --seed-a / --seed-b）
python tools/run_ref2va_pipeline.py \
  --char-name my_oc \
  --char-sheet source/my_oc_3view.png \
  --color-card color_cards/sky_azure_74B4E0.png \
  --ref-a work/ref_clips/ref_segA_640x352_107f.mp4 \
  --ref-b work/ref_clips/ref_segB_640x352_124f.mp4 \
  --seed-a 42 --seed-b 42 --pass1-only

# 第二步：一采过审后，去掉 --pass1-only 跑完整二采输出 222 帧 1280x704
python tools/run_ref2va_pipeline.py \
  --char-name my_oc \
  --char-sheet source/my_oc_3view.png \
  --color-card color_cards/sky_azure_74B4E0.png \
  --ref-a work/ref_clips/ref_segA_640x352_107f.mp4 \
  --ref-b work/ref_clips/ref_segB_640x352_124f.mp4 \
  --seed-a 42 --seed-b 42
```

### 4. RealESRGAN 4× 二次元超分调色 + 多角色合片
```bash
# 单角色 222 帧超分 + 清澈调色 + 补 12px 纯黑边得真 1920x1080
python tools/upscale_realesrgan_1080p.py \
  --input work/runs/my_oc/my_oc_222f_1280x704.mp4 \
  --model-pth /path/to/RealESRGAN_x4plus_anime_6B.pth \
  --output work/final/my_oc_1080p.mp4

# 多角色按「冷暖高反差交替」无缝拼接并混入连续 48kHz BGM
python tools/stitch_multi_char.py \
  --clips work/final/char1_warm_1080p.mp4 work/final/char2_cool_1080p.mp4 \
  --bgm source/bgm_48k.wav \
  --output work/final/not_a_sin_multi_1080p.mp4
```

---

## 版权与声明
- 本仓库代码、ComfyUI 工作流 JSON 与 Skill 文档采用 [MIT License](LICENSE) 开源。
- 仓库**不含任何原曲音频、原参考视频或第三方模型权重文件**；请自行合法获取参考素材与对应开源权重用于学习交流。
