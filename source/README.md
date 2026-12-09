# `source/` 目录说明

出于版权与仓库体积限制，本目录不包含原曲音频、参考舞蹈视频或角色原画。运行前请自行准备并放入：

1. `source/ref_dance.mp4`：动作参考视频（至少 222 帧 / 9.25s，供 `tools/prep_reference.py` 生成 640×352 无水印 A/B 切片）。
2. `source/<char>_3view.png`：你的角色硬边赛璐璐三视图（`<Picture 1>`，干净背景、无杂物）。
3. `source/bgm_48k.wav`：最终合片使用的 48kHz 立体声 BGM（供 `tools/stitch_multi_char.py` 混音）。
