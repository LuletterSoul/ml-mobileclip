# 导出视觉编码器 (256×256)
python tools/export_onnx.py --model fastvithd_opt --output fastvithd_opt.onnx

# 导出 512×512 + 动态空间维度
python tools/export_onnx.py --model fastvithd_opt --image-size 512 --dynamic-spatial --output fastvithd_opt_512.onnx

# 导出 + 验证精度一致性
python tools/export_onnx.py --model fastvithd_opt --output fastvithd_opt.onnx --validate

# 导出完整 CLIP 模型 (vision + text)
python tools/export_onnx.py --model fastvithd_opt --export-clip --clip-config mobileclip/configs/fastvithd_opt.json --output clip.onnx
