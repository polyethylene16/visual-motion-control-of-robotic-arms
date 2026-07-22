import onnx
from onnx import version_converter

TARGET_IR_VERSION = 8
TARGET_OPSET_VERSION = 10

model = onnx.load("/home/nvidia/Downloads/HD/HD_0701/Intergration/stereo_camera_calib/yrq/pose_estimation/cover_class.onnx")
# model.ir_version = TARGET_IR_VERSION
# model = version_converter.convert_version(model, TARGET_OPSET_VERSION)
# onnx.save(model, "cover_class_ir10.onnx")


# 加载模型
# model = onnx.load("cover_class.onnx")

# 转换为 IR 版本 8（对应 ONNX opset 版本）
# IR v8 通常对应 opset 14-15
converted_model = version_converter.convert_version(model, 14)  # 或 15

# 保存降级后的模型
onnx.save(converted_model, "cover_class_ir8.onnx")