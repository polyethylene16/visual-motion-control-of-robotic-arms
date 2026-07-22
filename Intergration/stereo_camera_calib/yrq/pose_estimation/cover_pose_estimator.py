import numpy as np
import pyorbbecsdk as ob
from Intergration.stereo_camera_calib.yrq.pose_estimation.run_onnx import YOLOv5, filter_box
from Intergration.stereo_camera_calib.yrq.pose_estimation.pix_2_base import get_3D_pose_one, get_3D_pose_rpy, get_6D_pose
from Intergration.stereo_camera_calib.yrq.pose_estimation.utils import frame_to_bgr_image, get_inner_rectangle
from Intergration.stereo_camera_calib.yrq.pose_estimation.coutour_detect import detect_charging_port_cover
from datetime import datetime
import cv2
import argparse

CLASSES = ['cover_closed', 'cover_open']
def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x_off", type = float, default=90.096, help="x方向补偿")
    parser.add_argument("--y_off", type = float, default=49.627, help="y方向补偿")
    parser.add_argument("--z_off", type = float, default=-292.754, help="z方向补偿")
    parser.add_argument("--rx_off", type = float, default=-0.801, help="rx方向补偿")
    parser.add_argument("--ry_off", type = float, default=-6.884, help="ry方向补偿")
    parser.add_argument("--rz_off", type = float, default=-3.470, help="rz方向补偿")
    return parser.parse_args()

class CoverPoseEstimator:
    def __init__(self, onnx_path=None):
        self.onnx_path = onnx_path
        self.pipeline = None
        self.config = None
        self.model = None

        # 1. 模型初始化
        self.model_init()
        # 2. 相机初始化
        self.camera_init()

    def model_init(self):
        # 模型实例化
        self.model = YOLOv5(self.onnx_path)
        print(datetime.now().strftime("%H:%M:%S.%f"), "充电口盖检测模型初始化成功")

    def camera_init(self):
        # 设置激光功率
        ctx = ob.Context()
        device_list = ctx.query_devices()
        device = device_list.get_device_by_index(0)
        device.set_int_property(ob.OBPropertyID.OB_PROP_LASER_POWER_LEVEL_CONTROL_INT, 1)
        # 1. 创建Pipeline
        self.pipeline = ob.Pipeline()
        self.config = ob.Config()

        # 2. 配置彩色图像流
        color_profile_list = self.pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        # color_profile = color_profile_list.get_video_stream_profile(1280, 800, ob.OBFormat.MJPG, 30)
        color_profile = color_profile_list.get_video_stream_profile(1280, 720, ob.OBFormat.MJPG, 5)

        self.config.enable_stream(color_profile)
        print(f"已配置彩色流: {color_profile.get_width()}x{color_profile.get_height()}, "
              f"格式: {color_profile.get_format()}, {color_profile.get_fps()}fps")
        
        # 3. 配置深度图像流
        depth_profile_list = self.pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        # depth_profile = depth_profile_list.get_video_stream_profile(1280, 800, ob.OBFormat.Y16, 30)
        depth_profile = depth_profile_list.get_video_stream_profile(1280, 720, ob.OBFormat.Y16, 5)
        self.config.enable_stream(depth_profile)
        print(f"已配置深度流: {depth_profile.get_width()}x{depth_profile.get_height()}, "
              f"格式: {depth_profile.get_format()}, {depth_profile.get_fps()}fps")
        
        # 4. 设置对齐模式
        self.config.set_align_mode(ob.OBAlignMode.SW_MODE)
        print("对齐模式设置为软件对齐")
        print(datetime.now().strftime("%H:%M:%S.%f"), "双目相机初始化配置成功")
    
    def pose_estimation(self):
        """双目相机拉流并估计充电口盖位姿"""

        try:
            # 1. 启动流水线
            self.pipeline.start(self.config)
            print(datetime.now().strftime("%H:%M:%S.%f"), "双目相机启动成功，开始采集数据...")
            while True:
                # 2. 获取彩色图像和深度图像
                frames = self.pipeline.wait_for_frames(1000)
                if frames is None:
                    print("双目相机等待帧超时")
                    continue

                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if color_frame is not None:
                    color_frame = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
                    color_image = cv2.imdecode(color_frame, cv2.IMREAD_COLOR)

                if depth_frame is not None:
                    depth_image = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                    depth_image = depth_image.reshape((depth_frame.get_height(), depth_frame.get_width()))

                # 3. 执行轮廓检测
                if (color_frame is not None) and (depth_frame is not None):
                    height, width = color_image.shape[:2]
                    try:
                        _left, _right, _top, _bottom = detect_charging_port_cover(color_image)
                    except:
                        return

                    if _left== width:
                        _left -= 1
                    if _right== width:
                        _right -= 1

                    pts_pixel = [(_left, _top), (_left, _bottom), (_right, _top), (_right, _bottom)]
                    cv2.rectangle(color_image, pts_pixel[0], pts_pixel[-1], (255, 255, 0), 2)
                    pts_pixel_m = get_inner_rectangle(pts_pixel, 0.4)
                    pts_pixel_s = get_inner_rectangle(pts_pixel, 0.2)

                    center_x = (_left + _right) / 2 
                    center_y = (_top + _bottom) / 2 

                    depth_center = self.get_depth(depth_image, center_x, center_y)
                    cv2.circle(color_image, (int(center_x), int(center_y)), radius=5, color=(0, 0, 255), thickness=-1)
                    print(f"[充电口盖中心深度值]: {depth_center}mm")

                    pts_pixel_all = pts_pixel_m + pts_pixel_s
                    pts_pixel_all.append((center_x, center_y))
                    depths = []
                    pts_pixels = []
                    for i in range(len(pts_pixel_all)):
                        depth = self.get_depth(depth_image, pts_pixel_all[i][0], pts_pixel_all[i][1])
                        if depth > 0:
                            pts_pixels.append(pts_pixel_all[i])
                            depths.append(depth)

                    cover_pose = [0, 0, 0, 0, 0, 0]
                    if depth_center > 0:
                        cover_pose_6D = get_6D_pose(pts_pixels, depths)
                        print("6D位姿估计结果: ", cover_pose_6D)

                        cover_pose_t = get_3D_pose_one(center_x, center_y, depth_center)
                        # print("3D位姿估计结果: ", cover_pose_t)
                        cover_pose[:3] = [cover_pose_t[0][0], cover_pose_t[1][0], cover_pose_t[2][0]]
                        print(f"双目相机估计[有效]")
                        # return cover_pose
                        return cover_pose_6D
                    else:
                        print(f"双目相机估计[无效]")
                        return
                #     cv2.imshow("Color", color_image)
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break
        finally:
            # 释放所有资源
            self.release_resources()

    def pose_estimation_yolo(self):
        # 双目相机拉流并检测口盖是否打开

        try:
            # 1. 启动流水线
            self.pipeline.start(self.config)
            print(datetime.now().strftime("%H:%M:%S.%f"), "双目相机启动成功，开始采集数据...")
            while True:
                # 2. 获取彩色图像和深度图像
                frames = self.pipeline.wait_for_frames(1000)
                if frames is None:
                    print("双目相机等待帧超时")
                    continue

                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if color_frame is not None:
                    color_frame_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
                    color_image = cv2.imdecode(color_frame_data, cv2.IMREAD_COLOR)
                    
                    # 处理深度图像
                    depth_image = None
                    if depth_frame is not None:
                        depth_image = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                        depth_image = depth_image.reshape((depth_frame.get_height(), depth_frame.get_width()))

                    # 3. 执行模型推理
                    output, _ = self.model.inference(color_image)
                    
                    outbox = filter_box(output, 0.5, 0.5)
                    height, width = color_image.shape[:2]
                    scale_h = height / 640
                    scale_w = width / 640

                    # if outbox.shape[0] == 1:
                    
                    if outbox.shape[0] >= 1:  # 检测到1个或多个目标
                        # 处理多个检测框的情况
                        if outbox.shape[0] == 1:
                            outbox = np.expand_dims(np.squeeze(outbox), axis=0)
                        
                        # 遍历每个检测到的目标
                        for idx, detection in enumerate(outbox):
                            left, top, right, bottom = detection[:4].astype(np.int32)
                            confidence = detection[4]
                            class_id = int(detection[5])  # 获取类别ID: 0-关闭, 1-打开
                            
                            # 根据类别ID获取类别名称
                            if class_id < len(CLASSES):
                                class_name = CLASSES[class_id]
                            else:
                                class_name = f'unknown_class_{class_id}'
                            
                            # 为不同类别设置不同颜色的检测框
                            if class_name == 'cover_open':  # 打开状态
                                return True
                                box_color = (0, 255, 0)  # 绿色
                                text_color = (0, 255, 0)  # 绿色文字
                                status_text = "OPEN"
                            elif class_name == 'cover_closed':  # cover_closed 关闭状态
                                return False
                                box_color = (0, 0, 255)  # 红色
                                text_color = (0, 0, 255)  # 红色文字
                                status_text = "CLOSED"
                            else:
                                # pass
                                return
                            
                            # 将坐标缩放到原始图像尺寸
                            _top = int(top * scale_h)
                            _bottom = int(bottom * scale_h)
                            _left = int(left * scale_w)
                            _right = int(right * scale_w)
                            
                            # 边界检查
                            if _left >= width:
                                _left = width - 1
                            if _right >= width:
                                _right = width - 1
                            if _top >= height:
                                _top = height - 1
                            if _bottom >= height:
                                _bottom = height - 1
                            
                            # 确保坐标有效
                            _left = max(0, _left)
                            _top = max(0, _top)
                            _right = min(width - 1, _right)
                            _bottom = min(height - 1, _bottom)
                            
                            # 计算中心点坐标
                            center_x = (_left + _right) / 2 
                            center_y = (_top + _bottom) / 2
                            
                            # 获取深度值
                            depth_center = 0
                            if depth_image is not None:
                                try:
                                    depth_center = self.get_depth(depth_image, center_x, center_y)
                                except Exception as e:
                                    print(f"获取深度值失败: {e}")
                                    depth_center = 0
                            
                            # 绘制检测框（使用不同颜色）
                            cv2.rectangle(color_image, (_left, _top), (_right, _bottom), box_color, 2)
                            
                            # 绘制中心点
                            cv2.circle(color_image, (int(center_x), int(center_y)), radius=5, color=(0, 0, 255), thickness=-1)
                            
                            # 准备显示的文本：状态 + 类别 + 置信度 + 深度信息
                            if depth_center > 0:
                                if class_name == 'cover_open':
                                    label_text = f'{status_text} {confidence:.2f} | {depth_center:.1f}mm'
                                else:
                                    label_text = f'{status_text} {confidence:.2f} | {depth_center:.1f}mm'
                            else:
                                if class_name == 'cover_open':
                                    label_text = f'{status_text} {confidence:.2f} | depth: N/A'
                                else:
                                    label_text = f'{status_text} {confidence:.2f} | depth: N/A'
                            
                            # 计算文本大小以绘制背景矩形
                            (label_width, label_height), baseline = cv2.getTextSize(
                                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                            )
                            
                            # 绘制文本背景矩形（在检测框上方）
                            bg_top = _top - label_height - 5
                            if bg_top < 0:  # 如果上方空间不足，显示在框内
                                bg_top = _top
                                text_y = _top + label_height
                            else:
                                text_y = _top - 5
                            
                            cv2.rectangle(
                                color_image,
                                (_left, bg_top),
                                (_left + label_width, bg_top + label_height + 5),
                                (0, 0, 0),  # 黑色背景
                                -1  # 填充
                            )
                            
                            # 在检测框上方绘制类别、置信度和深度信息
                            cv2.putText(
                                color_image,
                                label_text,
                                (_left, text_y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                text_color,  # 使用类别对应的颜色
                                2
                            )
                            
                            if depth_center > 0:
                               
                                print(f"[目标{idx+1}] 状态: {status_text}, 类别: {class_name}, 置信度: {confidence:.2f}, "
                                    f"深度: {depth_center:.1f}mm")
                                
                                # 如果检测到打开状态，可以在这里添加额外处理
                                if class_name == 'cover_open':
                                    print(f"充电口盖处于打开状态!")
                                else:
                                    print(f"充电口盖处于关闭状态!")

                            else:
                                print(f"[目标{idx+1}] 状态: {status_text}, 类别: {class_name}, 置信度: {confidence:.2f}, "
                                    f"深度值无效，无法计算位姿")
                            
                        cv2.imshow("Color", color_image)
                    else:
                        print(f"未检测到充电口盖")
                        # 在图像上显示"未检测到目标"的文字
                        # cv2.putText(
                        #     color_image,
                        #     "No charging port cover detected",
                        #     (50, 50),
                        #     cv2.FONT_HERSHEY_SIMPLEX,
                        #     1,
                        #     (0, 0, 255),
                        #     2
                        # )
                        # cv2.imshow("Color", color_image)
                        
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break
        except Exception as e:
            print(f"发生异常: {e}")
        finally:
            # 释放所有资源
            self.release_resources()
    
    def run_pose_estimation_with_view(self, display_scale=0.75, inference_interval=10):
    # 双目相机拉流，持续可视化 RGB 和深度图。
    # 集成 YOLO 口盖状态检测（降低推理频率，每 inference_interval 帧推理一次），
    # 只有状态为 'closed' 时才进行轮廓检测和位姿估计。
    # 按键：M 切换 2D/3D 深度渲染，C 切换色图，Q 退出。

        # 深度渲染状态（类成员变量，跨帧保持）
        if not hasattr(self, '_depth_use_3d'):
            self._depth_use_3d = True
        if not hasattr(self, '_depth_cmap_index'):
            self._depth_cmap_index = 0
        if not hasattr(self, '_depth_colormaps'):
            self._depth_colormaps = [
                (cv2.COLORMAP_JET, "JET"),
                (cv2.COLORMAP_TURBO, "TURBO"),
                (cv2.COLORMAP_VIRIDIS, "VIRIDIS"),
                (cv2.COLORMAP_MAGMA, "MAGMA"),
                (cv2.COLORMAP_INFERNO, "INFERNO"),
                (cv2.COLORMAP_BONE, "BONE"),
                (cv2.COLORMAP_OCEAN, "OCEAN"),
                (-1, "GRAY"),
            ]

        MIN_DEPTH_MM = 100
        MAX_DEPTH_MM = 5000

        # 帧计数与缓存状态
        frame_count = 0
        cached_status = "unknown"          # 默认状态
        cached_cover_detected = False

        try:
            self.pipeline.start(self.config)
            print(datetime.now().strftime("%H:%M:%S.%f"), "双目相机启动成功，开始采集数据...")

            while True:
                frames = self.pipeline.wait_for_frames(1000)
                if frames is None:
                    print("等待帧超时")
                    continue

                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if color_frame is None or depth_frame is None:
                    continue

                # ---- 读取彩色图 ----
                color_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
                color_image = cv2.imdecode(color_data, cv2.IMREAD_COLOR)

                # ---- 读取深度图（原始 uint16 和 毫米浮点） ----
                depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                depth_image = depth_data.reshape((depth_frame.get_height(), depth_frame.get_width()))
                scale = depth_frame.get_depth_scale()
                depth_mm = depth_image.astype(np.float32) * scale

                height, width = color_image.shape[:2]

                # =====================================================
                # 1.  YOLO 状态检测（每隔 inference_interval 帧执行一次）
                # =====================================================
                frame_count += 1
                if frame_count % inference_interval == 0:
                    try:
                        output, _ = self.model.inference(color_image)
                        outbox = filter_box(output, 0.5, 0.5)
                        if outbox.shape[0] >= 1:
                            detection = outbox[0] if outbox.shape[0] == 1 else outbox[0]
                            class_id = int(detection[5])
                            if class_id < len(CLASSES):
                                class_name = CLASSES[class_id]
                                if class_name == 'cover_open':
                                    cached_status = "OPEN"
                                    cached_cover_detected = True
                                elif class_name == 'cover_closed':
                                    cached_status = "CLOSED"
                                    cached_cover_detected = True
                                else:
                                    cached_status = class_name
                                    cached_cover_detected = False
                            else:
                                cached_status = f"id_{class_id}"
                                cached_cover_detected = False
                        else:
                            cached_status = "no cover"
                            cached_cover_detected = False
                    except Exception as e:
                        print("YOLO 推理异常:", e)
                        cached_status = "error"
                        cached_cover_detected = False

                # 使用缓存状态
                status_text = cached_status
                cover_detected = cached_cover_detected

                # =====================================================
                # 2.  轮廓检测 + 位姿估计（仅当状态为 CLOSED 时执行）
                # =====================================================
                detected = False
                center_x = center_y = None
                depth_center = 0

                if status_text == "CLOSED":
                # if True:
                    try:
                        _left, _right, _top, _bottom = detect_charging_port_cover(color_image)
                        detected = True
                    except Exception as e:
                        print("轮廓检测异常:", e)
                        detected = False

                    if detected:
                        if _left == width:   _left -= 1
                        if _right == width:  _right -= 1

                        pts_pixel = [(_left, _top), (_left, _bottom), (_right, _top), (_right, _bottom)]
                        cv2.rectangle(color_image, pts_pixel[0], pts_pixel[-1], (255, 255, 0), 2)

                        pts_pixel_m = get_inner_rectangle(pts_pixel, 0.4)
                        pts_pixel_s = get_inner_rectangle(pts_pixel, 0.2)

                        center_x = (_left + _right) / 2
                        center_y = (_top + _bottom) / 2

                        depth_center = self.get_depth(depth_image, center_x, center_y)
                        cv2.circle(color_image, (int(center_x), int(center_y)), radius=5, color=(0, 0, 255), thickness=-1)

                        # 位姿估计（仅打印）
                        pts_pixel_all = pts_pixel_m + pts_pixel_s
                        pts_pixel_all.append((center_x, center_y))
                        depths = []
                        pts_pixels = []
                        for i in range(len(pts_pixel_all)):
                            d = self.get_depth(depth_image, pts_pixel_all[i][0], pts_pixel_all[i][1])
                            if d > 0:
                                pts_pixels.append(pts_pixel_all[i])
                                depths.append(d)

                        if depth_center > 0:
                            cover_pose_6D = get_6D_pose(pts_pixels, depths)
                            print("6D位姿估计: ", cover_pose_6D)
                            cover_pose_t = get_3D_pose_one(center_x, center_y, depth_center)
                            print("3D位姿(平移):", [cover_pose_t[0][0], cover_pose_t[1][0], cover_pose_t[2][0]])
                            print("位姿有效")
                        else:
                            print("位姿无效")

                # =====================================================
                # 3.  在 RGB 图上叠加信息（中心深度 + 动态状态）
                # =====================================================
                if detected and depth_center > 0:
                    center_depth = depth_center
                else:
                    cy, cx = height//2, width//2
                    center_depth = depth_mm[cy, cx] if depth_mm[cy, cx] > 0 else 0

                text_depth = f"Depth: {center_depth:.1f} mm" if center_depth > 0 else "Depth: invalid"
                cv2.putText(color_image, text_depth, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                status_display = f"Status: {status_text}"
                if status_text == "CLOSED":
                    color_status = (0, 255, 0)      # 绿色
                elif status_text == "OPEN":
                    color_status = (0, 0, 255)      # 红色
                else:
                    color_status = (255, 255, 255)  # 白色
                cv2.putText(color_image, status_display, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_status, 2)

                # =====================================================
                # 4.  深度图高级渲染（不变）
                # =====================================================
                depth_clipped = np.clip(depth_mm, MIN_DEPTH_MM, MAX_DEPTH_MM)
                if self._depth_use_3d:
                    # 3D 渲染
                    depth_norm = (depth_clipped - MIN_DEPTH_MM) / (MAX_DEPTH_MM - MIN_DEPTH_MM)
                    depth_gamma = np.power(depth_norm, 0.8)
                    depth_8bit = (depth_gamma * 255).astype(np.uint8)
                    grad_x = cv2.Scharr(depth_8bit, cv2.CV_32F, 1, 0)
                    grad_y = cv2.Scharr(depth_8bit, cv2.CV_32F, 0, 1)
                    mag = cv2.magnitude(grad_x, grad_y) + 1.0
                    lighting = -0.707 * (grad_x + grad_y) / mag
                    lighting = lighting * 0.15 + 0.85
                    np.clip(lighting, 0.7, 1.0, out=lighting)
                    cmap, cmap_name = self._depth_colormaps[self._depth_cmap_index]
                    if cmap == -1:
                        depth_colored = cv2.cvtColor(depth_8bit, cv2.COLOR_GRAY2BGR)
                    else:
                        depth_colored = cv2.applyColorMap(depth_8bit, cmap)
                    depth_colored = (depth_colored * lighting[..., np.newaxis]).astype(np.uint8)
                    mode_label = "3D"
                else:
                    # 2D 渲染
                    depth_clipped = np.where(depth_clipped > MIN_DEPTH_MM, depth_clipped, 0)
                    depth_norm = cv2.normalize(depth_clipped, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    cmap, cmap_name = self._depth_colormaps[self._depth_cmap_index]
                    if cmap == -1:
                        depth_colored = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2BGR)
                    else:
                        depth_colored = cv2.applyColorMap(depth_norm, cmap)
                    mode_label = "2D"

                # 深度图装饰（角标、范围、中心距离）
                h, w = depth_colored.shape[:2]
                clen = 20
                ccol = (200,200,200)
                for pts in [(5,5,5+clen,5), (5,5,5,5+clen),
                            (w-6,5,w-6-clen,5), (w-6,5,w-6,5+clen),
                            (5,h-6,5+clen,h-6), (5,h-6,5,h-6-clen),
                            (w-6,h-6,w-6-clen,h-6), (w-6,h-6,w-6,h-6-clen)]:
                    cv2.line(depth_colored, (pts[0], pts[1]), (pts[2], pts[3]), ccol, 1)
                cv2.putText(depth_colored, f"{MIN_DEPTH_MM}-{MAX_DEPTH_MM} mm",
                            (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                label = f"{mode_label} - {cmap_name}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.putText(depth_colored, label, (w-label_size[0]-8, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cy, cx = depth_mm.shape[0]//2, depth_mm.shape[1]//2
                center_dist = depth_mm[cy, cx]
                in_range = MIN_DEPTH_MM <= center_dist <= MAX_DEPTH_MM
                dist_label = f"{center_dist:.0f} mm" if in_range else "out of range"
                cv2.circle(depth_colored, (cx, cy), 5, (255,255,255), -1)
                cv2.putText(depth_colored, dist_label, (cx+8, cy+6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                # ---- 缩放显示 ----
                if display_scale != 1.0:
                    new_w = int(width * display_scale)
                    new_h = int(height * display_scale)
                    color_image = cv2.resize(color_image, (new_w, new_h))
                    depth_colored = cv2.resize(depth_colored, (new_w, new_h))

                cv2.imshow("RGB View", color_image)
                cv2.imshow("Depth View", depth_colored)

                # ---- 键盘控制 ----
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('m') or key == ord('M'):
                    self._depth_use_3d = not self._depth_use_3d
                    print("深度模式 →", "3D" if self._depth_use_3d else "2D")
                elif key == ord('c') or key == ord('C'):
                    self._depth_cmap_index = (self._depth_cmap_index + 1) % len(self._depth_colormaps)
                    print("色图 →", self._depth_colormaps[self._depth_cmap_index][1])

        finally:
            self.release_resources()
            cv2.destroyAllWindows()
            

    def get_depth(self,depth_img, x, y):
        """从深度图数组中获取 (x, y) 处的深度值"""
        h, w = depth_img.shape[:2]
        if not (0 <= x  < w and 0 <= y < h):
            raise ValueError(f"坐标 ({x}, {y}) 超出图像范围 (宽{w}, 高{h})")
        return depth_img[int(y), int(x)]  # 注意: numpy索引为 [行, 列]
    
    def release_resources(self):
        """释放所有资源"""
        # print(datetime.now().strftime("%H:%M:%S.%f"), "开始释放资源...")
        
        # 1. 停止并关闭相机 pipeline
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception as e:
                print(f"关闭相机 pipeline 时出错: {e}")
        # print(datetime.now().strftime("%H:%M:%S.%f"), "双目相机资源释放完成")

    def __del__(self):
        """析构函数，确保资源被释放"""
        self.release_resources()

if __name__ == "__main__":
    cover_pose_estimator = CoverPoseEstimator()
    # cover_pose = cover_pose_estimator.pose_estimation_yolo()
    # cover_pose = cover_pose_estimator.pose_estimation()
    # print(f"cover pose: {cover_pose}")
    cover_pose_estimator.run_pose_estimation_with_view()