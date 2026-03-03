import cv2
import os  # 新增：处理路径/文件夹

# 摄像头RTSP流地址（注意空密码写法，之前确认是admin:@）
rtsp_url = "rtsp://admin:@192.168.1.10:554/stream1"

# 保存图片的目标路径（提前创建文件夹）
save_dir = "/home/nvidia/Downloads/HD/images"
# 关键：自动创建文件夹（不存在则创建，避免路径错误）
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"创建文件夹：{save_dir}")

# 打开流
cap = cv2.VideoCapture(rtsp_url)
cv2.namedWindow("eth camera", cv2.WINDOW_NORMAL)
cv2.resizeWindow("eth camera", 1280, 720)

# 验证是否打开成功
if not cap.isOpened():
    print("无法打开RTSP流")
else:
    print("流打开成功，开始读取帧")
    print("操作提示：按 q 退出，按 s 保存图片")
    i = 0  # 图片计数
    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取帧失败，退出循环")
            break
        
        # 显示帧
        cv2.imshow("eth camera", frame)
        
        # 核心修正：只调用一次waitKey，统一处理按键
        key = cv2.waitKey(1) & 0xFF  # 读取一次按键值
        if key == ord('q'):  # 按q退出
            break
        elif key == ord('s'):  # 按s保存图片
            # 拼接保存路径（f-string自动处理i的类型）
            img_path = os.path.join(save_dir, f"image_{i}.jpg")
            # 保存图片并获取返回值（判断是否成功）
            save_success = cv2.imwrite(img_path, frame)
            if save_success:
                print(f"✅ 成功保存图片：{img_path}")
                i += 1  # 只有保存成功才递增计数
            else:
                print(f"❌ 保存失败：{img_path}（检查路径权限/帧有效性）")

# 释放资源
cap.release()
cv2.destroyAllWindows()
print("程序退出，资源已释放")
