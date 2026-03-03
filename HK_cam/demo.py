import cv2

def main():
    # ===== 请根据你的摄像头修改 =====
    IP = "192.168.1.64"
    USER = "admin"
    PWD = "12345"
    PORT = "554"
    # 海康主码流
    STREAM_PATH = "/h264/ch1/main/av_stream"
    # 大华常用
    # STREAM_PATH = "/cam/realmonitor?channel=1&subtype=0"
    # 通用ONVIF
    # STREAM_PATH = "/onvif1"
    # ================================
    
    rtsp_url = f"rtsp://{USER}:{PWD}@{IP}:{PORT}{STREAM_PATH}"
    
    # 使用FFMPEG后端，兼容性最好
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    
    # 减小缓冲区降低延迟（海康/大华实测有效）
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("❌ 连接失败，请检查：")
        print("  1. 摄像头IP是否同网段且能ping通")
        print("  2. 用户名/密码/端口/流路径是否正确")
        return
    
    print("✅ 正在拉流，按 'q' 退出...")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ 读取超时，尝试重连...")
            cap.release()
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            continue
        
        cv2.imshow("Camera Stream", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
