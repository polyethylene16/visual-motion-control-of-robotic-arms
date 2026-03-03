import cv2
import numpy as np

class ArucoDetectorClass:
    def __init__(self, dictionary_type=cv2.aruco.DICT_4X4_50):
        """
        初始化ArUco检测器
        
        参数:
            dictionary_type: ArUco字典类型
                常用选项:
                - cv2.aruco.DICT_4X4_50
                - cv2.aruco.DICT_4X4_100
                - cv2.aruco.DICT_4X4_250
                - cv2.aruco.DICT_4X4_1000
                - cv2.aruco.DICT_5X5_50
                - cv2.aruco.DICT_5X5_100
                - cv2.aruco.DDICT_6X6_100ICT_5X5_250
                - cv2.aruco.DICT_5X5_1000
                - cv2.aruco.DICT_6X6_50
                - cv2.aruco.DICT_6X6_100
                - cv2.aruco.DICT_6X6_250
                - cv2.aruco.DICT_6X6_1000
                - cv2.aruco.DICT_7X7_50
                - cv2.aruco.DICT_7X7_100
                - cv2.aruco.DICT_7X7_250
                - cv2.aruco.DICT_7X7_1000
                - cv2.aruco.DICT_ARUCO_ORIGINAL
        """
        self.dictionary_type = dictionary_type
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_type)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        
    def detect(self, image, draw=True):
        """
        检测图像中的ArUco标记
        
        参数:
            image: 输入图像（可以是BGR或灰度图）
            draw: 是否在图像上绘制检测结果
            
        返回:
            result: 处理后的图像
            corners: 检测到的角点列表
            ids: 检测到的ID列表
            centers: 标记中心点列表
        """
        # 确保图像是灰度图
        if len(image.shape) == 3:
            gray = image.copy()
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 检测标记
        corners, ids, rejected = self.detector.detectMarkers(gray)
        
        # image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        # result_image = image.copy()
        centers = []

        print(ids)
        
        if ids is not None:
            if draw:
                # 绘制检测到的标记
                result_image = cv2.aruco.drawDetectedMarkers(image, corners, ids)

            
            # 计算每个标记的中心点
            for i, corner in enumerate(corners):
                # 角点格式: [[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]]
                corner_points = corner[0]
                center_x = int(np.mean(corner_points[:, 0]))
                center_y = int(np.mean(corner_points[:, 1]))
                centers.append((center_x, center_y))
                
                if draw:
                    # 绘制中心点
                    # cv2.circle(result_image, (center_x, center_y), 5, (0, 255, 0), -1)

                    for j, (x, y) in enumerate(corner_points):
                        # 绘制角点
                        cv2.circle(result_image, (int(x), int(y)), 10, (0, 255, 0), -1)  # 红色角点
                        coord_text = f"({int(x)}, {int(y)})"
                        if j == 0:
                            cv2.putText(result_image, coord_text,
                                    (int(x) - 80, int(y) + 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        elif j == 1:
                            cv2.putText(result_image, coord_text,
                                    (int(x) - 150, int(y) + 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        elif j == 2:
                            cv2.putText(result_image, coord_text,
                                    (int(x) - 150, int(y) - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        else:
                            cv2.putText(result_image, coord_text,
                                    (int(x) - 80, int(y) - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)    
                    
                    # 绘制边界框
                    cv2.polylines(result_image, [corner_points.astype(int)], 
                                 True, (255, 0, 0), 2)
                    
                    # 显示ID和坐标
                    # text = f"ID: {ids[i][0]} ({center_x}, {center_y})"
                    # text = f"ID: {ids[i][0]}"
                    # cv2.putText(result_image, text, 
                    #            (center_x + 20, center_y - 10), 
                    #            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)
        
        # return result_image, corners, ids, centers
    
    def get_marker_info(self, corners, ids):
        """
        获取标记的详细信息
        """
        if ids is None:
            return []
        
        info_list = []
        for i, (corner, marker_id) in enumerate(zip(corners, ids)):
            corner_points = corner[0]
            
            # 计算中心点
            center_x = np.mean(corner_points[:, 0])
            center_y = np.mean(corner_points[:, 1])
            
            # 计算大小
            width = np.linalg.norm(corner_points[0] - corner_points[1])
            height = np.linalg.norm(corner_points[1] - corner_points[2])
            
            # 计算方向（使用第一条边）
            direction_vector = corner_points[1] - corner_points[0]
            angle = np.degrees(np.arctan2(direction_vector[1], direction_vector[0]))
            
            info = {
                'id': marker_id[0],
                'center': (center_x, center_y),
                'corners': corner_points,
                'size': (width, height),
                'angle': angle
            }
            info_list.append(info)
        
        return info_list