import cv2
import math
import numpy as np
import itertools
from scipy.spatial.distance import cdist

def hough_detect(image):
    # 灰度图转换
    if len(image.shape) == 3:
        gray = image.copy()
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 寻找轮廓
    ellipses = []
    result_img = image.copy()
    black = np.zeros_like(image)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary_BGR = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    # # 显示帧
    # scale_percent = 40  # 缩放比例
    # width = int(result_img.shape[1] * scale_percent / 100)
    # height = int(result_img.shape[0] * scale_percent / 100)
    # dim = (width, height)
    # resized = cv2.resize(binary_BGR, dim, interpolation=cv2.INTER_AREA)
    # cv2.imshow('Camera Stream', resized)
    # cv2.waitKey(0)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)
        if area < 8000 or area > 100000:
            continue
        
        try:
            # 拟合椭圆
            ellipse = cv2.fitEllipse(contour)
            (center_x, center_y), (width, height), angle = ellipse

            
            # # 在结果图像上绘制椭圆
            # color = (0, 255, 0)  # 绿色

            # info1 = f"{int(center_x):d} {int(center_y):d}"
            # info2 = f"{int(height):d} {int(width):d} {int(angle):d}"
            # cv2.ellipse(result_img, ellipse, color, 4)
            # cv2.circle(result_img, (int(center_x), int(center_y)), 5, (0, 0, 255), -1)
            # cv2.putText(result_img, info1, 
            #         (int(center_x) -200, int(center_y) - 100),
            #         cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2,cv2.LINE_AA)
            # cv2.putText(result_img, info2, 
            #         (int(center_x) -200, int(center_y) - 40),
            #         cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2,cv2.LINE_AA)
            
            # # 显示帧
            # scale_percent = 40  # 缩放比例
            # dim = (int(result_img.shape[1] * scale_percent / 100), int(result_img.shape[0] * scale_percent / 100))
            # resized = cv2.resize(result_img, dim, interpolation=cv2.INTER_AREA)
            # cv2.imshow('Camera Stream', resized)
            # cv2.waitKey(1)

            
            # 过滤长宽比不符合要求的椭圆
            aspect_ratio = height / width if height > width else width / height
            if aspect_ratio < 0.5 or aspect_ratio > 2:
                continue
            
            #计算计算拟合重合度
            mask_ellipse= np.zeros(binary.shape[:2], dtype=np.uint8)
            cv2.ellipse(mask_ellipse, ellipse, 255, -1)
            mask_contour = np.zeros(binary.shape[:2], dtype=np.uint8)
            cv2.drawContours(mask_contour, [contour], 0, 255, -1)
            
            intersection = cv2.bitwise_and(mask_ellipse, mask_contour)
            union = cv2.bitwise_or(mask_ellipse, mask_contour)
            intersection_area = np.sum(intersection > 0)
            union_area = np.sum(union > 0)
            
            if union_area == 0:
                continue
            iou = intersection_area / union_area
            if iou <= 0.9:  # IOU阈值
                continue
            
            ellipses.append(ellipse)

        except:
            # 如果拟合失败，跳过
            continue

    combo_True = ()
    combinations = itertools.combinations(ellipses, 3)
    for combo in combinations:
        combo_center = [combo[0][0], combo[1][0], combo[2][0]]
        combo_width = [combo[0][1][1], combo[1][1][1], combo[2][1][1]]
        combo_width.sort()

        if combo_width[2] <= 1.1 * combo_width[1] and combo_width[1] >= 1.5 * combo_width[0]:
            pass
        else:
            continue
        
        distances = cdist(np.array(combo_center), np.array(combo_center))
        distances = [distances[0][1], distances[0][2], distances[1][2]]
        
        if distances[0] <= 2 * combo_width[2] and distances[1] <= 2 * combo_width[2] and distances[2] <= 2 * combo_width[2]: 
            combo_True = combo
            break
        
    if combo_True != ():
        for combo_ellipse in combo_True:
            # 在结果图像上绘制椭圆
            color = (0, 255, 0)  # 绿色
            (center_x, center_y), (width, height), angle = combo_ellipse

            info1 = f"{int(center_x):d} {int(center_y):d} {int(angle):d}"
            info2 = f"{int(height):d} {int(width):d}"
            cv2.ellipse(result_img, combo_ellipse, color, 4)
            cv2.circle(result_img, (int(center_x), int(center_y)), 5, (0, 0, 255), -1)
            cv2.putText(result_img, info1, 
                    (int(center_x) -200, int(center_y) - 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2,cv2.LINE_AA)
            cv2.putText(result_img, info2, 
                    (int(center_x) -200, int(center_y) - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2,cv2.LINE_AA)
    else:
        pass
    
    # 显示帧
    scale_percent = 40  # 缩放比例
    dim = (int(result_img.shape[1] * scale_percent / 100), int(result_img.shape[0] * scale_percent / 100))
    resized = cv2.resize(result_img, dim, interpolation=cv2.INTER_AREA)
    cv2.imshow('Camera Stream', resized)
    cv2.waitKey(1)

    return result_img

        
    