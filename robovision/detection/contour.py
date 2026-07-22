import cv2
import logging
import time
import numpy as np
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


def extract_candidates(img: np.ndarray):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = img_gray.shape

    img_blur = cv2.GaussianBlur(img_gray, (15, 15), 0)

    # CLAHE增强
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    img_enhanced = clahe.apply(img_blur)

    # 二值化
    ret, thresh = cv2.threshold(img_enhanced, 180, 255, cv2.THRESH_BINARY_INV)

    # 形态学操作
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    kernel_opening = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel_opening)

    # 轮廓检测和椭圆拟合
    ellipses = []
    contours, _ = cv2.findContours(opening, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # cv2.imwrite("output/img_crop.jpg",img)
    # cv2.imwrite("output/opening.jpg",opening)
    # cv2.imwrite("output/closing.jpg",closing)
    # cv2.imwrite("output/thresh.jpg",thresh)

    for contour in contours:
        if len(contour) < 5:
            continue

        ellipse = cv2.fitEllipse(contour)
        (_, _), (major_axis, minor_axis), _ = ellipse

        area_contour = cv2.contourArea(contour)
        if area_contour < 0.021 * H * W:
            continue

        area_ellipse = np.pi * (major_axis / 2) * (minor_axis / 2)
        area_ratio = area_contour / area_ellipse
        shape_ratio = min(major_axis, minor_axis) / max(major_axis, minor_axis)

        if not (0.85 < area_ratio < 1.15 and shape_ratio > 0.7):
            continue

        aspect_ratio = major_axis / minor_axis if minor_axis != 0 else 0
        if aspect_ratio < 0.5 or aspect_ratio > 2.0:
            continue

        # IOU检查
        mask_ellipse = np.zeros_like(thresh, dtype=np.uint8)
        cv2.ellipse(mask_ellipse, ellipse, 255, -1)
        mask_contour = np.zeros_like(thresh, dtype=np.uint8)
        cv2.drawContours(mask_contour, [contour], 0, 255, -1)

        intersection = cv2.bitwise_and(mask_ellipse, mask_contour)
        union = cv2.bitwise_or(mask_ellipse, mask_contour)
        intersection_area = np.sum(intersection > 0)
        union_area = np.sum(union > 0)

        if union_area == 0:
            continue

        iou = intersection_area / union_area
        if iou <= 0.95:
            continue

        ellipses.append(ellipse)

    # 筛选直流端口
    result_ellipses = filter_dc_ports(ellipses)

    return result_ellipses


def filter_dc_ports(ellipses: List) -> List:

    results = []
    n = len(ellipses)

    if n < 2:
        return results

    for i in range(n):
        for j in range(i + 1, n):
            (x1, y1), (w1, h1), a1 = ellipses[i]
            (x2, y2), (w2, h2), a2 = ellipses[j]

            # 尺寸比例检查
            w_rate = w1 / w2
            h_rate = h1 / h2
            if not (0.9 < w_rate < 1.1 and 0.9 < h_rate < 1.1):
                continue

            # 距离检查
            point1 = np.array([x1, y1])
            point2 = np.array([x2, y2])
            distance = np.linalg.norm(point1 - point2)

            wd_ratio = (w1 + w2) / (distance * 2)
            hd_ratio = (h1 + h2) / (distance * 2)

            if not (0.9 * 0.2088 < wd_ratio < 2.2 * 0.2088 and
                    0.9 * 0.2088 < hd_ratio < 2.2 * 0.2088):
                continue

            # 按x坐标排序
            if x1 < x2:
                results.append([ellipses[i], ellipses[j]])
            else:
                results.append([ellipses[j], ellipses[i]])

    return results

def extract_candidates_fallback(img: np.ndarray) -> List:
    """
    Fallback: detects DC pin contours via bilateral + adaptive-Canny pipeline,
    then fits ellipses from cv2.minAreaRect (tangent to the rotated bounding
    rectangle) for robustness against contour noise.

    Returns the same format as extract_candidates:
        [[ellipse_left, ellipse_right], ...]
    where each ellipse is ((cx, cy), (major, minor), angle).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]

    # 1. bilateral filter
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)

    # 2. adaptive Canny
    median_val = float(np.median(blurred))
    low_thresh = int(max(0, 0.5 * median_val))
    high_thresh = int(min(255, 1.5 * median_val))
    edges = cv2.Canny(blurred, low_thresh, high_thresh)

    # 3. morphological close
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 4. find contours (RETR_CCOMP separates external / hole contours)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    ext_contours = []
    hole_contours = []
    if hierarchy is not None and len(contours) > 0:
        hierarchy = hierarchy[0]
        for i, cnt in enumerate(contours):
            if hierarchy[i][3] == -1:
                ext_contours.append(cnt)
            else:
                hole_contours.append(cnt)
    else:
        ext_contours = list(contours)

    all_contours = ext_contours + hole_contours

    # 5. first-pass filter: area range, aspect ratio, rect extent
    #    0.003 → ~1080 px for a 600×600 crop, filters sub-1000 px noise while
    #    keeping DC pins (~27 000 px) with wide margin.
    min_area = (w * h) * 0.003
    max_area = (w * h) * 0.5

    candidates = []
    for cnt in all_contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        aspect = max(rw, rh) / float(min(rw, rh)) if min(rw, rh) > 0 else 0.0
        if aspect > 4.0:
            continue
        rect_area = rw * rh
        extent = area / float(rect_area) if rect_area > 0 else 0.0
        if extent < 0.3:
            continue
        candidates.append((cnt, area, extent, (rx, ry, rw, rh)))

    # 6. second-pass filter: colour uniformity (low std → homogeneous dark pin)
    valid = []
    for cnt, area, extent, bbox in candidates:
        rx, ry, rw, rh = bbox
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        _, std_val = cv2.meanStdDev(gray, mask=mask)
        std = float(std_val[0][0])
        if std > 50:
            continue
        valid.append((cnt, area, extent, bbox, std))

    if not valid:
        logger.debug("extract_candidates_fallback: no contour passed colour-uniformity filter")
        return []

    # 7. deduplicate — keep best 2 non-overlapping contours
    valid.sort(key=lambda x: (x[4], -x[2], -x[1]))

    def _is_overlap(b1, b2):
        cx1, cy1 = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
        cx2, cy2 = b2[0] + b2[2] / 2.0, b2[1] + b2[3] / 2.0
        center_dist = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
        diag1 = np.sqrt(b1[2] ** 2 + b1[3] ** 2)
        diag2 = np.sqrt(b2[2] ** 2 + b2[3] ** 2)
        if center_dist < max(diag1, diag2) * 0.7:
            return True
        xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        xi2 = min(b1[0] + b1[2], b2[0] + b2[2])
        yi2 = min(b1[1] + b1[3], b2[1] + b2[3])
        inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
        union = b1[2] * b1[3] + b2[2] * b2[3] - inter
        iou = inter / union if union > 0 else 0.0
        return iou > 0.3

    kept = []
    for item in valid:
        dup = any(_is_overlap(item[3], k[3]) for k in kept)
        if not dup:
            kept.append(item)
        if len(kept) >= 2:
            break

    # 8. fit ellipses with bbox constraint for precision + robustness.
    #    fitEllipse on convex hull gives better precision than minAreaRect;
    #    the axis-aligned bbox acts as a geometric regularizer: if the fitted
    #    ellipse extends beyond the bbox (noise corruption), axes are clamped.
    #    If the center has drifted too far, fall back to minAreaRect.
    #    Also reject ellipses whose smallest axis is < 30 px (certainly noise).
    ellipses = []
    for cnt, _area, _extent, bbox, _std in kept:
        rx, ry, rw, rh = bbox
        bcx, bcy = rx + rw / 2.0, ry + rh / 2.0

        hull = cv2.convexHull(cnt)
        if len(hull) < 5:
            raw = cv2.minAreaRect(cnt)
            if min(raw[1]) < 30:
                continue
            ellipses.append(raw)
            continue

        raw = cv2.fitEllipse(hull)
        (ecx, ecy), (ea, eb), angle = raw

        # reject obviously undersized ellipses (noise)
        if min(ea, eb) < 30:
            continue

        # validate: if the fitted center drifted far from bbox center,
        # the fit is corrupted — trust minAreaRect instead
        shift = np.hypot(ecx - bcx, ecy - bcy)
        if shift > max(rw, rh) * 0.25:
            ellipses.append(cv2.minAreaRect(cnt))
            continue

        # constrain ellipse to fit within the axis-aligned bbox
        a, b = ea / 2.0, eb / 2.0
        rad = np.deg2rad(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        # half-extents of the fitted ellipse's own axis-aligned bbox
        dx = np.sqrt((a * cos_a) ** 2 + (b * sin_a) ** 2)
        dy = np.sqrt((a * sin_a) ** 2 + (b * cos_a) ** 2)
        # max allowed half-extents dictated by the contour's bbox
        mx = max(1e-6, min(ecx - rx, rx + rw - ecx))
        my = max(1e-6, min(ecy - ry, ry + rh - ecy))

        if dx <= mx and dy <= my:
            ellipses.append(raw)
        else:
            # scale axes to inscribe the ellipse within the bbox
            s = min(1.0, mx / dx, my / dy)
            ellipses.append(((ecx, ecy), (ea * s, eb * s), angle))

    # 9. pair matching (reuse existing geometric filter)
    if len(ellipses) < 2:
        logger.debug("extract_candidates_fallback: only %d ellipse(s) after step 8, need >= 2", len(ellipses))
        return []

    result = filter_dc_ports(ellipses)
    if result:
        logger.debug("extract_candidates_fallback: found %d ellipse pair(s)", len(result))
    else:
        logger.debug("extract_candidates_fallback: filter_dc_ports rejected all pairs "
                     "(%d ellipses: %s)", len(ellipses),
                     [((int(c[0]), int(c[1])), (int(a[0]), int(a[1])), int(ang))
                      for (c, a, ang) in ellipses])
    return result


def pose_estimation(img: np.ndarray,
                    ellipses: List,
                    intrinsic_matrix: np.ndarray,
                    center_left: List,
                    radius_left: float,
                    center_right: List,
                    radius_right: float,
                    distortion_coefficient: Optional[np.ndarray] = None,
                    subpix: bool = False,
                    inverse: bool = False,
                    rvec_guess: Optional[np.ndarray] = None,
                    tvec_guess: Optional[np.ndarray] = None,
                    refine_ba: bool = False,
                    ba_loss_scale: float = 2.0) -> dict:
    """
    基于椭圆拟合的位姿估计

    Args:
        ellipses: 椭圆对 [ellipse_left, ellipse_right]
        intrinsic_matrix: 相机内参矩阵
        center_left: 左圆3D中心
        radius_left: 左圆半径
        center_right: 右圆3D中心
        radius_right: 右圆半径
        distortion_coefficient: 畸变系数
        subpix: 是否启用亚像素边缘精炼
        inverse: 是否左右交换（镜面反射场景）
        rvec_guess: PnP 旋转初值引导 (rad)
        tvec_guess: PnP 平移初值引导 (mm)
        refine_ba: 是否启用光束法平差精炼
        ba_loss_scale: BA 鲁棒损失阈值 (px)

    Returns:
        dict 含 rvec, tvec, rotation_matrix, reproj_err 等
    """
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()
    # 按x坐标排序椭圆
    ellipses = sorted(ellipses, key=lambda x: x[0][0])

    # 生成2D点
    points1_2d, point1_start = generate_2d_points(ellipses, ellipses[0], num_points=1000)
    # points1_2d = np.vstack((points1_2d, np.array([points1_2d[0]])))

    points2_2d, point2_start = generate_2d_points(ellipses, ellipses[1], num_points=1000)
    # points2_2d = np.vstack((points2_2d, np.array([points2_2d[0]])))

    if subpix:
        refined_points1_2d = refine_ellipse_edges_outward(img_gray, ellipses[0], points1_2d, 7.0, 50)
        refined_points2_2d = refine_ellipse_edges_outward(img_gray, ellipses[1], points2_2d, 7.0, 50)
    else:
        refined_points1_2d = points1_2d
        refined_points2_2d = points2_2d

    image_points = np.vstack((refined_points1_2d, refined_points2_2d))
    # 生成3D点
    if inverse:
        points1_3d = generate_3d_points_inverse(center_right, radius_right, len(points1_2d))
        points2_3d = generate_3d_points_inverse(center_left, radius_left, len(points2_2d))
    else:
        points1_3d = generate_3d_points(center_left, radius_left, len(points1_2d))
        points2_3d = generate_3d_points(center_right, radius_right, len(points2_2d))

    world_points = np.vstack((points1_3d, points2_3d))

    image_points = np.array(image_points, dtype=np.float64)

    indices = np.linspace(0, len(points1_2d) - 1, 10, dtype=int)
    points1_2d_s = refined_points1_2d[indices]
    points2_2d_s = refined_points2_2d[indices]
    points1_3d_s = points1_3d[indices]
    points2_3d_s = points2_3d[indices]

    # PnP求解: 有先验时引导收敛，无先验时使用默认ITERATIVE
    if rvec_guess is not None and tvec_guess is not None:
        rvec_in = rvec_guess.copy()
        tvec_in = tvec_guess.copy()
        success, rvec, tvec = cv2.solvePnP(
            world_points, image_points,
            intrinsic_matrix, distortion_coefficient,
            rvec_in, tvec_in, useExtrinsicGuess=True,
        )
    else:
        success, rvec, tvec = cv2.solvePnP(
            world_points, image_points,
            intrinsic_matrix, distortion_coefficient
        )

    rotation_matrix, _ = cv2.Rodrigues(rvec)

    reproj_err = 0.0
    if success:
        projected, _ = cv2.projectPoints(world_points, rvec, tvec, intrinsic_matrix, distortion_coefficient)
        img_pts_flat = image_points.reshape(-1, 2)
        proj_flat = projected.reshape(-1, 2)
        reproj_err = float(np.linalg.norm(img_pts_flat - proj_flat, axis=1).mean())

    # --- 光束法平差精炼 (BA) ---
    ba_result = None
    if refine_ba and success:
        ba_result = bundle_adjustment_refine(
            world_points, image_points,
            intrinsic_matrix, distortion_coefficient,
            rvec, tvec,
            loss_scale=ba_loss_scale,
        )
        rvec = ba_result['rvec']
        tvec = ba_result['tvec']
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        reproj_err = ba_result['reproj_rmse']

    result = {
        'rvec': rvec,
        'tvec': tvec,
        'rotation_matrix': rotation_matrix,
        'reproj_err': reproj_err,
        'sample_points': [points1_2d_s, points1_3d_s,
                         points2_2d_s, points2_3d_s],
        'raw_ellipse': np.vstack((points1_2d, points2_2d)),
        'refined_ellipse': image_points,
    }
    if ba_result is not None:
        result['ba'] = {k: v for k, v in ba_result.items() if k not in ('rvec', 'tvec')}
    return result


def generate_2d_points(ellipses: List, ellipse: Tuple, num_points: int = 1000) -> Tuple:
    """
    生成2D椭圆轮廓点

    Args:
        ellipses: 椭圆对（用于确定起始点）
        ellipse: 目标椭圆
        num_points: 采样点数

    Returns:
        points: 2D点集
        point_start: 起始点
    """
    center1, direction = line_from_centers(ellipses[0], ellipses[1])
    points_intersection = ellipse_line_intersection(ellipse, center1, direction)
    point_start = sorted(points_intersection, key=lambda x: x[0])[1]

    # 生成椭圆点
    ellipse_center = ellipse[0]
    ellipse_axes = ellipse[1]
    ellipse_angle = ellipse[2]

    cx, cy = ellipse_center[0], ellipse_center[1]
    major_axis, minor_axis = ellipse_axes[0] / 2, ellipse_axes[1] / 2

    rad_angle = np.radians(ellipse_angle)
    cos_a, sin_a = np.cos(rad_angle), np.sin(rad_angle)

    points = []
    for i in range(num_points):
        theta = 2 * np.pi * i / num_points
        px = major_axis * np.cos(theta) * cos_a - minor_axis * np.sin(theta) * sin_a + cx
        py = major_axis * np.cos(theta) * sin_a + minor_axis * np.sin(theta) * cos_a + cy
        points.append([px, py])

    points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    # 找到最近点作为起始点
    min_dist = float('inf')
    closest_idx = 0
    for i in range(len(points)):
        dist = np.linalg.norm(points[i][0] - point_start)
        if dist < min_dist:
            min_dist = dist
            closest_idx = i

    closest_idx = closest_idx % len(points)
    points = np.vstack((points[closest_idx:], points[:closest_idx]))

    return points, np.array(point_start)


def line_from_centers(ellipse1: Tuple, ellipse2: Tuple) -> Tuple:
    """
    计算两个椭圆中心之间的连线

    Returns:
        center1: 第一个椭圆中心
        direction: 方向向量
    """
    center1 = np.array(ellipse1[0])
    center2 = np.array(ellipse2[0])
    direction = center2 - center1

    return center1, direction


def ellipse_line_intersection(ellipse: Tuple, line_point: np.ndarray, 
                              line_direction: np.ndarray) -> List:
    """
    计算椭圆与直线的交点

    Args:
        ellipse: 椭圆参数 (center, axes, angle)
        line_point: 直线上一点
        line_direction: 直线方向向量

    Returns:
        交点列表
    """
    (xc, yc), (a, b), angle = ellipse
    angle_rad = np.radians(angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    a, b = a / 2, b / 2

    # 椭圆一般方程系数
    A = (cos_a**2 / a**2) + (sin_a**2 / b**2)
    B = 2 * cos_a * sin_a * (1 / a**2 - 1 / b**2)
    C = (sin_a**2 / a**2) + (cos_a**2 / b**2)
    D = -2 * A * xc - B * yc
    E = -B * xc - 2 * C * yc 
    F = A * xc**2 + B * xc * yc + C * yc**2 - 1

    dx, dy = line_direction
    px, py = line_point

    # 联立方程求解
    coeff_a = A * dx**2 + B * dx * dy + C * dy**2
    coeff_b = 2 * A * dx * (px - xc) + B * (dx * (py - yc) + dy * (px - xc)) + 2 * C * dy * (py - yc)
    coeff_c = A * (px - xc)**2 + B * (px - xc) * (py - yc) + C * (py - yc)**2 - 1

    discriminant = coeff_b**2 - 4 * coeff_a * coeff_c
    if discriminant < 0:
        return []

    sqrt_discriminant = np.sqrt(discriminant)
    t1 = (-coeff_b + sqrt_discriminant) / (2 * coeff_a)
    t2 = (-coeff_b - sqrt_discriminant) / (2 * coeff_a)

    point1 = line_point + t1 * line_direction
    point2 = line_point + t2 * line_direction

    return [point1, point2]

def refine_ellipse_edges_outward(
    image: np.ndarray,
    ellipse_params: Tuple,
    initial_points: np.ndarray,
    search_radius: float = 7.0,
    num_samples: int = 50
) -> np.ndarray:
    """
    向量化椭圆亚像素边缘优化。

    沿椭圆法线方向向外搜索灰度梯度最大处，通过抛物线拟合
    达到亚像素精度。使用 cv2.remap 批量采样，全程向量化。

    Args:
        image: 灰度图
        ellipse_params: (center, axes, angle) — cv2.fitEllipse 格式
        initial_points: 初始椭圆采样点 (N, 1, 2) 或 (N, 2)
        search_radius: 向外搜索半径（像素）
        num_samples: 每条法线上的采样点数

    Returns:
        优化后的边缘点 (N, 1, 2)
    """
    (cx, cy), (A, B), angle = ellipse_params
    a_semi, b_semi = A / 2.0, B / 2.0
    phi = np.deg2rad(angle)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    if initial_points.ndim == 3:
        pts = initial_points.reshape(-1, 2).astype(np.float64)
    else:
        pts = initial_points.astype(np.float64)

    N = len(pts)
    img_float = image.astype(np.float32)

    # 1. 椭圆法线方向（不是径向）
    #    变换到椭圆局部坐标系 → 求隐式梯度 → 旋转回图像坐标系
    u =  (pts[:, 0] - cx) * cos_phi + (pts[:, 1] - cy) * sin_phi
    v = -(pts[:, 0] - cx) * sin_phi + (pts[:, 1] - cy) * cos_phi

    # u²/a² + v²/b² = 1 的梯度: (2u/a², 2v/b²)
    nu = u / (a_semi * a_semi)
    nv = v / (b_semi * b_semi)

    nx = nu * cos_phi - nv * sin_phi
    ny = nu * sin_phi + nv * cos_phi

    norm = np.sqrt(nx * nx + ny * ny)
    norm = np.where(norm < 1e-12, 1.0, norm)
    nx /= norm
    ny /= norm

    # 2. 生成全部采样坐标 — (N, num_samples)
    t = np.linspace(0, search_radius, num_samples, dtype=np.float32)
    sample_x = (pts[:, 0:1] + t[None, :] * nx[:, None]).astype(np.float32)
    sample_y = (pts[:, 1:2] + t[None, :] * ny[:, None]).astype(np.float32)

    # 3. 一次性批量双线性采样，替代逐点的 getRectSubPix
    gray_samples = cv2.remap(img_float, sample_x, sample_y,
                             cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

    # 4. 沿法线方向的一阶差分绝对值
    gradients = np.abs(np.diff(gray_samples, axis=1))  # (N, num_samples-1)

    # 5. 最大梯度位置
    max_idx = np.argmax(gradients, axis=1)
    max_grad = gradients[np.arange(N), max_idx]

    no_edge = max_grad < 1.0

    # 6. 抛物线亚像素拟合: y = ax² + bx + c, 顶点在 -b/(2a)
    n_grad = gradients.shape[1]
    gm1 = gradients[np.arange(N), np.clip(max_idx - 1, 0, n_grad - 1)]
    gp1 = gradients[np.arange(N), np.clip(max_idx + 1, 0, n_grad - 1)]
    g0 = max_grad

    a_parab = (gp1 + gm1 - 2.0 * g0) / 2.0
    b_parab = (gp1 - gm1) / 2.0

    valid_fit = (max_idx > 0) & (max_idx < n_grad - 1) & (np.abs(a_parab) > 1e-6)
    delta = np.zeros(N, dtype=np.float64)
    delta[valid_fit] = -b_parab[valid_fit] / (2.0 * a_parab[valid_fit])
    delta = np.clip(delta, -1.0, 1.0)

    # 7. 亚像素 t 偏移
    spacing = search_radius / (num_samples - 1)
    t_grad = max_idx.astype(np.float64) * spacing + spacing / 2.0
    t_best = t_grad + delta * spacing
    t_best[no_edge] = 0.0

    # 8. 最终坐标
    final_x = pts[:, 0] + t_best * nx
    final_y = pts[:, 1] + t_best * ny

    return np.column_stack([final_x, final_y]).astype(np.float32).reshape(-1, 1, 2)


def generate_3d_points(center, radius, num_points):
    angles = np.linspace(0, 2 * np.pi, num_points)
    points = []

    for angle in angles:
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        points.append([x, y, center[2]])

    return np.array(points)


def generate_3d_points_inverse(center, radius, num_points):
    """与 generate_3d_points 相同方向(逆时针)，仅用于 inverse 模式下的中心交换"""
    angles = np.linspace(0, 2 * np.pi, num_points)
    points = []

    for angle in angles:
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        points.append([x, y, center[2]])

    return np.array(points)


# ============================================================
# 光束法平差 (Bundle Adjustment)
# ============================================================

def bundle_adjustment_refine(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvec_init: np.ndarray,
    tvec_init: np.ndarray,
    loss: str = 'huber',
    loss_scale: float = 2.0,
    max_iters: int = 15,
    eps: float = 1e-7,
) -> dict:
    """
    光束法平差 (Bundle Adjustment / Motion-only BA)。

    在 PnP 初值基础上，通过 IRLS（迭代重加权最小二乘）+ LM 迭代
    最小化重投影误差的鲁棒 Huber 损失，自动抑制轮廓边缘检测外点。

    Algorithm:
        1. solvePnPRefineLM 获得 LM 精炼解
        2. 计算逐点残差，Huber 降权外点
        3. 若外点比例 > 5%，过滤后重新 LM

    Args:
        object_points:  (N, 3) 3D 圆轮廓点
        image_points:   (N, 2) 观测 2D 边缘点
        camera_matrix:  3x3 相机内参
        dist_coeffs:    畸变系数
        rvec_init:      初始旋转向量 (PnP 初解)
        tvec_init:      初始平移向量 (PnP 初解)
        loss:           鲁棒损失函数类型 ('huber', 'tukey', None)
        loss_scale:     鲁棒损失阈值 (px)，超过此值的残差被降权
        max_iters:      LM 最大迭代次数
        eps:            LM 收敛阈值

    Returns:
        dict: {
            'rvec': 优化后旋转向量,
            'tvec': 优化后平移向量,
            'reproj_rmse': 优化后 RMSE (px),
            'reproj_mae': 优化后 MAE (px),
            'reproj_err_before': 优化前 RMSE (px),
            'delta_rvec_rad': 旋转修正量 (rad),
            'delta_tvec_mm': 平移修正量 (mm),
            'inlier_ratio': 内点比例,
            'time_ms': 耗时 (ms),
            'irls_iterations': IRLS 实际迭代次数,
        }
    """
    wp_all = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    ip_all = np.asarray(image_points, dtype=np.float64).reshape(-1, 1, 2)
    K = np.asarray(camera_matrix, dtype=np.float64)
    d = np.asarray(dist_coeffs, dtype=np.float64) if dist_coeffs is not None else np.zeros(5)

    rvec = np.asarray(rvec_init, dtype=np.float64).reshape(3, 1).copy()
    tvec = np.asarray(tvec_init, dtype=np.float64).reshape(3, 1).copy()

    t_start = time.perf_counter()

    # 优化前误差
    proj_before, _ = cv2.projectPoints(wp_all, rvec, tvec, K, d)
    residuals_before = np.linalg.norm(ip_all.reshape(-1, 2) - proj_before.reshape(-1, 2), axis=1)
    rmse_before = float(np.sqrt(np.mean(residuals_before ** 2)))

    wp = wp_all
    ip = ip_all
    irls_iters = 0

    for irls_iter in range(3):
        irls_iters = irls_iter + 1

        # --- LM 精炼 ---
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                wp, ip, K, d,
                rvec, tvec,
                criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, max_iters, eps),
            )
        except cv2.error:
            logger.debug("BA: solvePnPRefineLM failed at IRLS iter %d", irls_iter)
            break

        if loss is None:
            break

        # --- 计算逐点残差 & 鲁棒权重 ---
        proj, _ = cv2.projectPoints(wp_all, rvec, tvec, K, d)
        residuals = np.linalg.norm(ip_all.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)

        if loss == 'huber':
            k = loss_scale
            w = np.where(residuals < k, 1.0, k / residuals)
        elif loss == 'tukey':
            c = loss_scale
            r_scaled = residuals / c
            w = np.where(r_scaled < 1.0, (1.0 - r_scaled ** 2) ** 2, 0.0)
        else:
            w = np.ones_like(residuals)

        inlier_mask = w > 0.3
        inlier_ratio = float(np.mean(inlier_mask))

        if inlier_ratio >= 0.95:
            break  # 足够多的内点，不需要继续 IRLS

        if inlier_mask.sum() < 6:
            logger.debug("BA: too few inliers after IRLS iter %d (%.1f%%), stopping",
                         irls_iter, inlier_ratio * 100)
            break

        wp = wp_all[inlier_mask]
        ip = ip_all[inlier_mask]

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    # --- 最终质量评估 (全部点) ---
    proj_final, _ = cv2.projectPoints(wp_all, rvec, tvec, K, d)
    residuals_final = np.linalg.norm(ip_all.reshape(-1, 2) - proj_final.reshape(-1, 2), axis=1)
    rmse = float(np.sqrt(np.mean(residuals_final ** 2)))
    mae = float(np.mean(residuals_final))

    # 逐方向残差统计（用于诊断）
    err_u = proj_final.reshape(-1, 2)[:, 0] - ip_all.reshape(-1, 2)[:, 0]
    err_v = proj_final.reshape(-1, 2)[:, 1] - ip_all.reshape(-1, 2)[:, 1]
    std_u = float(np.std(err_u))
    std_v = float(np.std(err_v))

    delta_r = float(np.linalg.norm(rvec - rvec_init.reshape(3, 1)))
    delta_t = float(np.linalg.norm(tvec - tvec_init.reshape(3, 1)))

    final_inlier_ratio = float(np.mean(residuals_final < loss_scale))

    if delta_r > 1e-6 or delta_t > 1e-3:
        logger.debug(
            "BA refined: RMSE %.2f→%.2f px, ΔR=%.4f rad, ΔT=%.2f mm, "
            "inlier=%.1f%%, time=%.2f ms, IRLS=%d",
            rmse_before, rmse, delta_r, delta_t,
            final_inlier_ratio * 100, elapsed_ms, irls_iters,
        )

    return {
        'rvec': rvec,
        'tvec': tvec,
        'reproj_rmse': rmse,
        'reproj_mae': mae,
        'reproj_err_before': rmse_before,
        'delta_rvec_rad': delta_r,
        'delta_tvec_mm': delta_t,
        'inlier_ratio': final_inlier_ratio,
        'time_ms': elapsed_ms,
        'irls_iterations': irls_iters,
        'std_uv': (std_u, std_v),
    }
