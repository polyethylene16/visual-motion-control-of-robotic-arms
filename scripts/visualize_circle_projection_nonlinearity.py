#!/usr/bin/env python3
"""
可视化：圆→椭圆透视投影的非线性映射

演示要点：
  1. 圆上等角距的 3D 点，投影到图像椭圆后不是等离心角距的
  2. 偏移量取决于视角（相机光轴与圆平面法线的夹角）
  3. 正对时（tilt=0）投影仍是圆，等角距对应成立
  4. 这说明 contour PnP 中「第 i 个 3D 点对应第 i 个 2D 点」的假设是错的
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D

# ============================================================
# 场景参数（与直流口一致）
# ============================================================
RADIUS_MM = 6.1          # 圆半径
CENTER = np.array([0.0, 0.0, 0.0])  # 圆心在原点，z=0 平面
NUM_POINTS = 24           # 采样点数（用 24 点使角度偏差肉眼可见）

# 虚拟相机内参
FX, FY = 1200.0, 1200.0
CX, CY = 640.0, 400.0
IMG_W, IMG_H = 1280, 800

K = np.array([[FX, 0, CX],
              [0, FY, CY],
              [0,  0,  1]], dtype=np.float64)

# 相机相对于圆平面的位姿：沿 z 轴后退，绕 x 轴倾斜
BASE_DISTANCE = 300.0  # 相机到圆心的距离 (mm)


def build_pose(tilt_deg, distance_mm):
    """构建相机在圆坐标系下的位姿。
    tilt_deg: 绕 x 轴倾斜角度（度）。0 = 正对，值越大倾斜越大
    distance_mm: 相机到圆心的距离
    返回: R (3x3), t (3,)
    """
    tilt_rad = np.deg2rad(tilt_deg)
    R = np.array([[1, 0,            0           ],
                  [0, np.cos(tilt_rad), -np.sin(tilt_rad)],
                  [0, np.sin(tilt_rad),  np.cos(tilt_rad)]], dtype=np.float64)
    # 相机在圆坐标系的 z+ 方向
    t = np.array([0, 0, distance_mm], dtype=np.float64)
    return R, t


def generate_circle_3d(radius, num_points, z_offset=0.0):
    """在 z=z_offset 平面生成圆上等角距 3D 点。"""
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    pts = np.zeros((num_points, 3), dtype=np.float64)
    pts[:, 0] = radius * np.cos(angles)
    pts[:, 1] = radius * np.sin(angles)
    pts[:, 2] = z_offset
    return pts, angles


def project_points(pts_3d, R, t):
    """透视投影: 3D (N,3) → 2D (N,2)。"""
    # 将 3D 点变换到相机坐标系
    pts_cam = (R @ pts_3d.T).T + t
    u = FX * pts_cam[:, 0] / pts_cam[:, 2] + CX
    v = FY * pts_cam[:, 1] / pts_cam[:, 2] + CY
    return np.column_stack([u, v])


def ellipse_eccentric_angle(pts_2d, center_2d):
    """计算 2D 投影点相对于椭圆中心的离心角 (eccentric angle)。"""
    dx = pts_2d[:, 0] - center_2d[0]
    dy = pts_2d[:, 1] - center_2d[1]
    return np.arctan2(dy, dx)


def compute_arc_lengths(pts_2d):
    """计算相邻投影点之间的弧长（像素）。"""
    diffs = np.diff(pts_2d, axis=0, append=pts_2d[:1])
    return np.linalg.norm(diffs, axis=1)


# ============================================================
# 图布局
# ============================================================
plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#888",
    "axes.labelcolor": "#ccc",
    "text.color": "#ccc",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "legend.facecolor": "#16213e",
    "legend.edgecolor": "#555",
    "font.size": 10,
})

fig = plt.figure(figsize=(18, 11))
fig.canvas.manager.set_window_title("Circle→Ellipse Projection: Nonlinear Angular Mapping")

# --- 子图布局 ---
gs = fig.add_gridspec(3, 4, height_ratios=[2.5, 2.5, 0.3],
                      hspace=0.42, wspace=0.38,
                      left=0.05, right=0.97, top=0.93, bottom=0.06)

ax_3d   = fig.add_subplot(gs[0, 0], projection="3d")   # 3D 圆 + 相机
ax_2d   = fig.add_subplot(gs[0, 1])                     # 2D 投影
ax_map  = fig.add_subplot(gs[0, 2])                     # 角度映射函数 θ_3D → θ_2D
ax_arc  = fig.add_subplot(gs[0, 3])                     # 弧长分布图
ax_err  = fig.add_subplot(gs[1, :2])                    # 角度偏差 vs 3D 角度
ax_cmap = fig.add_subplot(gs[1, 2:])                    # 弧长热力图 (tilt vs theta)
ax_slider = fig.add_subplot(gs[2, 1:3])                 # Slider 位置


# ============================================================
# 初始绘制 (tilt=0°)
# ============================================================
INIT_TILT = 0.0
R0, t0 = build_pose(INIT_TILT, BASE_DISTANCE)
pts3d, angles_3d = generate_circle_3d(RADIUS_MM, NUM_POINTS)
pts2d = project_points(pts3d, R0, t0)
center_2d = project_points(CENTER.reshape(1, 3), R0, t0)[0]
angles_2d = ellipse_eccentric_angle(pts2d, center_2d)

# --- 3D 子图 ---
circle_3d_line, = ax_3d.plot(pts3d[:, 0], pts3d[:, 1], pts3d[:, 2],
                              'c-', lw=2, alpha=0.6, label="Circle (z=0)")
scat3d = ax_3d.scatter(pts3d[:, 0], pts3d[:, 1], pts3d[:, 2],
                        c=angles_3d, cmap="hsv", s=50, edgecolors="w", linewidths=0.5, zorder=5)
# 连接相邻点的连线
for i in range(NUM_POINTS):
    j = (i + 1) % NUM_POINTS
    ax_3d.plot([pts3d[i, 0], pts3d[j, 0]],
               [pts3d[i, 1], pts3d[j, 1]],
               [pts3d[i, 2], pts3d[j, 2]], 'gray', lw=0.4, alpha=0.5)
# 相机位置
cam_pos = np.array([0, 0, BASE_DISTANCE])
ax_3d.scatter(*cam_pos, c="yellow", s=120, marker="^", label="Camera", zorder=6)
cam_vec_end = cam_pos - np.array([0, 0, 100])
ax_3d.plot([cam_pos[0], cam_vec_end[0]],
           [cam_pos[1], cam_vec_end[1]],
           [cam_pos[2], cam_vec_end[2]], 'yellow', lw=1.5, alpha=0.8)
ax_3d.set_xlabel("X (mm)")
ax_3d.set_ylabel("Y (mm)")
ax_3d.set_zlabel("Z (mm)")
ax_3d.set_title("3D Circle + Camera", color="#eee", fontweight="bold")
ax_3d.legend(loc="upper right", fontsize=8)
ax_3d.set_xlim(-10, 10)
ax_3d.set_ylim(-10, 10)
ax_3d.set_zlim(-2, max(5, BASE_DISTANCE + 20))
ax_3d.view_init(elev=18, azim=-55)

# --- 2D 投影子图 ---
# 画拟合的椭圆
from matplotlib.patches import Ellipse
scat2d = ax_2d.scatter(pts2d[:, 0], pts2d[:, 1],
                        c=angles_3d, cmap="hsv", s=45, edgecolors="w", linewidths=0.5, zorder=5)
# 标注点编号
for i in range(NUM_POINTS):
    ax_2d.annotate(str(i), (pts2d[i, 0], pts2d[i, 1]),
                   fontsize=6, color="white", ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.1", fc="#333333aa", ec="none"),
                   zorder=10)
# 用 cv2.fitEllipse 思想：用 opencv 拟合椭圆
import cv2
pts2d_f32 = pts2d.astype(np.float32).reshape(-1, 1, 2)
if len(pts2d_f32) >= 5:
    fitted = cv2.fitEllipse(pts2d_f32)
    (ecx, ecy), (ea, eb), eang = fitted
    ell_patch = Ellipse((ecx, ecy), ea, eb, angle=eang,
                         fill=False, edgecolor="lime", lw=2, ls="--", label="Fitted Ellipse")
    ax_2d.add_patch(ell_patch)
ax_2d.scatter(*center_2d, c="red", s=60, marker="x", zorder=6, label="Center")
ax_2d.set_xlim(0, IMG_W)
ax_2d.set_ylim(IMG_H, 0)
ax_2d.set_aspect("equal")
ax_2d.set_xlabel("u (px)")
ax_2d.set_ylabel("v (px)")
ax_2d.set_title(f"2D Projection (tilt={INIT_TILT}°)", color="#eee", fontweight="bold")
ax_2d.legend(loc="upper right", fontsize=8)

# --- 角度映射 θ_3D → θ_2D ---
ax_map.plot([-np.pi, np.pi], [-np.pi, np.pi], 'gray', lw=1, ls="--", alpha=0.4, label="Linear (ideal)")
(map_line,) = ax_map.plot(angles_3d, angles_2d, 'o-', color="cyan", lw=2, ms=6,
                          label=f"tilt={INIT_TILT}°")
ax_map.set_xlabel("3D circle angle θ (rad)")
ax_map.set_ylabel("Projected 2D angle φ (rad)")
ax_map.set_title("Angular Mapping θ → φ", color="#eee", fontweight="bold")
ax_map.legend(loc="upper left", fontsize=8)
ax_map.set_xlim(-np.pi, np.pi)
ax_map.set_ylim(-np.pi, np.pi)
ax_map.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax_map.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
ax_map.set_yticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax_map.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])
ax_map.grid(True, alpha=0.3)

# --- 弧长分布图 ---
arc_lengths = compute_arc_lengths(pts2d)
angles_3d_mid = (angles_3d + np.roll(angles_3d, -1)) / 2  # 弧段中点角度
ax_arc.bar(np.arange(NUM_POINTS), arc_lengths, color="orange", alpha=0.8, edgecolor="white", linewidth=0.5)
ax_arc.axhline(np.mean(arc_lengths), color="red", lw=1.5, ls="--", label=f"Mean={np.mean(arc_lengths):.1f} px")
ax_arc.set_xlabel("Segment index")
ax_arc.set_ylabel("Arc length (px)")
ax_arc.set_title("Arc Length per Segment", color="#eee", fontweight="bold")
ax_arc.legend(fontsize=8)
ax_arc.set_xlim(-0.5, NUM_POINTS - 0.5)
# 添加颜色标注：红=压缩, 绿=拉伸
arc_colors = ["#ff4444" if l < np.mean(arc_lengths) * 0.85 else
              "#44ff44" if l > np.mean(arc_lengths) * 1.15 else "#888888"
              for l in arc_lengths]
for i, (bar, c) in enumerate(zip(ax_arc.patches, arc_colors)):
    bar.set_facecolor(c)
ax_arc.grid(axis="y", alpha=0.3)

# --- 角度偏差 vs 3D 角度 ---
angle_error = np.angle(np.exp(1j * (angles_2d - angles_3d)))  # wrap to [-π, π]
(dev_line,) = ax_err.plot(angles_3d, angle_error, 'o-', color="#ff9900", lw=2, ms=6)
ax_err.axhline(0, color="gray", lw=1, ls="--", alpha=0.5)
ax_err.fill_between(angles_3d, -0.05, 0.05, alpha=0.1, color="green", label="±0.05 rad (≈3°)")
ax_err.set_xlabel("3D circle angle θ (rad)")
ax_err.set_ylabel("Δφ = φ_2D − θ_3D (rad)")
ax_err.set_title(f"Angle Deviation (tilt={INIT_TILT}°)", color="#eee", fontweight="bold")
ax_err.legend(fontsize=8)
ax_err.set_xlim(-np.pi, np.pi)
ax_err.set_ylim(-0.6, 0.6)
ax_err.grid(True, alpha=0.3)

# --- 弧长热力图 ---
def compute_heatmap_data(num_tilts=50, num_pts=48):
    tilts = np.linspace(0, 80, num_tilts)
    heatmap = np.zeros((num_tilts, num_pts))
    for ti, tilt in enumerate(tilts):
        R, t = build_pose(tilt, BASE_DISTANCE)
        p3d, a3d = generate_circle_3d(RADIUS_MM, num_pts)
        p2d = project_points(p3d, R, t)
        al = compute_arc_lengths(p2d)
        # 归一化每个 tilt 下的弧长: 相对于均值的比例
        heatmap[ti, :] = al / np.mean(al)
    return tilts, heatmap

tilts_h, heatmap_h = compute_heatmap_data()
im = ax_cmap.imshow(heatmap_h, aspect="auto", origin="lower",
                     extent=[0, NUM_POINTS - 0.5, tilts_h[0], tilts_h[-1]],
                     cmap="RdYlGn", vmin=0.5, vmax=1.5)
ax_cmap.set_xlabel("Segment index")
ax_cmap.set_ylabel("Tilt angle (deg)")
ax_cmap.set_title("Arc Length Ratio (segment/mean) vs Tilt", color="#eee", fontweight="bold")
cb = plt.colorbar(im, ax=ax_cmap, shrink=0.85)
cb.set_label("Ratio to mean", color="#ccc")
cb.ax.tick_params(colors="#aaa")
# 标注 "COMPRESSED" 和 "STRETCHED" 区域
ax_cmap.text(NUM_POINTS * 0.03, tilts_h[-1] * 0.92, "← compressed",
             color="white", fontsize=8, fontweight="bold",
             bbox=dict(boxstyle="round", fc="#00000088", ec="none"))
ax_cmap.text(NUM_POINTS * 0.75, tilts_h[-1] * 0.92, "stretched →",
             color="white", fontsize=8, fontweight="bold",
             bbox=dict(boxstyle="round", fc="#00000088", ec="none"))

# --- Slider ---
slider_ax = plt.axes([0.22, 0.035, 0.56, 0.025])
tilt_slider = Slider(slider_ax, "Tilt (deg)", 0, 75, valinit=INIT_TILT, valstep=1,
                     color="#00bcd4")
tilt_slider.label.set_color("#ccc")
tilt_slider.valtext.set_color("#ccc")

# 顶部文字说明
fig.text(0.5, 0.975,
         "When tilt=0° (camera faces the circle head-on): equal-angle mapping holds.  As tilt increases → nonlinear distortion.",
         ha="center", va="top", fontsize=12, fontweight="bold", color="#eee")


def update(val):
    tilt = tilt_slider.val
    R, t = build_pose(tilt, BASE_DISTANCE)
    p2d = project_points(pts3d, R, t)
    c2d = project_points(CENTER.reshape(1, 3), R, t)[0]
    a2d = ellipse_eccentric_angle(p2d, c2d)

    # 更新 3D 相机位置
    cam_pos_new = (R.T @ (np.array([0, 0, 0]) - t))
    cam_vec_new = cam_pos_new + R.T[:, 2] * 80  # 沿相机 z 轴方向

    # 更新 2D 散点
    scat2d.set_offsets(p2d)
    scat2d.set_array(angles_3d)

    # 更新 2D 标注
    for i, txt in enumerate(ax_2d.texts[:]):
        if i < NUM_POINTS:
            txt.set_position((p2d[i, 0], p2d[i, 1]))
        else:
            break

    # 更新拟合椭圆
    for patch in list(ax_2d.patches):
        patch.remove()
    pts2d_f32_u = p2d.astype(np.float32).reshape(-1, 1, 2)
    if len(pts2d_f32_u) >= 5 and not np.any(np.isnan(p2d)):
        fitted_u = cv2.fitEllipse(pts2d_f32_u)
        (ecx_u, ecy_u), (ea_u, eb_u), eang_u = fitted_u
        ell_u = Ellipse((ecx_u, ecy_u), ea_u, eb_u, angle=eang_u,
                         fill=False, edgecolor="lime", lw=2, ls="--")
        ax_2d.add_patch(ell_u)

    ax_2d.set_title(f"2D Projection (tilt={tilt:.0f}°)", color="#eee", fontweight="bold")

    # 更新角度映射
    map_line.set_data(angles_3d, a2d)
    map_line.set_label(f"tilt={tilt:.0f}°")
    ax_map.legend(loc="upper left", fontsize=8)

    # 重新计算偏差（wrap）
    err = np.angle(np.exp(1j * (a2d - angles_3d)))
    dev_line.set_data(angles_3d, err)

    # 更新弧长
    al = compute_arc_lengths(p2d)
    for i, bar_patch in enumerate(ax_arc.patches):
        bar_patch.set_height(al[i])
        c = ("#ff4444" if al[i] < np.mean(al) * 0.85 else
             "#44ff44" if al[i] > np.mean(al) * 1.15 else "#888888")
        bar_patch.set_facecolor(c)
    ax_arc.set_ylim(0, max(al) * 1.25)
    # 更新 mean 线
    for ln in ax_arc.lines:
        ln.set_ydata([np.mean(al), np.mean(al)])

    ax_err.set_title(f"Angle Deviation (tilt={tilt:.0f}°)", color="#eee", fontweight="bold")
    err_max = max(0.1, np.max(np.abs(err)) * 1.3)
    ax_err.set_ylim(-err_max, err_max)

    fig.canvas.draw_idle()


tilt_slider.on_changed(update)

# 初始调用一次确保所有标注对齐
update(INIT_TILT)

plt.show()

print("=" * 60)
print("关键观察：")
print("  1. tilt=0° → 映射曲线与对角线重合 → 等角距对应成立")
print("  2. tilt>0° → 映射曲线偏离对角线 → 某些弧段压缩(弧长短)、某些拉伸(弧长长)")
print("  3. 弧长热力图显示：伸缩模式随 tilt 增大而增强")
print("  4. 在 contour PnP 中，代码假设第 i 个 3D 点(angle=2π·i/N)")
print("     对应第 i 个 2D 点(theta=2π·i/N)。tilt≠0 时这个假设系统性错误，")
print("     PnP 将此偏差解释为刚体旋转 → rvec 失效。")
print("=" * 60)
