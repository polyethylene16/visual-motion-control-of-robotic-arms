# 文献索引：直流充电口位姿估计与机器人插枪

本目录收集与本项目（机器人自动直流充电、视觉对准、力控插枪）直接相关的学术论文，
按推荐精读顺序编号。本地 PDF 已下载的标记为 ✅。

---

## 一、综述（先看，建立全景）

- [A review of robotic charging for electric vehicles (Springer IJIRA, 2023)](https://link.springer.com/article/10.1007/s41315-023-00306-x)
  系统梳理机器人自动充电的视觉识别、位姿估计、插入控制三大块。
  关键词图谱：electric vehicle / robotic / automatic charging / pose estimation / computer vision。

---

## 二、位姿估计 + 插枪（最匹配本项目）

### ✅ 01 — Template Matching baseline（MDPI Sensors, 2022）
- 文件：`01_template_matching_MDPI_2022.pdf`
- 标题：*Research on Fast Recognition and Localization of an Electric Vehicle Charging Port Based on a Cluster Template Matching Algorithm*
- 链接：<https://www.mdpi.com/1424-8220/22/9/3599> · [PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9104772/)
- 方法：聚类模板匹配 + EPnP，AUBO-i5 实验台
- 指标：xyz 误差 0.65 / 0.84 / 1.24 mm，rxyz 误差 1.11° / 0.95° / 0.55°，**插入成功率 95%**
- 为何精读：流程最完整、实验数据最干净的 baseline，对照本项目 ArUco + PnP 流程最直接

### ✅ 02 — Keypoint R-CNN + SQPnP（EAAI / ScienceDirect, 2024）
- 文件：`02_keypoint_RCNN_SQPnP_EAAI_2024.pdf`
- 标题：*Pose estimation in robotic EV plug-in charging tasks using auto-annotation and deep learning-based keypoint detector*
- 链接：<https://www.sciencedirect.com/science/article/abs/pii/S0952197624006134>
- 方法：Keypoint R-CNN 关键点检测 + SQPnP + RANSAC，自动标注流程
- 指标：MAE **< 0.73 mm / 0.82°，插入成功率 > 97.5%**
- 为何精读：目前学术上结果最干净的现代深度学习方法，看 1mm 内精度怎么做到

### ✅ 03 — Vision-driven Compliant Manipulation（RSS, 2021）
- 文件：`03_vision_compliant_RSS_2021.pdf`
- 标题：*Vision-driven Compliant Manipulation for Reliable, High-Precision Assembly Tasks*
- 链接：<https://www.roboticsproceedings.org/rss17/p070.pdf>
- 方法：视觉跟踪 + 柔顺控制做精密插入（非充电场景，但任务结构一致）
- 为何精读：**对应本项目 KEBA 力控插枪环节** —— 视觉 → 力控的衔接思路

---

## 三、其他相关（按需查阅，未下载）

### 充电领域
- [Identification and Location of Charging Ports of Multiple EVs (YOLOv7-tiny + CTMA, MDPI 2023)](https://www.mdpi.com/2079-9292/12/8/1855)
  上述 01 的扩展工作，加 YOLO + CBAM 注意力，多车型识别，94.25% 成功率。
- [Automatic recognition and location system for EV charging port in complex environment (2020)](https://www.researchgate.net/publication/340401623_Automatic_recognition_and_location_system_for_electric_vehicle_charging_port_in_complex_environment)
  复杂光照鲁棒性，4000 lux 下成功率 98.9%。
- [Autonomous positioning and adaptive compliant plugging strategies (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/abs/pii/S0166361525000521)
  模糊逻辑 + 阻抗控制，末端力 + 跟踪误差自适应阻抗参数。**也对应力控插枪场景**。
- [Integrated design and YOLO based control framework for autonomous EV charging robot (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/pii/S2590123025015087)
  整机方案 + 控制框架，系统架构参考。

### 通用插孔/装配方法
- [Pose estimation and robotic insertion tasks based on YOLO and layout features (EAAI, 2022)](https://www.sciencedirect.com/science/article/abs/pii/S0952197622002755)
- [Vision-based robotic peg-in-hole research: integrating object recognition, positioning, and reinforcement learning (Springer IJAMT, 2024)](https://link.springer.com/article/10.1007/s00170-024-14482-y)
- [ActivePose: Active 6D Object Pose Estimation and Tracking for Robotic Manipulation (arXiv, 2025)](https://arxiv.org/html/2509.11364)
  抓取/插入过程中主动调相机视角消除位姿模糊，对伺服阶段防遮挡有启发。

---

## 推荐精读顺序

1. **01（模板匹配 baseline）** — 吃透流程和指标
2. **02（Keypoint R-CNN）** — 看现代方法怎么把误差做到 < 1 mm
3. **03（视觉柔顺装配）** — 视觉 → 力控的衔接
