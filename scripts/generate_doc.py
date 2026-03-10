#!/usr/bin/env python3
"""
生成《自动充电系统视觉对准软件说明书》Word 文档。

用法:
    conda run -n transfuser python scripts/generate_doc.py
"""

import os
import sys
import io
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DOC_DIR = os.path.join(PROJECT_ROOT, 'doc')
OUT_PATH = os.path.join(DOC_DIR, '自动充电系统视觉对准软件说明书.docx')
os.makedirs(DOC_DIR, exist_ok=True)

# source files for code references
SRC = {
    'aruco': os.path.join(PROJECT_ROOT, 'robovision/detection/aruco.py'),
    'pnp': os.path.join(PROJECT_ROOT, 'robovision/detection/pnp.py'),
    'chessboard': os.path.join(PROJECT_ROOT, 'robovision/detection/chessboard.py'),
    'kalman': os.path.join(PROJECT_ROOT, 'robovision/tracking/kalman.py'),
    'pose_smoother': os.path.join(PROJECT_ROOT, 'robovision/tracking/pose_smoother.py'),
    'transforms': os.path.join(PROJECT_ROOT, 'robovision/geometry/transforms.py'),
    'hand_eye': os.path.join(PROJECT_ROOT, 'robovision/calibration/hand_eye.py'),
    'base': os.path.join(PROJECT_ROOT, 'robovision/cameras/base.py'),
    'hikvision': os.path.join(PROJECT_ROOT, 'robovision/cameras/hikvision.py'),
    'jaka': os.path.join(PROJECT_ROOT, 'robovision/robot/jaka.py'),
    'loader': os.path.join(PROJECT_ROOT, 'robovision/config/loader.py'),
}

YAML_FILES = {
    'cameras': os.path.join(PROJECT_ROOT, 'config/cameras.yaml'),
    'markers': os.path.join(PROJECT_ROOT, 'config/markers.yaml'),
    'detection': os.path.join(PROJECT_ROOT, 'config/detection.yaml'),
    'robot': os.path.join(PROJECT_ROOT, 'config/robot.yaml'),
}


def read_lines(path, start=1, end=None):
    """Read lines [start, end] (1-indexed, inclusive)."""
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    if end is None:
        end = len(lines)
    return ''.join(lines[start - 1:end])


def read_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


# ===================================================================
# Matplotlib figure generators  (return PNG bytes)
# ===================================================================

def _fig_to_png(fig, dpi=150):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf


def _draw_box(ax, x, y, w, h, text, color='#4A90D9', fontsize=9, text_color='white'):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                         facecolor=color, edgecolor='#2C3E50', linewidth=1.2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fontsize, color=text_color, fontweight='bold',
            fontfamily='sans-serif')


def _draw_arrow(ax, x1, y1, x2, y2, color='#2C3E50'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))


def gen_system_arch():
    """System architecture diagram with 9 robovision sub-modules."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')
    ax.set_title('robovision System Architecture', fontsize=14, fontweight='bold', pad=15)

    # Top layer: scripts
    _draw_box(ax, 1, 6, 8, 0.7, 'Scripts Layer\n(collect_aruco_poses / collect_handeye_data / run_handeye_calib / verify_*)',
              color='#E74C3C', fontsize=8)

    # Middle layer: robovision modules
    modules = [
        (0.2, 4.5, 'cameras\n(base, hikvision,\nusb, rtsp, mecheye)', '#3498DB'),
        (2.2, 4.5, 'detection\n(aruco, pnp,\nchessboard)', '#2ECC71'),
        (4.2, 4.5, 'tracking\n(kalman,\npose_smoother)', '#9B59B6'),
        (6.2, 4.5, 'geometry\n(transforms)', '#E67E22'),
        (8.2, 4.5, 'config\n(loader)', '#1ABC9C'),
        (0.2, 3.0, 'calibration\n(hand_eye,\nintrinsic)', '#F39C12'),
        (2.2, 3.0, 'robot\n(jaka)', '#E74C3C'),
        (4.2, 3.0, 'io\n(pose_writer,\nimage_saver)', '#34495E'),
        (6.2, 3.0, 'visualization\n(draw_aruco)', '#16A085'),
    ]
    for x, y, txt, clr in modules:
        _draw_box(ax, x, y, 1.8, 1.2, txt, color=clr, fontsize=7)

    # Bottom layer: external deps
    _draw_box(ax, 0.5, 1.0, 2.5, 0.7, 'OpenCV / NumPy / SciPy', color='#7F8C8D', fontsize=8)
    _draw_box(ax, 3.5, 1.0, 2.5, 0.7, 'MVS SDK / jkrc SDK', color='#7F8C8D', fontsize=8)
    _draw_box(ax, 6.5, 1.0, 2.5, 0.7, 'PyYAML / Matplotlib', color='#7F8C8D', fontsize=8)

    # Arrows from scripts to modules
    for x_start in [1.1, 3.1, 5.1, 7.1, 9.1]:
        if x_start <= 9:
            _draw_arrow(ax, min(x_start, 9), 6, min(x_start, 9), 5.7)

    # Layer labels
    ax.text(0.05, 6.3, 'Application', fontsize=8, color='gray', rotation=90, va='center')
    ax.text(0.05, 4.0, 'Library', fontsize=8, color='gray', rotation=90, va='center')
    ax.text(0.05, 1.3, 'Dependencies', fontsize=8, color='gray', rotation=90, va='center')

    return _fig_to_png(fig)


def gen_data_pipeline():
    """Data acquisition pipeline: Camera -> Detection -> Tracking -> IO."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.5)
    ax.axis('off')
    ax.set_title('Data Acquisition Pipeline', fontsize=13, fontweight='bold', pad=10)

    boxes = [
        (0.3, 1.2, 1.8, 1.0, 'Camera\nInterface\n(read_frame)', '#3498DB'),
        (2.5, 1.2, 1.8, 1.0, 'Image\nPreprocessing\n(CLAHE+Morph)', '#2ECC71'),
        (4.7, 1.2, 1.8, 1.0, 'ArUco/Chess\nDetection\n(PnP Solve)', '#E67E22'),
        (6.9, 1.2, 1.8, 1.0, 'Kalman +\nPose Smooth\n(Filter)', '#9B59B6'),
        (6.9, 0.0, 1.8, 0.8, 'PoseFileWriter\nImageSaver', '#34495E'),
    ]
    for x, y, w, h, txt, clr in boxes:
        _draw_box(ax, x, y, w, h, txt, color=clr, fontsize=7)

    for i in range(3):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        y = 1.7
        _draw_arrow(ax, x1, y, x2, y)

    # Arrow down to IO
    _draw_arrow(ax, 7.8, 1.2, 7.8, 0.8)

    # Robot TCP input
    _draw_box(ax, 4.7, 0.0, 1.8, 0.8, 'JAKARobot\n(get_tcp_pose)', '#E74C3C', fontsize=7)
    _draw_arrow(ax, 5.6, 0.8, 5.6, 1.2)

    return _fig_to_png(fig)


def gen_calibration_arch():
    """Calibration subsystem architecture."""
    fig, ax = plt.subplots(1, 1, figsize=(9, 4))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 4)
    ax.axis('off')
    ax.set_title('Calibration & Verification Subsystem', fontsize=13, fontweight='bold', pad=10)

    _draw_box(ax, 0.3, 2.8, 2, 0.8, 'Chessboard\nDetector', '#2ECC71', fontsize=8)
    _draw_box(ax, 3, 2.8, 2, 0.8, 'Hand-Eye\nCalibration\n(TSAI)', '#F39C12', fontsize=8)
    _draw_box(ax, 6, 2.8, 2.5, 0.8, 'Geometry\nTransforms\n(euler/quat/matrix)', '#E67E22', fontsize=8)

    _draw_box(ax, 0.3, 1.3, 2, 0.8, 'Robot TCP\nData', '#E74C3C', fontsize=8)
    _draw_box(ax, 3, 1.3, 2, 0.8, 'Calibration\nResult\n(cam2gripper)', '#9B59B6', fontsize=8)
    _draw_box(ax, 6, 1.3, 2.5, 0.8, 'Verification\nScripts\n(pose chain)', '#1ABC9C', fontsize=8)

    _draw_arrow(ax, 2.3, 3.2, 3, 3.2)
    _draw_arrow(ax, 5, 3.2, 6, 3.2)
    _draw_arrow(ax, 1.3, 2.1, 1.3, 2.8)
    _draw_arrow(ax, 4, 2.8, 4, 2.1)
    _draw_arrow(ax, 5, 1.7, 6, 1.7)
    _draw_arrow(ax, 7.25, 2.8, 7.25, 2.1)

    return _fig_to_png(fig)


def gen_aruco_flowchart():
    """ArUco detection algorithm flowchart."""
    fig, ax = plt.subplots(1, 1, figsize=(4, 9))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_title('ArUco Detection Flow', fontsize=12, fontweight='bold', pad=10)

    steps = [
        (0.5, 8.0, 3, 0.6, 'Input: BGR Frame', '#3498DB'),
        (0.5, 7.0, 3, 0.6, 'CLAHE + GaussBlur +\nMorphology', '#2ECC71'),
        (0.5, 6.0, 3, 0.6, 'ArUco Marker\nDetection', '#E67E22'),
        (0.5, 5.0, 3, 0.6, 'Filter Valid IDs', '#F39C12'),
        (0.5, 4.0, 3, 0.6, 'Kalman Corner\nFiltering', '#9B59B6'),
        (0.5, 3.0, 3, 0.6, 'Sub-pixel\nRefinement', '#1ABC9C'),
        (0.5, 2.0, 3, 0.6, 'Multi-method PnP\n(IPPE_SQ + ITER)', '#E74C3C'),
        (0.5, 1.0, 3, 0.6, 'Pose Smoothing\n(SLERP + EMA)', '#8E44AD'),
        (0.5, 0.0, 3, 0.6, 'Output: Pose Dict\n{id: rvec, tvec, ...}', '#2C3E50'),
    ]
    for x, y, w, h, txt, clr in steps:
        _draw_box(ax, x, y, w, h, txt, color=clr, fontsize=7)

    for i in range(len(steps) - 1):
        _draw_arrow(ax, 2, steps[i][1], 2, steps[i + 1][1] + steps[i + 1][3])

    return _fig_to_png(fig)


def gen_anomaly_state_machine():
    """Anomaly gating state machine: OK <-> WARN <-> HOLD."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 4)
    ax.axis('off')
    ax.set_title('Anomaly Gating State Machine', fontsize=13, fontweight='bold', pad=10)

    _draw_box(ax, 0.5, 1.5, 1.8, 1.0, 'OK\n(Normal\nSmoothing)', '#2ECC71', fontsize=9)
    _draw_box(ax, 3.1, 1.5, 1.8, 1.0, 'WARN\n(Cautious\nSmoothing)', '#F39C12', fontsize=9)
    _draw_box(ax, 5.7, 1.5, 1.8, 1.0, 'HOLD\n(Use Previous\nPose)', '#E74C3C', fontsize=9)

    # OK -> WARN
    ax.annotate('', xy=(3.1, 2.2), xytext=(2.3, 2.2),
                arrowprops=dict(arrowstyle='->', color='#E67E22', lw=1.5))
    ax.text(2.7, 2.55, 'reproj > warn\nor jump > warn', fontsize=6, ha='center', color='#E67E22')

    # WARN -> OK
    ax.annotate('', xy=(2.3, 1.7), xytext=(3.1, 1.7),
                arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.5))
    ax.text(2.7, 1.25, 'normal frame', fontsize=6, ha='center', color='#27AE60')

    # WARN -> HOLD (via REJECT count)
    ax.annotate('', xy=(5.7, 2.2), xytext=(4.9, 2.2),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.5))
    ax.text(5.3, 2.55, 'reject_count\n>= confirm', fontsize=6, ha='center', color='#C0392B')

    # HOLD -> OK
    ax.annotate('', xy=(2.3, 1.5), xytext=(5.7, 1.5),
                arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.5,
                                connectionstyle='arc3,rad=0.3'))
    ax.text(4.0, 0.7, 'valid frame resets count', fontsize=6, ha='center', color='#27AE60')

    return _fig_to_png(fig)


def gen_coordinate_chain():
    """Hand-eye coordinate transformation chain."""
    fig, ax = plt.subplots(1, 1, figsize=(9, 3.5))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 3.5)
    ax.axis('off')
    ax.set_title('Coordinate Transformation Chain (Eye-in-Hand)', fontsize=13, fontweight='bold', pad=10)

    frames = [
        (0.3, 1.2, 1.5, 1.0, 'Robot\nBase', '#E74C3C'),
        (2.5, 1.2, 1.5, 1.0, 'Gripper\n(TCP)', '#F39C12'),
        (4.7, 1.2, 1.5, 1.0, 'Camera', '#3498DB'),
        (6.9, 1.2, 1.5, 1.0, 'Marker /\nTarget', '#2ECC71'),
    ]
    for x, y, w, h, txt, clr in frames:
        _draw_box(ax, x, y, w, h, txt, color=clr, fontsize=9)

    labels = [
        'T_base2gripper\n(Robot TCP)',
        'T_cam2gripper\n(Hand-Eye)',
        'T_marker2cam\n(PnP)',
    ]
    for i, lbl in enumerate(labels):
        x1 = frames[i][0] + frames[i][2]
        x2 = frames[i + 1][0]
        ymid = 1.7
        _draw_arrow(ax, x1, ymid, x2, ymid)
        ax.text((x1 + x2) / 2, 2.5, lbl, fontsize=7, ha='center', va='center',
                color='#2C3E50', fontstyle='italic')

    # Full chain formula
    ax.text(4.5, 0.5, r'$T_{base \to marker} = T_{base \to gripper} \cdot T_{gripper \to cam}^{-1} \cdot T_{cam \to marker}$',
            fontsize=10, ha='center', va='center', color='#2C3E50',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECF0F1', edgecolor='#BDC3C7'))

    return _fig_to_png(fig)


def gen_workflow():
    """Full workflow from calibration to online estimation."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis('off')
    ax.set_title('Complete Workflow: Calibration to Online Estimation', fontsize=13, fontweight='bold', pad=10)

    # Phase 1: Calibration
    ax.text(2.5, 4.5, 'Phase 1: Offline Calibration', fontsize=10, ha='center',
            fontweight='bold', color='#2C3E50')
    phase1 = [
        (0.3, 3.5, 1.8, 0.7, 'Intrinsic\nCalibration', '#3498DB'),
        (2.5, 3.5, 1.8, 0.7, 'Hand-Eye\nCalibration', '#F39C12'),
        (0.3, 2.5, 1.8, 0.7, 'Collect\nChessboard\nData', '#2ECC71'),
        (2.5, 2.5, 1.8, 0.7, 'Calibration\nResult\n(cam2gripper)', '#9B59B6'),
    ]
    for x, y, w, h, txt, clr in phase1:
        _draw_box(ax, x, y, w, h, txt, color=clr, fontsize=7)

    _draw_arrow(ax, 1.2, 3.2, 1.2, 3.5)
    _draw_arrow(ax, 2.1, 3.85, 2.5, 3.85)
    _draw_arrow(ax, 3.4, 3.5, 3.4, 3.2)

    # Phase 2: Online
    ax.text(7.5, 4.5, 'Phase 2: Online Estimation', fontsize=10, ha='center',
            fontweight='bold', color='#2C3E50')
    phase2 = [
        (5.5, 3.5, 1.8, 0.7, 'ArUco\nDetection\n(Real-time)', '#E67E22'),
        (7.7, 3.5, 1.8, 0.7, 'Pose\nEstimation\n(cam2marker)', '#1ABC9C'),
        (5.5, 2.5, 1.8, 0.7, 'Robot TCP\nQuery', '#E74C3C'),
        (7.7, 2.5, 1.8, 0.7, 'Target Pose\nin Base Frame', '#8E44AD'),
    ]
    for x, y, w, h, txt, clr in phase2:
        _draw_box(ax, x, y, w, h, txt, color=clr, fontsize=7)

    _draw_arrow(ax, 7.3, 3.85, 7.7, 3.85)
    _draw_arrow(ax, 6.4, 3.2, 6.4, 3.5)
    _draw_arrow(ax, 8.6, 3.5, 8.6, 3.2)

    # Connection between phases
    _draw_arrow(ax, 4.3, 2.9, 5.5, 2.9)
    ax.text(4.9, 3.15, 'cam2gripper', fontsize=7, ha='center', color='#9B59B6',
            fontstyle='italic')

    # Phase 3: Verification
    ax.text(5.0, 1.5, 'Phase 3: Verification', fontsize=10, ha='center',
            fontweight='bold', color='#2C3E50')
    _draw_box(ax, 3.0, 0.5, 1.8, 0.7, 'ArUco Motion\nConsistency', '#16A085', fontsize=7)
    _draw_box(ax, 5.2, 0.5, 1.8, 0.7, 'Pose Chain\nVerification', '#2980B9', fontsize=7)

    _draw_arrow(ax, 3.9, 1.2, 3.9, 0.5 + 0.7)
    _draw_arrow(ax, 6.1, 1.2, 6.1, 0.5 + 0.7)

    return _fig_to_png(fig)


# ===================================================================
# Document builder
# ===================================================================

def set_cell_shading(cell, color_hex):
    """Set table cell background color."""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_table_with_header(doc, headers, rows, col_widths=None):
    """Add a styled table to the document."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_shading(cell, '2C3E50')

    # Data rows
    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
            if r_idx % 2 == 1:
                set_cell_shading(cell, 'ECF0F1')

    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)

    return table


def add_code_block(doc, code_text, label=''):
    """Add a code block (monospace, gray background paragraph)."""
    if label:
        p = doc.add_paragraph()
        run = p.add_run(label)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

    for line in code_text.rstrip('\n').split('\n'):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(11)
        run = p.add_run(line)
        run.font.name = 'Courier New'
        run.font.size = Pt(7.5)
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)


def add_code_reference(doc, filepath, start, end):
    """Add an inline code reference note."""
    rel = os.path.relpath(filepath, PROJECT_ROOT)
    p = doc.add_paragraph()
    run = p.add_run(f'[Code Reference] {rel} Lines {start}-{end}')
    run.font.size = Pt(8)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)


def add_image_from_buf(doc, buf, width_inches=5.5):
    """Insert image from BytesIO buffer."""
    doc.add_picture(buf, width=Inches(width_inches))
    last_para = doc.paragraphs[-1]
    last_para.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_formula(doc, formula_text, description=''):
    """Add a formula block."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(formula_text)
    run.font.size = Pt(11)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    if description:
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run2 = p2.add_run(description)
        run2.font.size = Pt(9)
        run2.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)


# ===================================================================
# Main document generation
# ===================================================================

def build_document():
    doc = Document()

    # -- Page setup --
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    # -- Style defaults --
    style = doc.styles['Normal']
    style.font.name = 'SimSun'
    style.font.size = Pt(10.5)
    style.paragraph_format.line_spacing = Pt(18)
    # Set East Asian font
    style.element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')

    # ============================================================
    # Cover Page
    # ============================================================
    for _ in range(6):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('自动充电系统视觉对准软件说明书')
    run.bold = True
    run.font.size = Pt(26)
    run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('Automatic Charging System Visual Alignment Software Manual')
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)

    for _ in range(4):
        doc.add_paragraph()

    info_lines = [
        ('Version', 'v0.2'),
        ('Date', '2026-03-04'),
        ('Platform', 'NVIDIA Jetson (ARM64 / Tegra)'),
        ('Python', '3.8.18 (conda: transfuser)'),
    ]
    for label, value in info_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f'{label}: {value}')
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

    doc.add_page_break()

    # ============================================================
    # Table of Contents (placeholder)
    # ============================================================
    doc.add_heading('Table of Contents', level=1)
    p = doc.add_paragraph()
    # TOC field - will update when opened in Word
    fld_begin = parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin"/></w:r>')
    fld_code = parse_xml(f'<w:r {nsdecls("w")}><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText></w:r>')
    fld_sep = parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="separate"/></w:r>')
    fld_text = parse_xml(f'<w:r {nsdecls("w")}><w:t>[Right-click and select "Update Field" to generate TOC]</w:t></w:r>')
    fld_end = parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="end"/></w:r>')
    p._p.append(fld_begin)
    p._p.append(fld_code)
    p._p.append(fld_sep)
    p._p.append(fld_text)
    p._p.append(fld_end)

    doc.add_page_break()

    # ============================================================
    # 1. Terms and Definitions
    # ============================================================
    doc.add_heading('1 术语与定义', level=1)
    doc.add_paragraph('本章定义了本软件说明书中使用的专业术语和缩略语。')

    terms = [
        ('ArUco', 'Augmented Reality University of Cordoba', 'OpenCV 内置的二维码标记系统，用于快速检测和位姿估计。每个标记由唯一 ID 的黑白方格图案组成。'),
        ('PnP', 'Perspective-n-Point', '通过已知 3D 物体点与 2D 图像投影点的对应关系，求解相机位姿的算法。'),
        ('SLERP', 'Spherical Linear Interpolation', '球面线性插值，用于四元数旋转的平滑过渡，保证旋转路径在球面上均匀分布。'),
        ('EMA', 'Exponential Moving Average', '指数移动平均，用于平移向量的平滑滤波，近期数据权重指数递增。'),
        ('Kalman Filter', 'Kalman Filter', '最优线性递推滤波算法，用于角点坐标的时序平滑，降低检测噪声。'),
        ('TSAI', 'Tsai-Lenz Method', 'Roger Tsai 提出的手眼标定经典算法，通过求解 AX=XB 齐次方程获得相机与末端的刚体变换。'),
        ('Eye-in-Hand', 'Eye-in-Hand Configuration', '相机安装在机器人末端执行器上的手眼标定配置方式。相机随机器人运动。'),
        ('CLAHE', 'Contrast Limited Adaptive Histogram Equalization', '对比度受限自适应直方图均衡化，用于增强局部图像对比度，改善弱光条件下的检测效果。'),
        ('TCP', 'Tool Center Point', '工具中心点，机器人末端执行器的参考坐标点，表示为 [x, y, z, rx, ry, rz]。'),
        ('IPPE', 'Infinitesimal Plane-based Pose Estimation', '基于无穷小平面的位姿估计算法，OpenCV 中用于平面标记（如 ArUco）的快速 PnP 求解。'),
        ('Hand-Eye Calibration', 'Hand-Eye Calibration', '手眼标定，求解相机坐标系与机器人末端坐标系之间刚体变换关系的过程。'),
        ('Reprojection Error', 'Reprojection Error', '重投影误差，将 3D 点通过估计的位姿投影到图像平面后，与实际检测点的像素距离。是位姿精度的核心指标。'),
        ('Homogeneous Matrix', 'Homogeneous Transformation Matrix', '4x4 齐次变换矩阵，包含 3x3 旋转矩阵和 3x1 平移向量，表示刚体的位姿变换。'),
        ('Euler Angle (XYZ)', 'Euler Angle (Intrinsic XYZ)', 'XYZ 内旋欧拉角，依次绕自身 X、Y、Z 轴旋转，JAKA 机器人和本系统的默认旋转表示。'),
        ('MVS SDK', 'Machine Vision Software SDK', '海康威视机器视觉 SDK，提供工业相机的设备枚举、图像采集、格式转换等功能。'),
        ('jkrc', 'JAKA Robot Control', 'JAKA 协作机器人 Python SDK，提供机器人连接、位姿查询、运动控制等接口。'),
    ]

    add_table_with_header(doc,
        ['Term', 'Full Name', 'Definition'],
        [(t, fn, d) for t, fn, d in terms],
        col_widths=[3, 4, 9])

    doc.add_page_break()

    # ============================================================
    # 2. Functional Definition
    # ============================================================
    doc.add_heading('2 功能定义', level=1)

    doc.add_heading('2.1 系统总体功能描述', level=2)
    doc.add_paragraph(
        '自动充电系统视觉对准软件是一套基于机器视觉的工业级位姿检测系统，'
        '用于引导机器人末端执行器精确对准充电接口。系统由以下四大功能模块构成：'
    )
    funcs = [
        '相机标定：通过棋盘格图案完成相机内参标定，消除镜头畸变对检测精度的影响。',
        '手眼标定：采用 TSAI (AX=XB) 方法标定相机与机器人末端的刚体变换关系，建立视觉-运动坐标映射。',
        '目标检测：基于 ArUco 标记的实时检测与 PnP 位姿估计，集成 Kalman 滤波和 SLERP/EMA 平滑，输出稳定可靠的 6-DOF 位姿。',
        '位姿估计：通过坐标变换链（Base -> Gripper -> Camera -> Marker）将视觉检测结果映射到机器人基座坐标系，指导充电对准动作。',
    ]
    for f in funcs:
        doc.add_paragraph(f, style='List Bullet')

    doc.add_heading('2.2 功能需求表', level=2)
    fr_rows = [
        ('FR-01', 'Multi-camera support', 'Support Hikvision GigE, USB, RTSP, MechEye cameras via unified interface', 'High'),
        ('FR-02', 'ArUco multi-marker detection', 'Detect multiple ArUco markers with independent size configuration', 'High'),
        ('FR-03', 'Real-time pose estimation', 'Sub-pixel corner refinement + multi-method PnP with < 1px reproj error', 'High'),
        ('FR-04', 'Kalman corner filtering', 'Temporal smoothing of detected corners to reduce detection noise', 'Medium'),
        ('FR-05', 'Pose smoothing (SLERP+EMA)', 'Quaternion SLERP for rotation + EMA for translation, adaptive alpha', 'High'),
        ('FR-06', 'Anomaly gating (WARN/HOLD)', 'Detect and reject outlier poses via reprojection/angle/translation thresholds', 'High'),
        ('FR-07', 'Hand-eye calibration', 'TSAI method calibration with reprojection error analysis and quality scoring', 'High'),
        ('FR-08', 'YAML configuration', 'All parameters externalized to YAML files, no hardcoded constants', 'Medium'),
    ]
    add_table_with_header(doc,
        ['ID', 'Function', 'Description', 'Priority'],
        fr_rows,
        col_widths=[1.5, 3.5, 8, 1.5])

    doc.add_page_break()

    # ============================================================
    # 3. Software Design
    # ============================================================
    doc.add_heading('3 软件设计', level=1)

    # 3.1 Architecture
    doc.add_heading('3.1 软件架构设计', level=2)

    doc.add_heading('3.1.1 系统总体架构图', level=3)
    doc.add_paragraph(
        'robovision 库采用分层模块化架构，分为应用层（Scripts）、库层（robovision 9 个子模块）'
        '和依赖层（OpenCV、SDK 等第三方库）。各模块间通过明确的接口通信，实现高内聚低耦合。'
    )
    add_image_from_buf(doc, gen_system_arch(), 5.8)
    doc.add_paragraph('Figure 3-1: robovision System Architecture', style='Caption') if 'Caption' in [s.name for s in doc.styles] else doc.add_paragraph()

    doc.add_heading('3.1.2 数据采集子系统架构图', level=3)
    doc.add_paragraph(
        '数据采集流水线从相机取帧开始，经过图像预处理、标记检测、角点滤波、位姿平滑，'
        '最终输出平滑后的 6-DOF 位姿并保存到文件。同时从机器人查询 TCP 位姿作为配对数据。'
    )
    add_image_from_buf(doc, gen_data_pipeline(), 5.8)

    doc.add_heading('3.1.3 标定与验证子系统架构图', level=3)
    doc.add_paragraph(
        '标定子系统包含棋盘格检测、手眼标定（TSAI）、几何变换三个核心模块。'
        '标定结果（cam2gripper 变换矩阵）用于在线位姿估计和全链路验证。'
    )
    add_image_from_buf(doc, gen_calibration_arch(), 5.5)

    doc.add_page_break()

    # 3.2 Input/Output Signals
    doc.add_heading('3.2 输入信号与输出信号', level=2)

    doc.add_heading('3.2.1 ArUco 位姿采集软件输入信号', level=3)
    add_table_with_header(doc,
        ['Signal', 'Type', 'Source', 'Description'],
        [
            ('Camera frame', 'BGR image (HxWx3)', 'CameraInterface.read_frame()', 'Real-time camera image'),
            ('Camera intrinsics', '3x3 matrix + dist coeffs', 'cameras.yaml', 'Camera matrix K and distortion coefficients'),
            ('ArUco dictionary', 'Enum string', 'markers.yaml', 'e.g., DICT_4X4_50'),
            ('Marker sizes', 'Dict[int, float]', 'markers.yaml', 'Physical size (meters) per marker ID'),
            ('Robot TCP', '6-DOF pose', 'JAKARobot.get_tcp_pose()', '[x(m), y(m), z(m), rx, ry, rz] XYZ intrinsic'),
            ('Detection params', 'Struct', 'detection.yaml', 'Kalman, smoother, anomaly gate parameters'),
        ],
        col_widths=[2.5, 3, 3.5, 5])

    doc.add_heading('3.2.2 ArUco 位姿采集软件输出信号', level=3)
    add_table_with_header(doc,
        ['Signal', 'Type', 'Destination', 'Description'],
        [
            ('aruco_pose_idN.txt', 'CSV file', 'File system', 'x(m),y(m),z(m),rx,ry,rz per marker'),
            ('robot_tcp_idN.txt', 'CSV file', 'File system', 'Paired robot TCP for each marker detection'),
            ('Saved images', 'PNG files', 'File system', 'Annotated detection result images'),
            ('Real-time display', 'GUI window', 'Screen', 'Live detection overlay with pose info'),
        ],
        col_widths=[3, 2.5, 2.5, 6])

    doc.add_heading('3.2.3 手眼标定软件输入信号', level=3)
    add_table_with_header(doc,
        ['Signal', 'Type', 'Source', 'Description'],
        [
            ('Chessboard images', 'BGR frames', 'Camera', 'Multiple poses of chessboard pattern'),
            ('Camera intrinsics', '3x3 matrix + dist', 'cameras.yaml', 'Pre-calibrated camera parameters'),
            ('Chessboard params', 'pattern_size, square_size', 'markers.yaml', '(11,8) inner corners, 0.015m square'),
            ('Robot TCP poses', '6-DOF list', 'JAKARobot', 'TCP pose at each chessboard capture position'),
        ],
        col_widths=[3, 3, 2.5, 5.5])

    doc.add_heading('3.2.4 手眼标定软件输出信号', level=3)
    add_table_with_header(doc,
        ['Signal', 'Type', 'Destination', 'Description'],
        [
            ('board_to_cam.txt', 'CSV file', 'File system', 'Chessboard-to-camera poses for all captures'),
            ('robot_tcp.txt', 'CSV file', 'File system', 'Robot TCP poses paired with chessboard data'),
            ('hand_eye_result.txt', '4x4 matrix file', 'File system', 'cam2gripper transformation matrix'),
            ('Calibration quality', 'Console output', 'Logger', 'Mean error, std, quality label'),
        ],
        col_widths=[3, 2.5, 2.5, 6])

    doc.add_heading('3.2.5 目标位姿估计软件输入/输出信号', level=3)
    add_table_with_header(doc,
        ['Direction', 'Signal', 'Type', 'Description'],
        [
            ('Input', 'cam2gripper matrix', '4x4 ndarray', 'Hand-eye calibration result'),
            ('Input', 'Current marker pose', '6-DOF', 'Real-time ArUco detection result (cam frame)'),
            ('Input', 'Current robot TCP', '6-DOF', 'Robot end-effector pose (base frame)'),
            ('Output', 'Target pose (base frame)', '6-DOF', 'Marker position in robot base coordinates'),
            ('Output', 'Pose delta', 'translation + euler', 'Movement needed for alignment'),
        ],
        col_widths=[1.5, 3, 2.5, 7])

    doc.add_page_break()

    # 3.3 Algorithm Design
    doc.add_heading('3.3 算法设计与实现', level=2)

    # 3.3.1 Image Preprocessing
    doc.add_heading('3.3.1 图像预处理算法', level=3)
    doc.add_paragraph(
        '图像预处理流程包含 CLAHE 对比度增强、高斯模糊降噪、中值滤波、'
        '拉普拉斯边缘增强和形态学开闭操作。目的是提高 ArUco 标记在不同光照条件下的检测鲁棒性。'
    )
    doc.add_paragraph('Processing pipeline:')
    steps = [
        'Grayscale conversion (BGR -> Gray)',
        'CLAHE (clipLimit=2.0, tileGridSize=(8,8))',
        'Gaussian Blur (3x3)',
        'Median Blur (3)',
        'Laplacian edge enhancement (0.7 * denoised + 0.3 * edges)',
        'Morphological Open + Close (3x3 rect kernel)',
    ]
    for s in steps:
        doc.add_paragraph(s, style='List Number')

    add_code_block(doc, read_lines(SRC['aruco'], 125, 143),
                   'Code: ArucoDetector._preprocess() (aruco.py L125-143)')
    add_code_reference(doc, SRC['aruco'], 125, 143)

    # 3.3.2 ArUco Detection + PnP
    doc.add_heading('3.3.2 ArUco 多标记检测与 PnP 求解算法', level=3)
    doc.add_paragraph(
        '检测流程：预处理后调用 OpenCV ArUco API 检测标记角点，过滤有效 ID，'
        '对每个标记依次进行 Kalman 角点滤波、亚像素精化、多方法 PnP 求解（IPPE_SQ + ITERATIVE），'
        '选取重投影误差最小的解，再经过位姿平滑和异常门控后输出。'
    )
    add_image_from_buf(doc, gen_aruco_flowchart(), 3.0)

    doc.add_paragraph()
    doc.add_paragraph('PnP solver selects the best result among multiple methods:')
    add_code_block(doc, read_lines(SRC['pnp'], 44, 98),
                   'Code: solve_pnp_best() (pnp.py L44-98)')
    add_code_reference(doc, SRC['pnp'], 44, 98)
    doc.add_paragraph()
    doc.add_paragraph('Main detection loop:')
    add_code_reference(doc, SRC['aruco'], 166, 270)

    # 3.3.3 Kalman
    doc.add_heading('3.3.3 Kalman 角点滤波算法', level=3)
    doc.add_paragraph(
        '角点卡尔曼滤波器对 ArUco 标记的 4 个角点坐标（共 8 维状态向量）进行时序平滑。'
        '采用匀速模型（转移矩阵为单位阵），过程噪声 0.1，测量噪声 0.05。'
        '当标记丢失超过 lost_threshold（默认 30 帧）后自动清除缓存。'
    )
    doc.add_paragraph('State vector: [x0, y0, x1, y1, x2, y2, x3, y3] (4 corners x 2 coordinates)')
    add_code_block(doc, read_lines(SRC['kalman'], 17, 73),
                   'Code: KalmanCornerFilter (kalman.py L17-73)')
    add_code_reference(doc, SRC['kalman'], 17, 134)

    # 3.3.4 Pose Smoothing
    doc.add_heading('3.3.4 位姿平滑与异常检测算法', level=3)
    doc.add_paragraph(
        'MarkerPoseSmoother 集成了旋转 SLERP 平滑、平移 EMA 平滑、速度估计和异常帧门控。'
        '系统维护三种状态：OK（正常平滑）、WARN（保守平滑）、HOLD（使用上帧位姿）。'
    )

    doc.add_paragraph('Anomaly detection criteria:')
    anomaly_rows = [
        ('Reprojection error', '> reproj_warn_px (8.0)', '> reproj_max_px (20.0)'),
        ('Angle jump', '> angle_warn_deg (15.0)', '> angle_max_deg (40.0)'),
        ('Translation jump', '> trans_warn_m (0.03)', '> trans_max_m (0.12)'),
    ]
    add_table_with_header(doc,
        ['Metric', 'WARN Threshold', 'REJECT Threshold'],
        anomaly_rows,
        col_widths=[4, 5, 5])

    doc.add_paragraph()
    add_image_from_buf(doc, gen_anomaly_state_machine(), 5.5)

    doc.add_paragraph()
    doc.add_paragraph('Smoothing parameters:')
    smooth_params = [
        ('rot_alpha_normal', '0.35', 'SLERP step for normal state'),
        ('rot_alpha_cautious', '0.15', 'SLERP step for WARN state'),
        ('trans_alpha_normal', '0.40', 'EMA alpha for normal state'),
        ('trans_alpha_cautious', '0.15', 'EMA alpha for WARN state'),
        ('velocity_window', '5', 'Frames for motion estimation'),
        ('motion_threshold', '0.005', 'Motion detection threshold (m/frame)'),
        ('anomaly_confirm', '3', 'Consecutive rejects to trigger HOLD'),
    ]
    add_table_with_header(doc,
        ['Parameter', 'Default', 'Description'],
        smooth_params,
        col_widths=[3.5, 2, 8.5])

    add_code_reference(doc, SRC['pose_smoother'], 30, 257)

    # 3.3.5 Hand-Eye Calibration
    doc.add_heading('3.3.5 手眼标定算法 (TSAI)', level=3)
    doc.add_paragraph(
        '手眼标定求解相机坐标系与机器人末端坐标系之间的刚体变换 T_cam2gripper。'
        '采用 Eye-in-Hand 配置：相机固定在机器人末端。'
    )
    doc.add_paragraph('Mathematical formulation:')
    add_formula(doc,
        'AX = XB',
        'where A = T_gripper2base(i)^-1 * T_gripper2base(j), '
        'B = T_target2cam(i) * T_target2cam(j)^-1, X = T_cam2gripper')

    doc.add_paragraph()
    doc.add_paragraph('Verification principle: the target position in base frame should be constant:')
    add_formula(doc,
        'T_base_target = T_gripper2base * T_cam2gripper * T_target2cam',
        'Standard deviation of T_base_target across all captures indicates calibration quality')

    doc.add_paragraph()
    doc.add_paragraph('Quality scoring:')
    quality_rows = [
        ('< 2 mm', 'Excellent'),
        ('2 - 5 mm', 'Good'),
        ('5 - 10 mm', 'Fair'),
        ('> 10 mm', 'Poor'),
    ]
    add_table_with_header(doc,
        ['Average Error', 'Quality Label'],
        quality_rows,
        col_widths=[5, 5])

    add_code_reference(doc, SRC['hand_eye'], 58, 170)

    # 3.3.6 Pose Chain
    doc.add_heading('3.3.6 运动链位姿计算算法', level=3)
    doc.add_paragraph(
        '通过坐标变换链将视觉检测结果映射到机器人基座坐标系。'
        '核心公式基于刚体变换的链式法则。'
    )
    add_image_from_buf(doc, gen_coordinate_chain(), 5.5)

    doc.add_paragraph()
    add_formula(doc,
        'T_base_target = T_base_gripper * T_gripper_cam^-1 * T_cam_target',
        'Chain: Robot Base -> Gripper (TCP) -> Camera -> Target (Marker)')

    doc.add_paragraph()
    doc.add_paragraph(
        'The compute_new_tool_pose() function calculates the required robot pose '
        'to reach a new target position based on the hand-eye calibration result:'
    )
    add_code_block(doc, read_lines(SRC['transforms'], 201, 226),
                   'Code: compute_new_tool_pose() (transforms.py L201-226)')
    add_code_reference(doc, SRC['transforms'], 201, 245)

    # 3.3.7 Chessboard Detection
    doc.add_heading('3.3.7 棋盘格检测算法', level=3)
    doc.add_paragraph(
        '棋盘格检测用于手眼标定数据采集阶段。使用 OpenCV findChessboardCorners() '
        '检测内角点，经亚像素精化后通过 solvePnP 估计棋盘格到相机的位姿。'
    )
    doc.add_paragraph('Detection steps:')
    chess_steps = [
        'Convert to grayscale',
        'findChessboardCorners() with pattern_size (11, 8)',
        'cornerSubPix() refinement (win=11, maxIter=30)',
        'solvePnP() for board-to-camera pose',
        'Compute reprojection error',
    ]
    for s in chess_steps:
        doc.add_paragraph(s, style='List Number')
    add_code_reference(doc, SRC['chessboard'], 26, 151)

    doc.add_page_break()

    # 3.4 Key Code Sections
    doc.add_heading('3.4 关键代码', level=2)
    doc.add_paragraph(
        '本节内嵌各模块最核心的代码片段，完整源码以引用方式标注文件名和行号范围。'
    )

    # 3.4.1 Camera abstraction
    doc.add_heading('3.4.1 相机抽象层核心代码', level=3)
    doc.add_paragraph('CameraInterface defines the unified camera API (ABC pattern):')
    add_code_block(doc, read_lines(SRC['base'], 44, 93),
                   'Code: CameraInterface ABC (base.py L44-93)')
    add_code_reference(doc, SRC['hikvision'], 67, 242)

    # 3.4.2 ArUco detector
    doc.add_heading('3.4.2 ArUco 检测器核心代码', level=3)
    doc.add_paragraph('The detect() method is the main entry point for marker detection:')
    add_code_block(doc, read_lines(SRC['aruco'], 166, 270),
                   'Code: ArucoDetector.detect() (aruco.py L166-270)')
    add_code_reference(doc, SRC['aruco'], 37, 280)

    # 3.4.3 Pose smoother
    doc.add_heading('3.4.3 位姿平滑器核心代码', level=3)
    doc.add_paragraph('The smooth() method implements anomaly gating + SLERP/EMA smoothing:')
    add_code_block(doc, read_lines(SRC['pose_smoother'], 112, 234),
                   'Code: MarkerPoseSmoother.smooth() (pose_smoother.py L112-234)')
    add_code_reference(doc, SRC['pose_smoother'], 30, 257)

    # 3.4.4 Geometry transforms
    doc.add_heading('3.4.4 几何变换核心代码', level=3)
    doc.add_paragraph('Core transformation utilities (euler, quaternion, pose matrix):')
    add_code_block(doc, read_lines(SRC['transforms'], 25, 101),
                   'Code: euler_to_rotmat + pose_to_matrix (transforms.py L25-101)')
    add_code_reference(doc, SRC['transforms'], 25, 245)

    # 3.4.5 Hand-eye calibration
    doc.add_heading('3.4.5 手眼标定核心代码', level=3)
    doc.add_paragraph('Complete calibration pipeline (calibration + error computation):')
    add_code_block(doc, read_lines(SRC['hand_eye'], 147, 170),
                   'Code: run_calibration() (hand_eye.py L147-170)')
    add_code_reference(doc, SRC['hand_eye'], 22, 243)

    # 3.4.6 JAKA robot interface
    doc.add_heading('3.4.6 JAKA 机器人接口代码', level=3)
    doc.add_paragraph('Robot TCP pose query with unit conversion (mm->m, rad->deg):')
    add_code_block(doc, read_lines(SRC['jaka'], 87, 113),
                   'Code: JAKARobot.get_tcp_pose() (jaka.py L87-113)')
    add_code_reference(doc, SRC['jaka'], 31, 143)

    # 3.4.7 Config loader
    doc.add_heading('3.4.7 配置加载器代码', level=3)
    doc.add_paragraph('Config class provides lazy-loaded access to all YAML configuration:')
    add_code_block(doc, read_lines(SRC['loader'], 129, 210),
                   'Code: Config class (loader.py L129-210)')
    add_code_reference(doc, SRC['loader'], 26, 249)

    doc.add_page_break()

    # 3.5 Exception Handling
    doc.add_heading('3.5 异常处理', level=2)

    doc.add_heading('3.5.1 相机连接异常处理', level=3)
    doc.add_paragraph(
        'HikvisionCamera.open() 在以下情况抛出 RuntimeError：'
    )
    exc_cam = [
        'MVS SDK 未安装或路径错误 -> ImportError wrapped in RuntimeError',
        'No camera devices found -> RuntimeError("未找到海康相机")',
        'Device index out of range -> ValueError',
        'CreateHandle / OpenDevice / StartGrabbing failure -> RuntimeError with specific message',
    ]
    for e in exc_cam:
        doc.add_paragraph(e, style='List Bullet')
    doc.add_paragraph(
        'USBCamera and RTSPCamera use cv2.VideoCapture, which returns False on read_frame() '
        'without raising exceptions. The caller checks the success flag.'
    )

    doc.add_heading('3.5.2 机器人通信异常处理', level=3)
    doc.add_paragraph(
        'JAKARobot wraps all SDK calls in try-except blocks. Connection failures are logged '
        'and connect() returns False. get_tcp_pose() returns None on any error, allowing '
        'the caller to skip data collection for that frame without crashing.'
    )

    doc.add_heading('3.5.3 检测异常处理（异常门控 WARN/HOLD 机制）', level=3)
    doc.add_paragraph(
        'MarkerPoseSmoother implements a three-level anomaly gating mechanism:'
    )
    anomaly_handling = [
        'NORMAL: All metrics within thresholds -> apply normal smoothing (alpha_normal)',
        'WARN: Any metric exceeds warn threshold but below max -> apply cautious smoothing (alpha_cautious)',
        'REJECT: Any metric exceeds max threshold -> increment anomaly counter',
        'HOLD: Consecutive reject count >= anomaly_confirm (3) -> output previous frame pose, '
        'status="HOLD", method="HOLD"',
        'Recovery: A single normal frame resets anomaly_count to 0, returning to OK state',
    ]
    for a in anomaly_handling:
        doc.add_paragraph(a, style='List Bullet')

    doc.add_heading('3.5.4 文件 I/O 异常处理', level=3)
    doc.add_paragraph(
        'PoseFileWriter creates output directories automatically (os.makedirs with exist_ok=True). '
        'File write errors are caught and logged without interrupting the main detection loop. '
        'Config loader raises FileNotFoundError with a descriptive message if YAML files are missing.'
    )

    doc.add_page_break()

    # ============================================================
    # 4. User Guide
    # ============================================================
    doc.add_heading('4 使用说明', level=1)

    doc.add_heading('4.1 环境安装与配置', level=2)
    doc.add_paragraph('System requirements and installation steps:')

    env_rows = [
        ('Operating System', 'Linux (Ubuntu 18.04+ / L4T)', 'Tested on Jetson Tegra L4T'),
        ('Python', '3.8.18', 'conda environment: transfuser'),
        ('OpenCV', '4.x (with aruco module)', 'pip install opencv-contrib-python'),
        ('NumPy', '>= 1.20', 'Core numerical library'),
        ('SciPy', '>= 1.7', 'Rotation class for euler conversions'),
        ('PyYAML', '>= 5.0', 'Configuration file parsing'),
        ('Matplotlib', '>= 3.5', 'Visualization and plotting'),
        ('MVS SDK', 'Hikvision MVS 3.x', '/opt/MVS/ (aarch64)'),
        ('JAKA SDK', 'jkrc Python SDK', 'HD/jaka-python-sdk/'),
    ]
    add_table_with_header(doc,
        ['Component', 'Version', 'Notes'],
        env_rows,
        col_widths=[3, 3, 8])

    doc.add_paragraph()
    doc.add_paragraph('Network configuration:')
    net_rows = [
        ('JAKA Robot', '192.168.1.106', 'TCP/IP, same subnet as host'),
        ('Hikvision Camera', 'GigE (auto enumeration)', 'Jumbo frame recommended'),
        ('MechEye Camera', '192.168.1.20', 'Mech-Eye Viewer for initial setup'),
    ]
    add_table_with_header(doc,
        ['Device', 'Address', 'Notes'],
        net_rows,
        col_widths=[3, 3.5, 7.5])

    doc.add_paragraph()
    doc.add_paragraph('Conda environment activation:')
    add_code_block(doc, textwrap.dedent('''\
        conda activate transfuser
        export LD_LIBRARY_PATH=/home/nvidia/data/hd/HD/jaka-python-sdk:$LD_LIBRARY_PATH
        cd /home/nvidia/data/hd/HD
    '''))

    doc.add_heading('4.2 相机内参标定流程', level=2)
    doc.add_paragraph('Steps for camera intrinsic calibration:')
    intrinsic_steps = [
        'Prepare a chessboard pattern (11x8 inner corners, 15mm square size)',
        'Capture 15-30 images at different angles and distances',
        'Run the C++ calibration tool in intrinsic_calib/ directory',
        'Import results: python scripts/import_intrinsics.py',
        'Verify calibration: python scripts/verify_intrinsic.py --camera hikvision_normal',
    ]
    for s in intrinsic_steps:
        doc.add_paragraph(s, style='List Number')

    doc.add_heading('4.3 手眼标定流程', level=2)
    doc.add_paragraph('Steps for hand-eye calibration:')
    handeye_steps = [
        'Fix chessboard target in the workspace (must remain stationary)',
        'Connect to robot: ensure JAKA controller is powered on and reachable at 192.168.1.106',
        'Run data collection:\n  python scripts/collect_handeye_data.py --camera hikvision_normal',
        'Move robot to 15-20 different poses, press "s" to save each pair (board_to_cam + robot_tcp)',
        'Run calibration:\n  python scripts/run_handeye_calib.py --data-dir <output_dir>',
        'Check results: mean error < 2mm = excellent, < 5mm = good',
        'Result saved to: hand_eye_result.txt (4x4 matrix)',
    ]
    for s in handeye_steps:
        doc.add_paragraph(s, style='List Number')

    doc.add_heading('4.4 ArUco 位姿采集流程', level=2)
    doc.add_paragraph('Steps for ArUco marker pose collection:')
    aruco_steps = [
        'Configure markers in config/markers.yaml (dictionary, valid_ids, sizes)',
        'Run collection:\n  python scripts/collect_aruco_poses.py --camera hikvision_normal [--robot]',
        'System displays real-time detection with pose overlay',
        'Press "s" to save current poses (aruco_pose_idN.txt + robot_tcp_idN.txt)',
        'Press "q" to quit',
        'Output files are CSV format: x(m), y(m), z(m), rx(deg), ry(deg), rz(deg)',
    ]
    for s in aruco_steps:
        doc.add_paragraph(s, style='List Number')

    doc.add_heading('4.5 目标位姿估计流程', level=2)
    doc.add_paragraph(
        'Online target pose estimation uses the hand-eye calibration result to map '
        'detected marker poses from camera frame to robot base frame.'
    )
    estimate_steps = [
        'Load hand-eye result: hand_eye_result.txt',
        'Start ArUco detection (real-time)',
        'For each detected marker, compute:\n'
        '  T_base_marker = T_base_gripper * T_cam2gripper^-1 * T_cam_marker',
        'Output target pose in base coordinates for robot motion planning',
    ]
    for s in estimate_steps:
        doc.add_paragraph(s, style='List Number')

    doc.add_heading('4.6 精度验证流程', level=2)

    doc.add_heading('4.6.1 ArUco 运动一致性验证', level=3)
    doc.add_paragraph(
        'Verify that ArUco-detected pose changes are consistent with robot motion commands. '
        'The script verify_aruco_motion.py compares visual pose deltas with robot TCP deltas.'
    )

    doc.add_heading('4.6.2 全链路精度验证', level=3)
    doc.add_paragraph(
        'End-to-end verification using verify_pose_chain.py:\n'
        '1. Capture marker pose at position A (ArUco detection + robot TCP)\n'
        '2. Move robot to position B, capture again\n'
        '3. Compute predicted target position in base frame for both poses\n'
        '4. Compare: target position should be identical (delta < 1mm for excellent calibration)'
    )

    doc.add_page_break()

    # ============================================================
    # 5. Configuration Files
    # ============================================================
    doc.add_heading('5 配置文件说明', level=1)

    doc.add_heading('5.1 cameras.yaml', level=2)
    doc.add_paragraph('Camera intrinsics and connection parameters for all supported cameras.')
    add_code_block(doc, read_file(YAML_FILES['cameras']),
                   'config/cameras.yaml')

    doc.add_heading('5.2 markers.yaml', level=2)
    doc.add_paragraph('ArUco marker and chessboard calibration board configuration.')
    add_code_block(doc, read_file(YAML_FILES['markers']),
                   'config/markers.yaml')

    doc.add_heading('5.3 detection.yaml', level=2)
    doc.add_paragraph('Detection, filtering, and anomaly gating parameters.')
    add_code_block(doc, read_file(YAML_FILES['detection']),
                   'config/detection.yaml')

    doc.add_heading('5.4 robot.yaml', level=2)
    doc.add_paragraph('JAKA robot connection and pose convention settings.')
    add_code_block(doc, read_file(YAML_FILES['robot']),
                   'config/robot.yaml')

    doc.add_page_break()

    # ============================================================
    # Appendix A: Coordinate Systems
    # ============================================================
    doc.add_heading('Appendix A: Coordinate Systems and Euler Angle Conventions', level=1)

    doc.add_heading('A.1 Coordinate frames', level=2)
    coord_rows = [
        ('Robot Base', 'Fixed world reference', 'Origin at robot base, Z up'),
        ('Gripper (TCP)', 'Robot end-effector', 'Moves with robot, reported by controller'),
        ('Camera', 'Camera optical frame', 'Z forward (optical axis), X right, Y down'),
        ('Marker', 'ArUco marker frame', 'Origin at marker center, Z perpendicular to surface'),
        ('Chessboard', 'Calibration target', 'Origin at first corner, XY on board plane'),
    ]
    add_table_with_header(doc,
        ['Frame', 'Description', 'Notes'],
        coord_rows,
        col_widths=[3, 4, 7])

    doc.add_heading('A.2 Euler angle conventions', level=2)
    euler_rows = [
        ('XYZ Intrinsic', 'R = Rx * Ry * Rz', 'JAKA robot, ArUco detection output, default'),
        ('ZYX Intrinsic', 'R = Rz * Ry * Rx', 'Some verification scripts (legacy)'),
    ]
    add_table_with_header(doc,
        ['Convention', 'Formula', 'Usage'],
        euler_rows,
        col_widths=[3, 4, 7])

    doc.add_paragraph()
    doc.add_paragraph(
        'IMPORTANT: All euler angles in this system are in degrees (not radians). '
        'The JAKA robot controller uses radians internally, so the JAKARobot.get_tcp_pose() '
        'method converts to degrees before returning. Similarly, translations are converted '
        'from millimeters to meters.'
    )

    doc.add_page_break()

    # ============================================================
    # Appendix B: Data File Formats
    # ============================================================
    doc.add_heading('Appendix B: Data File Format Specifications', level=1)

    doc.add_heading('B.1 Pose data files (CSV)', level=2)
    doc.add_paragraph('Files: aruco_pose_idN.txt, robot_tcp_idN.txt, board_to_cam.txt, robot_tcp.txt')
    doc.add_paragraph('Format: comma-separated, one pose per line')
    add_code_block(doc, textwrap.dedent('''\
        # Format: x(m), y(m), z(m), rx(deg), ry(deg), rz(deg)
        # Euler convention: XYZ intrinsic rotation
        0.123456, 0.234567, 0.345678, 12.34, -5.67, 89.01
        0.124000, 0.235000, 0.346000, 12.50, -5.80, 89.10
    '''))

    doc.add_heading('B.2 Hand-eye result file', level=2)
    doc.add_paragraph('File: hand_eye_result.txt')
    doc.add_paragraph('Format: 4x4 homogeneous transformation matrix (cam2gripper), space-separated')
    add_code_block(doc, textwrap.dedent('''\
        # 4x4 cam2gripper transformation matrix
        # Translation unit: millimeters
         0.99876543  0.01234567 -0.04567890  12.34567890
        -0.01345678  0.99987654  0.00789012 -23.45678901
         0.04556789 -0.00850123  0.99892345  45.67890123
         0.00000000  0.00000000  0.00000000   1.00000000
    '''))

    doc.add_heading('B.3 Intrinsic calibration file', level=2)
    doc.add_paragraph('File: intrinsic_calib/intrinsic.txt')
    doc.add_paragraph('Format: tab-separated, two sets of camera parameters')
    add_code_block(doc, textwrap.dedent('''\
        # Set 1: Camera matrix (fx, 0, cx, 0, fy, cy, 0, 0, 1)
        # followed by distortion coefficients (k1, k2, p1, p2, k3)
        3503.78\t0.0\t1203.13\t0.0\t3503.50\t1061.96\t0.0\t0.0\t1.0
        -0.044741\t0.248489\t0.000704809\t-0.00125216\t0.0953588
    '''))

    doc.add_page_break()

    # ============================================================
    # Appendix C: Code Reference Index
    # ============================================================
    doc.add_heading('Appendix C: Code Reference Index', level=1)
    doc.add_paragraph(
        'Complete index of all source code files referenced in this document, '
        'with line number ranges for each functional section.'
    )

    ref_rows = [
        ('robovision/cameras/base.py', '44-93', 'CameraInterface ABC + CameraIntrinsics'),
        ('robovision/cameras/hikvision.py', '67-242', 'HikvisionCamera (GigE/USB3)'),
        ('robovision/detection/aruco.py', '37-280', 'ArucoDetector (full class)'),
        ('robovision/detection/aruco.py', '125-143', '_preprocess() image preprocessing'),
        ('robovision/detection/aruco.py', '166-270', 'detect() main detection loop'),
        ('robovision/detection/pnp.py', '44-98', 'solve_pnp_best() multi-method PnP'),
        ('robovision/detection/pnp.py', '16-41', 'calc_reproj_error()'),
        ('robovision/detection/chessboard.py', '26-151', 'ChessboardDetector (full class)'),
        ('robovision/tracking/kalman.py', '17-73', 'KalmanCornerFilter'),
        ('robovision/tracking/kalman.py', '75-134', 'MarkerKalmanCache'),
        ('robovision/tracking/pose_smoother.py', '30-257', 'MarkerPoseSmoother (full class)'),
        ('robovision/tracking/pose_smoother.py', '112-234', 'smooth() anomaly gating + smoothing'),
        ('robovision/geometry/transforms.py', '25-101', 'euler/pose conversion functions'),
        ('robovision/geometry/transforms.py', '107-181', 'quaternion utilities (rotmat_to_quat, SLERP)'),
        ('robovision/geometry/transforms.py', '201-245', 'compute_new_tool_pose() + compute_tool_delta()'),
        ('robovision/calibration/hand_eye.py', '58-99', 'hand_eye_calibration() TSAI method'),
        ('robovision/calibration/hand_eye.py', '102-144', 'compute_reprojection_error()'),
        ('robovision/calibration/hand_eye.py', '147-170', 'run_calibration() complete pipeline'),
        ('robovision/robot/jaka.py', '31-143', 'JAKARobot (full class)'),
        ('robovision/robot/jaka.py', '87-113', 'get_tcp_pose() with unit conversion'),
        ('robovision/config/loader.py', '26-127', 'Data classes (CameraConfig, MarkerConfig, etc.)'),
        ('robovision/config/loader.py', '129-249', 'Config class + get_config()'),
    ]
    add_table_with_header(doc,
        ['File Path', 'Lines', 'Description'],
        ref_rows,
        col_widths=[5, 2, 7])

    doc.add_paragraph()

    # Full workflow diagram at the end
    doc.add_page_break()
    doc.add_heading('Appendix D: Complete Workflow Diagram', level=1)
    add_image_from_buf(doc, gen_workflow(), 6.0)

    # -- Save --
    doc.save(OUT_PATH)
    print(f"Document saved: {OUT_PATH}")


if __name__ == '__main__':
    build_document()
