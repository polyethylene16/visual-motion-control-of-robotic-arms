from typing import List, Tuple, Optional, Union

import cv2
import numpy as np
import onnxruntime
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation as R

# 类别定义
CLASSES = ['class0', 'class1']


class YOLOv5:
    def __init__(self, onnx_path: str):
        self.onnx_session = onnxruntime.InferenceSession(
            onnx_path, 
            providers=['CUDAExecutionProvider']
        )
        self.input_name = self._get_input_name()
        self.output_name = self._get_output_name()

    def _get_input_name(self) -> List[str]:
        return [node.name for node in self.onnx_session.get_inputs()]

    def _get_output_name(self) -> List[str]:
        return [node.name for node in self.onnx_session.get_outputs()]

    def _get_input_feed(self, img_tensor: np.ndarray) -> dict:
        return {name: img_tensor for name in self.input_name}

    def inference(self, image: Union[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        # 加载图像
        if isinstance(image, str):
            img = cv2.imread(image)
        elif isinstance(image, np.ndarray):
            img = image
        else:
            raise ValueError("Input must be a file path (str) or an image array (np.ndarray)")

        if img is None:
            raise ValueError("Image not loaded correctly. Check the input path or image data.")
        
        # if len(img.shape) == 2:
        #     img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # 预处理
        or_img = cv2.resize(img, (640, 640))
        if len(img.shape)==2:
            or_img = cv2.cvtColor(or_img, cv2.COLOR_GRAY2BGR)
        _img = or_img[:, :, ::-1].transpose(2, 0, 1)  # BGR2RGB 和 HWC2CHW
        _img = _img.astype(dtype=np.float32)
        _img /= 255.0
        _img = np.expand_dims(_img, axis=0)

        # 推理
        input_feed = self._get_input_feed(_img)
        pred = self.onnx_session.run(None, input_feed)[0]

        return pred, img


def nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    areas = (y2 - y1 + 1) * (x2 - x1 + 1)
    scores = dets[:, 4]

    keep = []
    index = scores.argsort()[::-1]

    while index.size > 0:
        i = index[0]
        keep.append(i)

        x11 = np.maximum(x1[i], x1[index[1:]])
        y11 = np.maximum(y1[i], y1[index[1:]])
        x22 = np.minimum(x2[i], x2[index[1:]])
        y22 = np.minimum(y2[i], y2[index[1:]])

        w = np.maximum(0, x22 - x11 + 1)
        h = np.maximum(0, y22 - y11 + 1)

        overlaps = w * h
        ious = overlaps / (areas[i] + areas[index[1:]] - overlaps)

        idx = np.where(ious <= thresh)[0]
        index = index[idx + 1]

    return keep


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def filter_box(org_box: np.ndarray, conf_thres: float, iou_thres: float) -> np.ndarray:
    org_box = np.squeeze(org_box)
    # print(org_box[..., 4])
    conf = org_box[..., 4] > conf_thres
    box = org_box[conf == True]
    # print(box)

    # 获取类别
    cls_conf = box[..., 5:]
    cls = [int(np.argmax(c)) for c in cls_conf]
    all_cls = list(set(cls))

    output = []
    for curr_cls in all_cls:
        curr_cls_box = []
        for j in range(len(cls)):
            if cls[j] == curr_cls:
                box[j][5] = curr_cls
                curr_cls_box.append(box[j][:6])

        curr_cls_box = np.array(curr_cls_box)
        curr_cls_box = xywh2xyxy(curr_cls_box)
        curr_out_box = nms(curr_cls_box, iou_thres)

        for k in curr_out_box:
            output.append(curr_cls_box[k])

    return np.array(output)


def draw(image: np.ndarray, box_data: np.ndarray) -> None:
    boxes = box_data[..., :4].astype(np.int32)
    scores = box_data[..., 4]
    classes = box_data[..., 5].astype(np.int32)

    for box, score, cl in zip(boxes, scores, classes):
        top, left, right, bottom = box
        print(f'class: {CLASSES[cl]}, score: {score}')
        print(f'box coordinate left,top,right,down: [{top}, {left}, {right}, {bottom}]')

        cv2.rectangle(image, (top, left), (right, bottom), (255, 0, 0), 2)
        cv2.putText(
            image, f'{CLASSES[cl]} {score:.2f}',
            (top, left),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2
        )


def clip(image: np.ndarray, box_data: np.ndarray) -> Optional[Tuple]:
    if box_data.shape[0] != 1:
        return None

    height, width = image.shape[:2]
    scale_h = height / 640
    scale_w = width / 640

    box_data = np.squeeze(box_data)
    left, top, right, bottom = box_data[:4].astype(np.int32)

    _top = int(top * scale_h)
    _bottom = int(bottom * scale_h)
    _left = int(left * scale_w)
    _right = int(right * scale_w)

    return image[_top:_bottom, _left:_right], _top, _left, _bottom, _right