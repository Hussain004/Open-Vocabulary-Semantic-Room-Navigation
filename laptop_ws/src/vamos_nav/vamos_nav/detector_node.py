#!/usr/bin/env python3
"""
detector_node.py  —  Runs on the LAPTOP (GPU/CPU-heavy YOLO-World inference)
Subscribes to COMPRESSED images from the Pi 5, decompresses, runs YOLO-World,
and publishes semantic detections.

  - Subscribes to /camera/image_raw/compressed  (CompressedImage, from Pi 5)
  - Publishes  /yolo_detection   (String, JSON — best detection of current target)
  - Publishes  /yolo_context     (String, JSON — all detections this frame)
  - Publishes  /yolo_debug_image/compressed (CompressedImage — annotated frame)
"""

import time
import threading
import queue

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import json
import numpy as np

import torch
torch.set_num_threads(16)
torch.set_num_interop_threads(2)

ALL_CLASSES = [
    'potted plant', 'ball', 'teddy bear',
    'traffic cone', 'backpack', 'blue hat',
    'bowl', 'mug', 'bottle', 'racquet', 'tv', 'keyboard', 'mouse',
]


class DetectorNode(Node):

    @staticmethod
    def _normalize_label(label: str) -> str:
        return str(label).strip().lower().replace(' ', '_')

    def __init__(self):
        super().__init__('detector_node')

        self.declare_parameter('target_object',        'fire extinguisher')
        self.declare_parameter('confidence_threshold',  0.20)
        self.declare_parameter('image_width',           848)
        self.declare_parameter('hfov_deg',              80.0)
        self.declare_parameter('model_path',           'yolov8s-worldv2.pt')
        self.declare_parameter('qos_reliability',      'best_effort')
        self.declare_parameter('stats_period_sec',      5.0)
        self.declare_parameter('inference_width',       640)
        self.declare_parameter('inference_height',      360)
        self.declare_parameter('max_inference_fps',     10.0)
        self.declare_parameter('jpeg_quality',          75)

        self.target           = self.get_parameter('target_object').value
        self.conf_thresh      = self.get_parameter('confidence_threshold').value
        self.img_width        = self.get_parameter('image_width').value
        self.hfov             = self.get_parameter('hfov_deg').value
        model_path            = self.get_parameter('model_path').value
        self.stats_period_sec = float(self.get_parameter('stats_period_sec').value)
        self.qos_reliability_name = str(
            self.get_parameter('qos_reliability').value).strip().lower()
        self.infer_w          = int(self.get_parameter('inference_width').value)
        self.infer_h          = int(self.get_parameter('inference_height').value)
        self.max_infer_fps    = float(self.get_parameter('max_inference_fps').value)
        self.jpeg_quality     = int(self.get_parameter('jpeg_quality').value)
        self._last_infer_t    = 0.0

        if self.stats_period_sec <= 0.0:
            self.stats_period_sec = 5.0
        if self.qos_reliability_name not in ('best_effort', 'reliable'):
            self.qos_reliability_name = 'best_effort'
        if (self.infer_w == 0) != (self.infer_h == 0):
            self.infer_w = 0; self.infer_h = 0
        if self.max_infer_fps < 0.0:
            self.max_infer_fps = 0.0

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE
                if self.qos_reliability_name == 'reliable'
                else ReliabilityPolicy.BEST_EFFORT,
        )

        self.get_logger().info('Loading YOLO-World model...')
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.model.set_classes(ALL_CLASSES)

        infer_size_str = f'{self.infer_w}x{self.infer_h}' \
            if self.infer_w > 0 else 'native'
        infer_fps_str = f'{self.max_infer_fps:.1f}' \
            if self.max_infer_fps > 0.0 else 'unlimited'

        self.get_logger().info(
            f'Model loaded.\n'
            f'  Target         : [{self.target}]\n'
            f'  Watching       : {ALL_CLASSES}\n'
            f'  Inference size : {infer_size_str}\n'
            f'  Max infer FPS  : {infer_fps_str}\n'
            f'  Image QoS      : {self.qos_reliability_name}'
        )

        self._rx_frames          = 0
        self._decode_failures    = 0
        self._processed_frames   = 0
        self._target_hit_frames  = 0
        self._context_items      = 0
        self._last_context_sample = 0

        # ── Producer-consumer queue ────────────────────────────────────────────
        # ROS callback decodes and drops the frame here; inference thread picks
        # it up. maxsize=1 ensures only the latest frame is ever waiting —
        # stale frames are discarded when a newer one arrives.
        self._frame_queue = queue.Queue(maxsize=1)
        self._running = True
        self._inference_thread = threading.Thread(
            target=self._inference_loop, daemon=True)
        self._inference_thread.start()

        self.create_timer(self.stats_period_sec, self._stats_cb)

        self.create_subscription(
            String, '/current_target', self._target_cb, 10)
        self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed',
            self._image_cb, image_qos)

        self.target_pub  = self.create_publisher(String,          '/yolo_detection',             10)
        self.context_pub = self.create_publisher(String,          '/yolo_context',               10)
        self.debug_pub   = self.create_publisher(CompressedImage, '/yolo_debug_image/compressed', 5)

        self.get_logger().info('Detector node ready — waiting for images from Pi 5...')

    # ── ROS spin thread — decode + enqueue only, must stay fast ───────────────

    def _image_cb(self, msg: CompressedImage):
        self._rx_frames += 1
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            self._decode_failures += 1
            self.get_logger().warn('Failed to decode compressed image')
            return
        # Drop the stale queued frame (if any) and replace with the fresh one
        try:
            self._frame_queue.get_nowait()
        except queue.Empty:
            pass
        self._frame_queue.put(frame)

    # ── Inference thread — sole owner of self.model ───────────────────────────

    def _inference_loop(self):
        while self._running:
            try:
                frame = self._frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._process_frame(frame)
            except Exception as e:
                self.get_logger().error(f'Inference error: {e}')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _stats_cb(self):
        self.get_logger().info(
            f'Detector stats: rx={self._rx_frames}, '
            f'decode_fail={self._decode_failures}, '
            f'processed={self._processed_frames}, '
            f'target_hit_frames={self._target_hit_frames}, '
            f'context_items={self._context_items}, '
            f'last_context={self._last_context_sample}')
        self._rx_frames          = 0
        self._decode_failures    = 0
        self._processed_frames   = 0
        self._target_hit_frames  = 0
        self._context_items      = 0
        self._last_context_sample = 0

    def _target_cb(self, msg: String):
        new_target = msg.data
        if new_target != self.target:
            self.target = new_target
            self.get_logger().info(f'Target updated → [{self.target}]')

    # ── Core inference — runs only on _inference_thread ───────────────────────

    def _process_frame(self, frame):
        now = time.time()
        if self.max_infer_fps > 0.0 \
                and (now - self._last_infer_t) < (1.0 / self.max_infer_fps):
            return
        self._last_infer_t = now
        self._processed_frames += 1

        h, w = frame.shape[:2]

        if self.infer_w > 0 and self.infer_h > 0 \
                and (w != self.infer_w or h != self.infer_h):
            infer_frame = cv2.resize(
                frame, (self.infer_w, self.infer_h), interpolation=cv2.INTER_AREA)
            scale_x = w / float(self.infer_w)
            scale_y = h / float(self.infer_h)
        else:
            infer_frame = frame
            scale_x = scale_y = 1.0

        results = self.model(infer_frame, verbose=False)

        all_detections = []
        best_target    = None
        NOISE_FLOOR    = 0.10

        for result in results:
            for box in result.boxes:
                conf       = float(box.conf[0])
                class_idx  = int(box.cls[0])
                class_name = ALL_CLASSES[class_idx] \
                    if class_idx < len(ALL_CLASSES) else 'unknown'

                if conf < NOISE_FLOOR:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if scale_x != 1.0 or scale_y != 1.0:
                    x1 = int(round(x1 * scale_x)); y1 = int(round(y1 * scale_y))
                    x2 = int(round(x2 * scale_x)); y2 = int(round(y2 * scale_y))

                x1 = max(0, min(x1, w-1)); y1 = max(0, min(y1, h-1))
                x2 = max(0, min(x2, w-1)); y2 = max(0, min(y2, h-1))
                if x2 <= x1 or y2 <= y1:
                    continue

                cx        = (x1 + x2) / 2.0
                bw        = x2 - x1
                angle_deg = (cx - w / 2.0) * (self.hfov / w)

                det = {
                    'class':         class_name,
                    'confidence':    round(conf, 3),
                    'angle_deg':     round(angle_deg, 2),
                    'bbox_width_px': bw,
                    'bbox':          [x1, y1, x2, y2],
                }
                all_detections.append(det)

                is_target = (
                    self._normalize_label(class_name)
                    == self._normalize_label(self.target)
                )
                if is_target and conf >= self.conf_thresh:
                    if best_target is None or conf > best_target['confidence']:
                        best_target = {**det, 'detected': True}

                color = (0, 255, 0) if (is_target and conf >= self.conf_thresh) \
                        else (180, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f'{class_name} {conf:.2f}'
                cv2.putText(frame, label, (x1, max(y1-6, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        cv2.line(frame, (w//2, 0), (w//2, h), (0, 0, 255), 1)

        if best_target is None:
            best_target = {
                'detected': False, 'confidence': 0.0,
                'angle_deg': 0.0,  'bbox_width_px': 0,
                'class': self.target,
            }
        else:
            self._target_hit_frames += 1

        self._context_items       += len(all_detections)
        self._last_context_sample  = len(all_detections)

        self.target_pub.publish(String(data=json.dumps(best_target)))
        self.context_pub.publish(String(data=json.dumps(all_detections)))

        # Publish debug image as CompressedImage — ~30-60 KB vs ~1.2 MB raw.
        # View in rqt_image_view using /yolo_debug_image/compressed
        ok, buf = cv2.imencode(
            '.jpg', frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            cmsg = CompressedImage()
            cmsg.header.stamp = self.get_clock().now().to_msg()
            cmsg.header.frame_id = 'camera_link'
            cmsg.format = 'jpeg'
            cmsg.data = buf.tobytes()
            self.debug_pub.publish(cmsg)

    def destroy_node(self):
        self._running = False
        self._inference_thread.join(timeout=3.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)    # single-threaded: just ROS msg dispatch (fast)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()