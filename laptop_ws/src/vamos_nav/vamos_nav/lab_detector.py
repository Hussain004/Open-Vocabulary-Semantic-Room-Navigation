#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
import cv2
import time
import os
import threading
import queue

import torch
torch.set_num_threads(16)
torch.set_num_interop_threads(2)

DEFAULT_VOCAB = [
    'potted plant', 'ball', 'teddy bear',
    'traffic cone', 'backpack', 'blue hat',
    'keyboard', 'mouse', 'book',
    'bowl', 'mug', 'bottle',
    'scissors',
    'racquet', 
]


class LabDetector(Node):

    def __init__(self):
        super().__init__('lab_detector')

        self.declare_parameter('vocabulary',           DEFAULT_VOCAB)
        self.declare_parameter('confidence_threshold', 0.20)
        self.declare_parameter('model_path',           'yolov8s-worldv2.pt')
        self.declare_parameter('inference_width',      640)
        self.declare_parameter('inference_height',     360)
        self.declare_parameter('max_inference_fps',    15.0)
        self.declare_parameter('stats_period_sec',     5.0)
        self.declare_parameter('hfov_deg',             80.0)
        self.declare_parameter('save_detections',      False)
        self.declare_parameter('show_window',          False)
        self.declare_parameter('publish_debug_image',  True)
        self.declare_parameter('jpeg_quality',         75)
        self.declare_parameter('qos_reliability',      'best_effort')

        vocab      = list(self.get_parameter('vocabulary').value)
        self.conf  = self.get_parameter('confidence_threshold').value
        model_path = self.get_parameter('model_path').value
        self.infer_w = int(self.get_parameter('inference_width').value)
        self.infer_h = int(self.get_parameter('inference_height').value)
        self.max_infer_fps = float(self.get_parameter('max_inference_fps').value)
        self.stats_period_sec = float(self.get_parameter('stats_period_sec').value)
        self.hfov  = self.get_parameter('hfov_deg').value
        self.save  = self.get_parameter('save_detections').value
        self.show  = self.get_parameter('show_window').value
        self.publish_debug_image = self.get_parameter('publish_debug_image').value
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.qos_reliability_name = str(
            self.get_parameter('qos_reliability').value).strip().lower()

        if self.infer_w < 0 or self.infer_h < 0:
            self.infer_w = 0; self.infer_h = 0
        if (self.infer_w == 0) != (self.infer_h == 0):
            self.infer_w = 0; self.infer_h = 0
        if self.max_infer_fps < 0.0:
            self.max_infer_fps = 0.0
        if self.stats_period_sec <= 0.0:
            self.stats_period_sec = 5.0
        if self.qos_reliability_name not in ('best_effort', 'reliable'):
            self.qos_reliability_name = 'best_effort'

        self.get_logger().info(f'Loading YOLO-World ({model_path})...')
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self._set_vocab(vocab)

        self.save_count  = 0
        self.frame_count = 0
        self.fps_t       = time.time()
        self.fps_display = 0.0
        self._last_infer_t = 0.0
        self._rx_frames = 0
        self._decode_failures = 0
        self._processed_frames = 0

        # ── Producer-consumer: ROS callback just decodes and drops into queue.
        # Inference thread is the sole consumer. maxsize=1 keeps only the
        # latest frame — stale frames are discarded immediately.
        self._frame_queue = queue.Queue(maxsize=1)
        self._running = True
        self._inference_thread = threading.Thread(
            target=self._inference_loop, daemon=True)
        self._inference_thread.start()

        infer_size_str = f'{self.infer_w}x{self.infer_h}' \
            if self.infer_w > 0 else 'native'
        infer_fps_str = f'{self.max_infer_fps:.1f}' \
            if self.max_infer_fps > 0.0 else 'unlimited'

        self.pub_debug = self.create_publisher(
            CompressedImage, '/yolo_debug_image/compressed', 5)
        self.create_timer(self.stats_period_sec, self._stats_cb)

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE
                if self.qos_reliability_name == 'reliable'
                else ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed',
            self._image_compressed_cb, image_qos)

        self.get_logger().info(
            f'\n{"="*60}\n'
            f'  Lab Detector ready!\n'
            f'  Vocabulary ({len(vocab)} classes): {vocab}\n'
            f'  Confidence threshold : {self.conf:.2f}\n'
            f'  Input topic          : /camera/image_raw/compressed\n'
            f'  Debug topic          : /yolo_debug_image/compressed\n'
            f'  Image QoS reliability: {self.qos_reliability_name}\n'
            f'  Inference size       : {infer_size_str}\n'
            f'  Max inference FPS    : {infer_fps_str}\n'
            f'  JPEG quality         : {self.jpeg_quality}\n'
            f'  Stats period (sec)   : {self.stats_period_sec:.1f}\n'
            f'  Keyboard: [q/ESC]=quit  [s]=save  [+/-]=conf\n'
            f'{"="*60}'
        )

    # ── ROS spin thread — only job is decode + queue, must stay fast ──────────
    def _image_compressed_cb(self, msg: CompressedImage):
        self._rx_frames += 1
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            self._decode_failures += 1
            self.get_logger().warn('Compressed decode failed',
                                   throttle_duration_sec=2.0)
            return
        # Discard stale frame if inference is still busy, then enqueue fresh one
        try:
            self._frame_queue.get_nowait()
        except queue.Empty:
            pass
        self._frame_queue.put(frame)

    # ── Inference thread — sole owner of self.model, never touches ROS ────────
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

    def _stats_cb(self):
        self.get_logger().info(
            f'Input stats: rx={self._rx_frames}, '
            f'decode_fail={self._decode_failures}, '
            f'processed={self._processed_frames}, '
            f'overlay_fps={self.fps_display:.1f}')
        self._rx_frames = 0
        self._decode_failures = 0
        self._processed_frames = 0

    def _set_vocab(self, vocab):
        self.vocab = vocab
        self.model.set_classes(vocab)
        self.get_logger().info(f'Vocabulary set: {vocab}')

    def _process_frame(self, frame):
        now = time.time()
        if self.max_infer_fps > 0.0:
            if now - self._last_infer_t < 1.0 / self.max_infer_fps:
                return
        self._last_infer_t = now
        self._processed_frames += 1

        h, w = frame.shape[:2]
        infer_frame = frame
        scale_x = scale_y = 1.0
        if self.infer_w > 0 and self.infer_h > 0 \
                and (w != self.infer_w or h != self.infer_h):
            infer_frame = cv2.resize(frame, (self.infer_w, self.infer_h),
                                     interpolation=cv2.INTER_AREA)
            scale_x = w / float(self.infer_w)
            scale_y = h / float(self.infer_h)

        results = self.model(infer_frame, verbose=False)
        detection_log = []

        for result in results:
            for box in result.boxes:
                conf     = float(box.conf[0])
                cls_idx  = int(box.cls[0])
                cls_name = self.vocab[cls_idx] if cls_idx < len(self.vocab) else '?'
                if conf < self.conf:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if scale_x != 1.0 or scale_y != 1.0:
                    x1 = int(round(x1 * scale_x)); y1 = int(round(y1 * scale_y))
                    x2 = int(round(x2 * scale_x)); y2 = int(round(y2 * scale_y))
                x1 = max(0, min(x1, w-1)); y1 = max(0, min(y1, h-1))
                x2 = max(0, min(x2, w-1)); y2 = max(0, min(y2, h-1))
                if x2 <= x1 or y2 <= y1:
                    continue

                cx = (x1 + x2) / 2.0
                angle_deg = (cx - w / 2.0) * (self.hfov / w)
                detection_log.append(f'{cls_name}: {conf:.2f} @ {angle_deg:+.1f}°')

                color = (0,255,0) if conf >= 0.50 else \
                        (0,200,255) if conf >= 0.30 else (0,80,255)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                label = f'{cls_name}  {conf:.2f}'
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cy1 = max(y1-4, lh+4)
                cv2.rectangle(frame, (x1, cy1-lh-4), (x1+lw+4, cy1+2), color, -1)
                cv2.putText(frame, label, (x1+2, cy1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1)

        cv2.line(frame, (w//2, 0), (w//2, h), (0,0,255), 1)

        self.frame_count += 1
        if self.frame_count % 15 == 0:
            self.fps_display = 15.0 / max(time.time() - self.fps_t, 1e-6)
            self.fps_t = time.time()
        cv2.putText(frame, f'FPS: {self.fps_display:.1f}  Conf>={self.conf:.2f}',
                    (10,24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)

        for i, cls in enumerate(self.vocab[:12]):
            cv2.putText(frame, f'• {cls}', (w-220, 20+i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180,255,180), 1)

        if detection_log and self.frame_count % 5 == 0:
            self.get_logger().info('Detections: ' + ' | '.join(detection_log))

        if self.save and detection_log:
            path = os.path.expanduser(f'~/lab_detection_{self.save_count:04d}.jpg')
            cv2.imwrite(path, frame)
            self.save_count += 1

        if self.publish_debug_image:
            ok, buf = cv2.imencode('.jpg', frame,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                cmsg = CompressedImage()
                cmsg.header.stamp = self.get_clock().now().to_msg()
                cmsg.header.frame_id = 'camera_link'
                cmsg.format = 'jpeg'
                cmsg.data = buf.tobytes()
                self.pub_debug.publish(cmsg)

        if self.show:
            cv2.imshow('Lab Detector — YOLO-World', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                self.get_logger().info('Quitting lab_detector.')
                self._running = False
                raise KeyboardInterrupt
            elif key == ord('s'):
                path = os.path.expanduser(f'~/lab_detection_{self.save_count:04d}.jpg')
                cv2.imwrite(path, frame)
                self.get_logger().info(f'Saved frame → {path}')
                self.save_count += 1
            elif key in (ord('+'), ord('=')):
                self.conf = min(0.95, round(self.conf + 0.05, 2))
                self.get_logger().info(f'Confidence threshold → {self.conf:.2f}')
            elif key == ord('-'):
                self.conf = max(0.05, round(self.conf - 0.05, 2))
                self.get_logger().info(f'Confidence threshold → {self.conf:.2f}')

    def destroy_node(self):
        self._running = False
        self._inference_thread.join(timeout=3.0)
        if self.show:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LabDetector()
    try:
        rclpy.spin(node)    # single-threaded: just ROS msg dispatch (fast)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()