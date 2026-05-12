#!/usr/bin/env python3
"""
detector_node.py  —  Multi-class semantic detector
Runs YOLO-World with a broad class list covering all rooms.
Publishes two topics:
  /yolo_detection      — best detection of the current TARGET
  /yolo_context        — ALL detections this frame (for room classification)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import json
import math

ALL_CLASSES = [
    # Kitchen
    'refrigerator', 'dining table', 'chair', 
    # Office
    'bookshelf', 'desk', 'office chair', 'book',
    'fire extinguisher', 'potted plant',
    # Bathroom
    'toilet', 'bathtub',
    # Living room
    'sofa',
]


class DetectorNode(Node):

    def __init__(self):
        super().__init__('detector_node')

        self.declare_parameter('target_object',       'refrigerator')
        self.declare_parameter('confidence_threshold', 0.25)
        self.declare_parameter('image_width',          640)
        self.declare_parameter('hfov_deg',             62.0)

        self.target      = self.get_parameter('target_object').value
        self.conf_thresh = self.get_parameter('confidence_threshold').value
        self.img_width   = self.get_parameter('image_width').value
        self.hfov        = self.get_parameter('hfov_deg').value

        self.get_logger().info('Loading YOLO-World model:')
        from ultralytics import YOLO
        self.model = YOLO('yolov8s-worldv2.pt')
        self.model.set_classes(ALL_CLASSES)
        self.get_logger().info(
            f'Model loaded.\n'
            f'  Target : [{self.target}]\n'
            f'  Watching: {ALL_CLASSES}'
        )

        self.bridge = CvBridge()

        self.create_subscription(
            String, '/current_target', self.target_cb, 10)
        self.create_subscription(
            Image, '/camera/image_raw', self.image_cb, 10)

        # Best detection of current target
        self.target_pub = self.create_publisher(String, '/yolo_detection', 10)
        # All detections this frame
        self.context_pub = self.create_publisher(String, '/yolo_context', 10)
        # Debug image
        self.debug_pub = self.create_publisher(Image, '/yolo_debug_image', 10)

        self.get_logger().info('Detector node ready.')

    def target_cb(self, msg: String):
        new_target = msg.data
        if new_target != self.target:
            self.target = new_target
            self.get_logger().info(f'Target updated → [{self.target}]')

    def image_cb(self, msg: Image):
        frame   = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        results = self.model(frame, verbose=False)

        all_detections = []   # every detection above noise floor
        best_target    = None # best detection of current target

        NOISE_FLOOR = 0.10

        for result in results:
            for box in result.boxes:
                conf       = float(box.conf[0])
                class_idx  = int(box.cls[0])
                class_name = ALL_CLASSES[class_idx] \
                    if class_idx < len(ALL_CLASSES) else 'unknown'

                if conf < NOISE_FLOOR:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx  = (x1 + x2) / 2.0
                bw  = x2 - x1
                angle_deg = (cx - self.img_width / 2.0) * \
                            (self.hfov / self.img_width)

                det = {
                    'class':        class_name,
                    'confidence':   round(conf, 3),
                    'angle_deg':    round(angle_deg, 2),
                    'bbox_width_px': bw,
                    'bbox':         [x1, y1, x2, y2],
                }
                all_detections.append(det)

                # Track best target detection
                is_target = (
                    class_name == self.target or
                    (self.target == 'couch' and
                     class_name in ['couch', 'sofa']) or
                    (self.target == 'bookshelf' and
                     class_name == 'bookshelf')
                )
                if is_target and conf >= self.conf_thresh:
                    if best_target is None or \
                            conf > best_target['confidence']:
                        best_target = {**det, 'detected': True}

                # Draw box
                color = (0, 255, 0) if is_target and \
                    conf >= self.conf_thresh else (180, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f'{class_name} {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Centre line
        cv2.line(frame,
                 (self.img_width // 2, 0),
                 (self.img_width // 2, frame.shape[0]),
                 (0, 0, 255), 1)

        # Publish target result
        if best_target is None:
            best_target = {
                'detected': False, 'confidence': 0.0,
                'angle_deg': 0.0, 'bbox_width_px': 0,
                'class': self.target
            }
        self.target_pub.publish(String(data=json.dumps(best_target)))

        # Publish all context detections
        self.context_pub.publish(
            String(data=json.dumps(all_detections)))

        # Debug image
        self.debug_pub.publish(
            self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()