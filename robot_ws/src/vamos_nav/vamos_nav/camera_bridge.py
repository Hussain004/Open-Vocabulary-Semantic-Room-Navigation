#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
import threading
import time
import sys
import types


class _H264DecoderPyAV:
    def __init__(self):
        try:
            import av
            self._codec = av.CodecContext.create('h264', 'r')
            self._ok = True
        except ImportError:
            self._ok = False
            import logging
            logging.getLogger('camera_bridge').error(
                'PyAV not found! Install with: pip3 install av')

    def decode(self, data: bytes):
        if not self._ok or not data:
            return []
        result = []
        try:
            packets = self._codec.parse(data)
            for pkt in packets:
                for av_frame in self._codec.decode(pkt):
                    bgr = av_frame.to_ndarray(format='bgr24')
                    h, w = bgr.shape[:2]
                    result.append((bgr.tobytes(), w, h, w * 3))
        except Exception:
            pass
        return result


class _OpusDecoderStub:
    def decode(self, data):
        return []


_codec_shim = types.ModuleType('libmedia_codec')
_codec_shim.H264Decoder = _H264DecoderPyAV
_codec_shim.OpusDecoder = _OpusDecoderStub
sys.modules['libmedia_codec'] = _codec_shim

import numpy as _np
if not hasattr(_np, '_fromstring_compat_patched'):
    _np_fromstring_orig = getattr(_np, 'fromstring', None)

    def _fromstring_compat(string, dtype=float, count=-1, sep=''):
        if sep == '':
            return _np.frombuffer(string, dtype=dtype, count=count)
        if _np_fromstring_orig is not None:
            return _np_fromstring_orig(string, dtype=dtype, count=count, sep=sep)
        raise TypeError('numpy.fromstring text mode not available')

    _np.fromstring = _fromstring_compat
    _np._fromstring_compat_patched = True

try:
    import cv2
    from robomaster import robot as rm_robot
    from robomaster import conn as rm_conn
    ROBOMASTER_AVAILABLE = True
except ImportError:
    rm_conn = None
    ROBOMASTER_AVAILABLE = False


class CameraBridge(Node):
    def __init__(self):
        super().__init__('camera_bridge')

        self.declare_parameter('jpeg_quality', 55)
        self.declare_parameter('publish_fps', 20.0)
        self.declare_parameter('qos_reliability', 'best_effort')
        self.declare_parameter('conn_type', 'rndis')
        self.declare_parameter('conn_type_fallbacks', ['ap', 'sta'])
        self.declare_parameter('frame_width', 848)
        self.declare_parameter('frame_height', 480)
        self.declare_parameter('camera_resolution', '480p')

        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.publish_fps = float(self.get_parameter('publish_fps').value)
        self.qos_reliability_name = str(
            self.get_parameter('qos_reliability').value).strip().lower()
        self.conn_type = self._normalize_conn_type(
            self.get_parameter('conn_type').value)
        self.conn_type_fallbacks = [
            self._normalize_conn_type(v)
            for v in list(self.get_parameter('conn_type_fallbacks').value)
            if str(v).strip()
        ]
        self.frame_width = max(1, int(self.get_parameter('frame_width').value))
        self.frame_height = max(1, int(self.get_parameter('frame_height').value))
        self.camera_resolution = str(self.get_parameter('camera_resolution').value).strip()

        if self.qos_reliability_name not in ('best_effort', 'reliable'):
            self.get_logger().warn(
                f'Invalid qos_reliability={self.qos_reliability_name}; using best_effort')
            self.qos_reliability_name = 'best_effort'

        qos_reliability = (
            ReliabilityPolicy.RELIABLE
            if self.qos_reliability_name == 'reliable'
            else ReliabilityPolicy.BEST_EFFORT
        )
        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=qos_reliability,
        )

        self.pub = self.create_publisher(
            CompressedImage, '/camera/image_raw/compressed', image_qos)

        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._running = False

        if not ROBOMASTER_AVAILABLE:
            self.get_logger().error(
                'robomaster SDK not found! Install with: pip3 install robomaster')
            return

        self._ep = None
        if not self._connect_robot_with_fallbacks():
            raise RuntimeError('Failed to connect to RoboMaster EP')

        self._camera = self._ep.camera
        self._camera.start_video_stream(display=False, resolution=self.camera_resolution)
        self._running = True
        self.get_logger().info(
            f'EP Core camera stream started '
            f'(camera={self.camera_resolution}, output={self.frame_width}x{self.frame_height}, '
            f'jpeg_quality={self.jpeg_quality}, publish_fps={self.publish_fps}, '
            f'qos={self.qos_reliability_name}).')

        period = 1.0 / max(self.publish_fps, 1e-3)
        self.create_timer(period, self._publish_cb)

        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()

    @staticmethod
    def _normalize_conn_type(value):
        conn_type = str(value).strip().lower()
        if rm_conn is None:
            aliases = {
                'wifi': 'sta',
                'station': 'sta',
            }
            return aliases.get(conn_type, conn_type)

        alias_to_constant = {
            'rndis': rm_conn.CONNECTION_USB_RNDIS,
            'usb': rm_conn.CONNECTION_USB_RNDIS,
            'usb_rndis': rm_conn.CONNECTION_USB_RNDIS,
            'ap': rm_conn.CONNECTION_WIFI_AP,
            'wifi_ap': rm_conn.CONNECTION_WIFI_AP,
            'sta': rm_conn.CONNECTION_WIFI_STA,
            'wifi': rm_conn.CONNECTION_WIFI_STA,
            'station': rm_conn.CONNECTION_WIFI_STA,
            'wifi_sta': rm_conn.CONNECTION_WIFI_STA,
        }
        return alias_to_constant.get(conn_type, conn_type)

    def _connect_robot_with_fallbacks(self):
        attempts = [self.conn_type]
        attempts.extend([ct for ct in self.conn_type_fallbacks if ct != self.conn_type])

        last_error = None
        for idx, conn_type in enumerate(attempts, start=1):
            self.get_logger().info(
                f'Connecting to Robomaster EP '
                f'(attempt {idx}/{len(attempts)}, conn_type={conn_type})...')
            ep = rm_robot.Robot()
            try:
                ep.initialize(conn_type=conn_type)
                self._ep = ep
                self.conn_type = conn_type
                self.get_logger().info(
                    f'Connected to Robomaster EP using conn_type={conn_type}.')
                return True
            except Exception as e:
                last_error = e
                if isinstance(e, UnboundLocalError) and 'proxy_addr' in str(e):
                    self.get_logger().warn(
                        'RoboMaster SDK hit known conn_type identity bug '
                        '(proxy_addr unbound); trying fallback connection types.')
                self.get_logger().warn(
                    f'Connection failed for conn_type={conn_type}: '
                    f'{type(e).__name__}: {e}')
                try:
                    ep.close()
                except Exception:
                    pass

        if last_error is not None:
            self.get_logger().error(
                f'Unable to connect after trying conn_type values: {attempts}. '
                f'Last error: {type(last_error).__name__}: {last_error}')
        return False

    def _read_loop(self):
        while self._running and rclpy.ok():
            try:
                frame = self._camera.read_cv2_image(timeout=1.0, strategy='newest')
                if frame is not None:
                    if not frame.flags['C_CONTIGUOUS']:
                        frame = np.ascontiguousarray(frame)
                    with self._frame_lock:
                        self._latest_frame = frame
            except Exception as e:
                self.get_logger().warn(
                    f'Frame read error: {e}', throttle_duration_sec=5.0)
            time.sleep(0.005)

    def _prepare_output_frame(self, frame):
        if frame is None:
            return None

        if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
            downsample = self.frame_width < frame.shape[1] or self.frame_height < frame.shape[0]
            interpolation = cv2.INTER_AREA if downsample else cv2.INTER_LINEAR
            frame = cv2.resize(
                frame,
                (self.frame_width, self.frame_height),
                interpolation=interpolation,
            )

        if not frame.flags['C_CONTIGUOUS']:
            frame = np.ascontiguousarray(frame)

        return frame

    def _publish_cb(self):
        with self._frame_lock:
            frame = self._latest_frame

        if frame is None:
            return

        frame = self._prepare_output_frame(frame)
        if frame is None:
            return

        ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            self.get_logger().warn('JPEG encode failed')
            return

        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_link'
        msg.format = 'jpeg'
        msg.data = buf.tobytes()
        self.pub.publish(msg)

    def destroy_node(self):
        self._running = False
        if ROBOMASTER_AVAILABLE:
            try:
                self._camera.stop_video_stream()
                self._ep.close()
                self.get_logger().info('EP camera closed.')
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
