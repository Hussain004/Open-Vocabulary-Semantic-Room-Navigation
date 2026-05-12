#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Twist, PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose, Spin
import json
import math
import time

# ── States ────────────────────────────────────────────────────────────────────
WAITING_FOR_POSE = 'WAITING_FOR_POSE'
NAVIGATING  = 'NAVIGATING'
CLASSIFYING = 'CLASSIFYING'
WRONG_ROOM  = 'WRONG_ROOM'
NAVIGATING_INSIDE = 'NAVIGATING_INSIDE'
SEARCHING   = 'SEARCHING'
ALIGNING    = 'ALIGNING'
APPROACHING = 'APPROACHING'
REACHED     = 'REACHED'
DONE        = 'DONE'

# ── Lab semantic scoring ───────────────────────────────────────────────────────
SEMANTIC_ROOMS = ('misc', 'sports', 'kitchen', 'office')

ROOM_SCORES = {
    'racquet':       {'sports': +20.0},
    'ball':          {'sports': +20.0},
    'blue_hat':           {'sports': +20.0},
    'traffic_cone':  {'sports': +20.0},

    'potted_plant':  {'misc': +20.0},
    'backpack':      {'misc': +20.0},
    'teddy_bear':    {'misc': +20.0},
    'bottle':        {'kitchen': +2.0, 'misc': +1.0},
    'bowl':          {'kitchen': +20.0},
    'mug':           {'kitchen': +20.0},

    'tv':            {'office': +20.0},
    'keyboard':      {'office': +20.0},
    'mouse':         {'office': +20.0},
}

TARGET_ROOMS = {
    'teddy_bear':    'misc',
    'racquet':       'sports',
    'tv':            'office',
    'mug':           'kitchen',
}


class SearchNavigateNode(Node):

    @staticmethod
    def _normalize_label(label: str) -> str:
        return str(label).strip().lower().replace(' ', '_')

    def __init__(self):
        super().__init__('search_navigate_node')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('confidence_threshold',     0.28)
        self.declare_parameter('angle_tolerance_deg',      8.0)
        self.declare_parameter('stop_distance_m',          1.50)
        self.declare_parameter('rotate_speed',             0.25)
        self.declare_parameter('align_kp',                 0.015)
        self.declare_parameter('drive_speed',              0.18)
        self.declare_parameter('cmd_vel_topics',           ['/cmd_vel_nav'])
        self.declare_parameter('targets',                  ['teddy bear', 'racquet'])
        self.declare_parameter('use_semantic_map',         True)
        self.declare_parameter('early_exit_min_rotation_deg', 30.0)
        self.declare_parameter('early_exit_correct_score', 2.0)
        self.declare_parameter('early_exit_correct_margin', 1.5)
        self.declare_parameter('early_exit_wrong_score',   2.0)
        self.declare_parameter('early_exit_wrong_margin',  1.5)
        self.declare_parameter('nav_max_retries',          3)
        self.declare_parameter('classify_prescan_timeout_s', 10.0)
        self.declare_parameter('classify_dwell_s',            10.0)
        self.declare_parameter('classify_scan_sweep_deg',    180.0)
        self.declare_parameter('classify_scan_speed',         0.5)
        self.declare_parameter('search_sweep_timeout_s',     30.0)
        self.declare_parameter('image_width', 848)
        self.img_width = self.get_parameter('image_width').value

        self.declare_parameter('zone_corridor_a_x',  -3.1141610145568848)
        self.declare_parameter('zone_corridor_a_y',  -0.14930880069732666)
        self.declare_parameter('zone_corridor_a_inside_x',  -3.547868490219116)
        self.declare_parameter('zone_corridor_a_inside_y',  -4.265974521636963)

        self.declare_parameter('zone_corridor_b_x',  0.06997206062078476)
        self.declare_parameter('zone_corridor_b_y',  -0.9546145796775818)
        self.declare_parameter('zone_corridor_b_inside_x',  -0.3087430000305176)
        self.declare_parameter('zone_corridor_b_inside_y',  -4.669734001159668)

        self.declare_parameter('zone_corridor_c_x',  3.192370653152466)
        self.declare_parameter('zone_corridor_c_y',  -0.9669544100761414)
        self.declare_parameter('zone_corridor_c_inside_x',  3.085721492767334)
        self.declare_parameter('zone_corridor_c_inside_y',  -4.8489909172058105)

        self.declare_parameter('zone_corridor_d_x',  6.608112335205078)
        self.declare_parameter('zone_corridor_d_y',  -0.9916133284568787)
        self.declare_parameter('zone_corridor_d_inside_x',  6.320751667022705)
        self.declare_parameter('zone_corridor_d_inside_y',  -4.479272842407227)

        self.conf_thresh      = self.get_parameter('confidence_threshold').value
        self.angle_tol        = self.get_parameter('angle_tolerance_deg').value
        self.stop_dist        = self.get_parameter('stop_distance_m').value
        self.rotate_speed     = self.get_parameter('rotate_speed').value
        self.align_kp         = self.get_parameter('align_kp').value
        self.drive_speed      = self.get_parameter('drive_speed').value
        raw_cmd_vel_topics    = self.get_parameter('cmd_vel_topics').value
        self.targets          = list(self.get_parameter('targets').value)
        self.use_semantic_map = self.get_parameter('use_semantic_map').value
        self.early_exit_min_rot = math.radians(
            self.get_parameter('early_exit_min_rotation_deg').value)
        self.early_exit_correct_score  = self.get_parameter('early_exit_correct_score').value
        self.early_exit_correct_margin = self.get_parameter('early_exit_correct_margin').value
        self.early_exit_wrong_score    = self.get_parameter('early_exit_wrong_score').value
        self.early_exit_wrong_margin   = self.get_parameter('early_exit_wrong_margin').value
        self.nav_max_retries  = self.get_parameter('nav_max_retries').value
        self.nav_retry_count  = 0
        self.classify_prescan_timeout = float(
            self.get_parameter('classify_prescan_timeout_s').value)
        self.classify_dwell_s = float(
            self.get_parameter('classify_dwell_s').value)
        self.classify_scan_sweep = math.radians(
            self.get_parameter('classify_scan_sweep_deg').value)
        self.classify_scan_speed = float(
            self.get_parameter('classify_scan_speed').value)
        self.search_sweep_timeout = float(
            self.get_parameter('search_sweep_timeout_s').value)

        if isinstance(raw_cmd_vel_topics, str):
            cmd_vel_topics = [raw_cmd_vel_topics]
        else:
            cmd_vel_topics = [str(topic) for topic in raw_cmd_vel_topics]

        self.cmd_vel_topics = []
        for topic in cmd_vel_topics:
            topic = topic.strip()
            if topic and topic not in self.cmd_vel_topics:
                self.cmd_vel_topics.append(topic)
        if not self.cmd_vel_topics:
            self.cmd_vel_topics = ['/cmd_vel_nav']

        self.zones = {
            'corridor_a': (self.get_parameter('zone_corridor_a_x').value,
                            self.get_parameter('zone_corridor_a_y').value),
            'corridor_b': (self.get_parameter('zone_corridor_b_x').value,
                            self.get_parameter('zone_corridor_b_y').value),
            'corridor_c': (self.get_parameter('zone_corridor_c_x').value,
                            self.get_parameter('zone_corridor_c_y').value),
            'corridor_d': (self.get_parameter('zone_corridor_d_x').value,
                            self.get_parameter('zone_corridor_d_y').value),
        }
        self.inner_zones = {
            'corridor_a': (self.get_parameter('zone_corridor_a_inside_x').value,
                            self.get_parameter('zone_corridor_a_inside_y').value),
            'corridor_b': (self.get_parameter('zone_corridor_b_inside_x').value,
                            self.get_parameter('zone_corridor_b_inside_y').value),
            'corridor_c': (self.get_parameter('zone_corridor_c_inside_x').value,
                            self.get_parameter('zone_corridor_c_inside_y').value),
            'corridor_d': (self.get_parameter('zone_corridor_d_inside_x').value,
                            self.get_parameter('zone_corridor_d_inside_y').value),
        }
        self.target_rooms = TARGET_ROOMS

        # ── State ─────────────────────────────────────────────────────────────
        self.state           = WAITING_FOR_POSE
        self.target_index    = 0
        self.current_zone    = None
        self.unvisited_zones = list(self.zones.keys())

        # ── FIX 2: Persistent room classification memory ──────────────────────
        # Survives across targets so mission 2+ can skip/prioritise zones.
        # zone_name -> room label string (e.g. 'outdoor', 'office')
        self.classified_rooms: dict = {}

        # ── Nav2 ──────────────────────────────────────────────────────────────
        self.nav_client      = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin_client     = ActionClient(self, Spin, 'spin')
        self.nav_goal_active = False
        self.nav_goal_handle = None
        self.nav_result      = None
        self.spin_active     = False

        # ── Spin tracking ─────────────────────────────────────────────────────
        self.spin_start_yaw = None
        self.total_rotated  = 0.0
        self.last_yaw       = None

        # ── Context ───────────────────────────────────────────────────────────
        self.context_counts = {}
        self._scan_ready    = False
        self.classify_start_time = None
        self.classify_scan_start_time = None
        self.classify_scan_reference_yaw = None
        self.classify_scan_target_yaw = None
        self.classify_scan_direction = 1
        self.classify_scan_use_action = False
        self.classify_spin_active = False
        self.classify_spin_goal_handle = None
        self.classify_spin_cancel_requested = False
        self.classify_scan_seen_objects = set()
        self.search_start_time = None
        self.last_cmd_warn_time = 0.0

        # ── Alignment ─────────────────────────────────────────────────────────
        self.align_miss_count = 0
        self.ALIGN_MISS_LIMIT = 15

        # ── Robot state ───────────────────────────────────────────────────────
        self.robot_yaw      = 0.0
        # FIX 3: Track AMCL yaw separately (map frame, no drift)
        self.amcl_yaw       = None
        self.front_distance = float('inf')

        # ── Metrics ───────────────────────────────────────────────────────────
        self.zones_this_target      = 0
        self.total_zones_per_target = []
        self.nav_detect_count       = 0
        self.NAV_DETECT_THRESHOLD   = 5

        self.latest_detection = {'detected': False, 'angle_deg': 0.0, 'confidence': 0.0}
        self.latest_context   = []

        # ── ROS I/O ───────────────────────────────────────────────────────────
        self.cmd_pubs = [
            self.create_publisher(Twist, topic, 10)
            for topic in self.cmd_vel_topics
        ]
        self.target_pub = self.create_publisher(String, '/current_target', 10)

        self.create_subscription(String,    '/yolo_detection', self._detection_cb, 10)
        self.create_subscription(String,    '/yolo_context',   self._context_cb,   10)
        self.create_subscription(LaserScan, '/scan',           self._scan_cb,      10)
        self.create_subscription(Odometry,  '/odom',           self._odom_cb,      10)
        self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self._amcl_pose_cb, 5)

        self.create_timer(0.1, self._control_loop)

        self.get_logger().info(
            f'VAMOS Physical Navigator ready.\n'
            f'  Mode   : {"SEMANTIC" if self.use_semantic_map else "BASELINE"}\n'
            f'  Targets: {self.targets}\n'
            f'  Zones  : {self.zones}\n'
            f'  CmdVel : {self.cmd_vel_topics}'
        )

        self.nav_client.wait_for_server()
        self.get_logger().info('Waiting for 2D Pose Estimate in RViz...')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _amcl_pose_cb(self, msg: PoseWithCovarianceStamped):
        # FIX 3: Always store the map-frame yaw from AMCL so prescan can use it.
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.amcl_yaw = math.atan2(siny, cosy)

        if self.state == WAITING_FOR_POSE:
            self.get_logger().info('Initial pose received from AMCL! Starting mission.')
            self._publish_target()
            self._go_to_next_zone()

    def _detection_cb(self, msg: String):
        self.latest_detection = json.loads(msg.data)

    def _context_cb(self, msg: String):
        self.latest_context = json.loads(msg.data)

    def _scan_cb(self, msg: LaserScan):
        n = len(msg.ranges)
        valid = [msg.ranges[i % n] for i in range(-10, 11)
                 if not math.isinf(msg.ranges[i % n])
                 and not math.isnan(msg.ranges[i % n])
                 and msg.ranges[i % n] > 0.01]
        self.front_distance = min(valid) if valid else float('inf')

    def _odom_cb(self, msg: Odometry):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.robot_yaw = math.atan2(siny, cosy)

    # ── Control loop ──────────────────────────────────────────────────────────

    def _control_loop(self):
        if   self.state == NAVIGATING:        self._do_navigating()
        elif self.state == CLASSIFYING:       self._do_classifying()
        elif self.state == WRONG_ROOM:        self._do_wrong_room()
        elif self.state == NAVIGATING_INSIDE: self._do_navigating_inside()
        elif self.state == SEARCHING:         self._do_searching()
        elif self.state == ALIGNING:          self._do_aligning()
        elif self.state == APPROACHING:       self._do_approaching()
        elif self.state == REACHED:           self._do_reached()
        elif self.state == DONE:              self._stop()

    # ── State handlers ────────────────────────────────────────────────────────

    def _do_navigating(self):
        if not self.nav_goal_active:
            return
        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.nav_detect_count += 1
            if self.nav_detect_count >= self.NAV_DETECT_THRESHOLD:
                self.get_logger().info('[NAVIGATING] Target confirmed → cancelling Nav2 → ALIGNING')
                if self.nav_goal_handle:
                    self.nav_goal_handle.cancel_goal_async()
                self.nav_goal_active  = False
                self.nav_detect_count = 0
                self.spin_start_yaw   = None
                self._scan_ready      = False
                self.search_start_time = None
                self.state = ALIGNING
                return
        else:
            self.nav_detect_count = 0

        if self.nav_result is not None:
            result = self.nav_result
            self.nav_result      = None
            self.nav_goal_active = False
            if result == 'succeeded':
                self.get_logger().info('Arrived at zone. Starting classification scan.')
                self.context_counts = {}
                self._scan_ready    = False
                self.spin_start_yaw = None
                self.classify_start_time = time.monotonic()
                self._reset_classify_scan()
                self.search_start_time = None
                self.state = CLASSIFYING
            elif result != 'canceled':
                self._go_to_next_zone()

    def _do_classifying(self):
        now = time.monotonic()
        if self.classify_start_time is None:
            self.classify_start_time = now

        # ── Phase 1: Prescan ─ face toward the corridor interior ─────────────
        #
        # FIX 3: Use AMCL yaw (map-frame, drift-free) for the angular error
        # check instead of odometry yaw. Fall back to odom only if AMCL hasn't
        # published yet (shouldn't happen after initial pose is set).
        if not self._scan_ready:
            if self.current_zone in self.inner_zones:
                ix, iy = self.inner_zones[self.current_zone]
                ex, ey = self.zones[self.current_zone]
                prescan_yaw = math.atan2(iy - ey, ix - ex)
            else:
                wx, wy = self.zones[self.current_zone]
                prescan_yaw = 0.0 if wy >= 0 else math.pi

            # Prefer AMCL (map frame) over odom for the angle check
            current_yaw = self.amcl_yaw if self.amcl_yaw is not None else self.robot_yaw

            err = self._angle_diff(prescan_yaw, current_yaw)
            if abs(err) < math.radians(8.0):
                self._scan_ready = True
                self._start_classify_scan(now)
            else:
                if now - self.classify_start_time > self.classify_prescan_timeout:
                    self.get_logger().warn(
                        '[CLASSIFYING] Prescan alignment timeout; starting sweep from current heading.')
                    self._scan_ready = True
                    self._start_classify_scan(now)
                    return
                twist = Twist()
                twist.angular.z = 0.5 * math.copysign(1.0, err)
                self._publish_cmd(twist)
            return

        # ── Phase 2: Sweep ─ oscillate and accumulate detections ─────────────
        if self.classify_scan_start_time is None:
            self._start_classify_scan(now)
            return

        new_objects = []
        for d in self.latest_context:
            conf = float(d.get('confidence', 0.0))
            if conf >= 0.20:
                name = self._normalize_label(d.get('class', ''))
                if not name:
                    continue
                self.context_counts[name] = min(
                    3.0, self.context_counts.get(name, 0.0) + conf)
                if name not in self.classify_scan_seen_objects:
                    self.classify_scan_seen_objects.add(name)
                    new_objects.append(name)

        if new_objects:
            self.get_logger().info(
                '[CLASSIFYING] Objects seen so far: ' + self._format_seen_objects())

        # If the target itself is visible, skip straight to aligning
        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.get_logger().info('[CLASSIFYING] Target spotted during sweep! → ALIGNING')
            if self.classify_scan_use_action:
                self._cancel_classify_spin()
            else:
                self._stop()
            self._scan_ready = False
            self.classify_start_time = None
            self._reset_classify_scan()
            self.state = ALIGNING
            return

        # Early semantic exit
        elapsed = now - self.classify_scan_start_time
        if elapsed >= 1.0 and self.use_semantic_map:
            decision, best_room, exp_room = self._check_early_exit()
            if decision == 'wrong':
                self.get_logger().info(
                    f'[CLASSIFYING] Early exit at {elapsed:.1f}s: [{best_room}] not [{exp_room}] → next zone')
                # FIX 2: Save the classification even on early-exit
                self.classified_rooms[self.current_zone] = best_room
                self.get_logger().info(
                    f'[MEMORY] Saved: {self.current_zone} = {best_room}  '
                    f'(full map: {self.classified_rooms})')
                if self.classify_scan_use_action:
                    self._cancel_classify_spin()
                else:
                    self._stop()
                self._scan_ready = False
                self.classify_start_time = None
                self._reset_classify_scan()
                self.zones_this_target += 1
                self.unvisited_zones = [z for z in self.unvisited_zones
                                        if z != self.current_zone]
                self._go_to_next_zone()
                return
            elif decision == 'correct':
                self.get_logger().info(
                    f'[CLASSIFYING] Early confirmation at {elapsed:.1f}s: correct corridor → NAVIGATING_INSIDE')
                # FIX 2: Save the classification even on early-correct exit
                self.classified_rooms[self.current_zone] = best_room
                self.get_logger().info(
                    f'[MEMORY] Saved: {self.current_zone} = {best_room}  '
                    f'(full map: {self.classified_rooms})')
                if self.classify_scan_use_action:
                    self._cancel_classify_spin()
                else:
                    self._stop()
                self._scan_ready = False
                self.classify_start_time = None
                self._reset_classify_scan()
                self._go_to_inner_zone()
                return

        # Full sweep complete → classify and decide
        if elapsed >= self.classify_dwell_s:
            self.get_logger().info(
                f'[CLASSIFYING] Sweep complete ({elapsed:.1f}s). Classifying...')
            if self.classify_scan_use_action and self.classify_spin_active:
                self._cancel_classify_spin()
                return
            self._stop()
            self._scan_ready = False
            self.classify_start_time = None
            self._reset_classify_scan()
            self._classify_and_decide()
            return

        if not self.classify_scan_use_action:
            twist = self._classify_scan_twist(now)
            self._publish_cmd(twist)

    def _classify_and_decide(self):
        room_scores = {r: 0.0 for r in SEMANTIC_ROOMS}
        for cls_name, acc_conf in self.context_counts.items():
            if cls_name in ROOM_SCORES:
                for room, weight in ROOM_SCORES[cls_name].items():
                    if room in room_scores:
                        room_scores[room] += weight * acc_conf

        best_room  = max(room_scores, key=room_scores.get)
        best_score = room_scores[best_room]
        scores_sorted = sorted(room_scores.values(), reverse=True)
        margin = scores_sorted[0] - scores_sorted[1] if len(scores_sorted) > 1 else best_score
        total_score = sum(room_scores.values())

        target_raw    = self.targets[self.target_index]
        target        = self._normalize_label(target_raw)
        expected_room = self.target_rooms.get(target, '')

        self.get_logger().info(
            f'[CLASSIFYING] Scan summary: objects=[{self._format_seen_objects()}] '
            f'| room_scores=[{self._format_room_scores(room_scores)}] '
            f'| total={total_score:.1f}'
        )
        self.get_logger().info(
            f'Classified as [{best_room}] (score={best_score:.1f}), '
            f'looking for [{expected_room}] to find [{target_raw}]')

        # FIX 2: Persist the classification result regardless of outcome.
        self.classified_rooms[self.current_zone] = best_room
        self.get_logger().info(
            f'[MEMORY] Saved: {self.current_zone} = {best_room}  '
            f'(full map: {self.classified_rooms})')

        if self.use_semantic_map and len(self.zones) == 1:
            correct = (expected_room in ('', best_room))
            if correct and best_score <= 1.0:
                self.get_logger().info(
                    'Single-zone mission: proceeding inside despite low semantic score.')
        else:
            correct = (best_room == expected_room and best_score > 1.0 and margin > 1.0) \
                      if self.use_semantic_map else True

        if correct:
            self._go_to_inner_zone()
        else:
            self.zones_this_target += 1
            self.state = WRONG_ROOM

    def _do_wrong_room(self):
        self.unvisited_zones = [z for z in self.unvisited_zones if z != self.current_zone]
        self._go_to_next_zone()

    def _do_navigating_inside(self):
        if not self.nav_goal_active:
            return

        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.nav_detect_count += 1
            if self.nav_detect_count >= self.NAV_DETECT_THRESHOLD:
                self.get_logger().info('[NAVIGATING_INSIDE] Target spotted early! → cancelling Nav2 → ALIGNING')
                if self.nav_goal_handle:
                    self.nav_goal_handle.cancel_goal_async()
                self.nav_goal_active  = False
                self.nav_detect_count = 0
                self.spin_start_yaw   = None
                self.search_start_time = None
                self.state = ALIGNING
                return
        else:
            self.nav_detect_count = 0

        if self.nav_result is not None:
            result = self.nav_result
            self.nav_result      = None
            self.nav_goal_active = False
            if result == 'succeeded':
                self.get_logger().info('Arrived at inside coordinate. Starting 360° search.')
                self.state = SEARCHING
            elif result != 'canceled':
                self.get_logger().warn('Failed to reach inside coordinate. Searching from here anyway.')
                self.state = SEARCHING

    def _do_searching(self):
        if not self.spin_active:
            self.search_start_time = time.monotonic()
            self.get_logger().info(f'360° search for [{self.targets[self.target_index]}] via Nav2 Spin action')
            if not self.spin_client.wait_for_server(timeout_sec=2.0):
                self.get_logger().warn('[SEARCHING] Spin action server not available; falling back to raw Twist')
                self._searching_raw_fallback()
                return
            goal = Spin.Goal()
            goal.target_yaw = 2 * math.pi
            send_future = self.spin_client.send_goal_async(goal)
            send_future.add_done_callback(self._spin_goal_accepted_cb)
            self.spin_active = True
            return

        if (self.search_start_time is not None
                and time.monotonic() - self.search_start_time > self.search_sweep_timeout):
            self.get_logger().warn('[SEARCHING] Sweep timeout → cancelling spin → next zone')
            if hasattr(self, 'spin_goal_handle') and self.spin_goal_handle:
                self.spin_goal_handle.cancel_goal_async()
            self.spin_active = False
            self.spin_goal_handle = None
            self.search_start_time = None
            self.unvisited_zones = [z for z in self.unvisited_zones if z != self.current_zone]
            self._go_to_next_zone()
            return

        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.get_logger().info(f'Target spotted! conf={det["confidence"]:.2f} → cancelling spin → ALIGNING')
            if hasattr(self, 'spin_goal_handle') and self.spin_goal_handle:
                self.spin_goal_handle.cancel_goal_async()
            self.spin_active = False
            self.spin_goal_handle = None
            self.search_start_time = None
            self.state = ALIGNING

    def _spin_goal_accepted_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('[SEARCHING] Spin goal rejected!')
            self.spin_active = False
            return
        self.spin_goal_handle = handle
        handle.get_result_async().add_done_callback(self._spin_result_cb)

    def _spin_result_cb(self, future):
        self.spin_active = False
        self.spin_goal_handle = None
        from action_msgs.msg import GoalStatus
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warn('[SEARCHING] 360° done, target not found → next zone')
            self.unvisited_zones = [z for z in self.unvisited_zones if z != self.current_zone]
            self.search_start_time = None
            self._go_to_next_zone()
        elif status != GoalStatus.STATUS_CANCELED:
            self.get_logger().warn(f'[SEARCHING] Spin ended with status {status} → next zone')
            self.unvisited_zones = [z for z in self.unvisited_zones if z != self.current_zone]
            self.search_start_time = None
            self._go_to_next_zone()

    def _searching_raw_fallback(self):
        if self.spin_start_yaw is None:
            self.spin_start_yaw = self.robot_yaw
            self.last_yaw       = self.robot_yaw
            self.total_rotated  = 0.0

        delta = self._angle_diff(self.robot_yaw, self.last_yaw)
        self.total_rotated += abs(delta)
        self.last_yaw = self.robot_yaw

        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self._stop()
            self.spin_start_yaw = None
            self.search_start_time = None
            self.state = ALIGNING
            return

        if self.total_rotated >= 2 * math.pi - 0.1:
            self.spin_start_yaw = None
            self.search_start_time = None
            self.get_logger().warn('[SEARCHING] 360° done (fallback), not found → next zone')
            self.unvisited_zones = [z for z in self.unvisited_zones if z != self.current_zone]
            self._go_to_next_zone()
            return

        twist = Twist()
        twist.angular.z = self.rotate_speed
        self._publish_cmd(twist)

    def _do_aligning(self):
        det = self.latest_detection
        if not det['detected'] or det['confidence'] < self.conf_thresh:
            self.align_miss_count += 1
            if self.align_miss_count >= self.ALIGN_MISS_LIMIT:
                self.get_logger().warn('[ALIGNING] Lost target → SEARCHING')
                self.align_miss_count = 0
                self.spin_start_yaw   = None
                self.search_start_time = None
                self.state = SEARCHING
            else:
                self._stop()
            return

        self.align_miss_count = 0
        angle = det['angle_deg']
        if abs(angle) <= self.angle_tol:
            self.get_logger().info('[ALIGNING] Centered → APPROACHING')
            self._stop()
            self.state = APPROACHING
            return

        w = max(-0.25, min(0.25, -0.015 * angle * 10.0))
        twist = Twist()
        twist.angular.z = w
        self._publish_cmd(twist)

    def _do_approaching(self):
        det = self.latest_detection

        # ── bbox-size stop (catches lidar-transparent objects like teddy bears) ──
        # Stop if the object fills more than 35% of frame width
        BBOX_STOP_FRACTION = 0.35
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            bbox_fraction = det['bbox_width_px'] / float(self.img_width)
            if bbox_fraction >= BBOX_STOP_FRACTION:
                self.zones_this_target += 1
                self.get_logger().info(
                    f'[APPROACHING] TARGET REACHED (bbox stop at '
                    f'{bbox_fraction:.0%} frame width)!\n'
                    f'  Target: [{self.targets[self.target_index]}]\n'
                    f'  Zone  : [{self.current_zone}]')
                self._stop()
                self.state = REACHED
                return

        # ── LiDAR stop (reliable for hard objects) ────────────────────────────
        if self.front_distance <= self.stop_dist:
            self.zones_this_target += 1
            self.get_logger().info(
                f'[APPROACHING] TARGET REACHED (lidar stop at '
                f'{self.front_distance:.2f}m)!\n'
                f'  Target: [{self.targets[self.target_index]}]\n'
                f'  Zone  : [{self.current_zone}]')
            self._stop()
            self.state = REACHED
            return

        if not det['detected'] or det['confidence'] < self.conf_thresh:
            self.align_miss_count += 1
            if self.align_miss_count >= self.ALIGN_MISS_LIMIT:
                self.get_logger().warn('[APPROACHING] Lost target → SEARCHING')
                self.align_miss_count = 0
                self.state = SEARCHING
            else:
                self._stop()
            return

        self.align_miss_count = 0
        correction = max(-0.3, min(0.3, -self.align_kp * det['angle_deg'] * 5.0))
        twist = Twist()
        twist.linear.x  = self.drive_speed
        twist.angular.z = correction
        self._publish_cmd(twist)

    def _do_reached(self):
        self._stop()
        target_name = self.targets[self.target_index]
        self.total_zones_per_target.append(self.zones_this_target)
        self.get_logger().info(f'[{target_name.upper()}] FOUND in {self.zones_this_target} zones')

        self.target_index += 1
        if self.target_index >= len(self.targets):
            avg = sum(self.total_zones_per_target) / len(self.total_zones_per_target)
            self.get_logger().info(
                f'MISSION COMPLETE — all targets found.\n'
                f'  Mode : {"SEMANTIC" if self.use_semantic_map else "BASELINE"}\n'
                f'  Avg zones/target: {avg:.1f}\n'
                f'  Room memory at end: {self.classified_rooms}')
            self.state = DONE
            return

        # FIX 2: Reset per-target state but DO NOT clear classified_rooms.
        # The room map is reused for all subsequent targets.
        self.unvisited_zones   = self._prioritise_zones_for_current_target()
        self.zones_this_target = 0
        self.spin_start_yaw    = None
        self.search_start_time = None
        self.align_miss_count  = 0
        self.context_counts    = {}
        self._scan_ready       = False
        self.classify_start_time = None
        self._reset_classify_scan()
        self._publish_target()
        self._go_to_next_zone()

    # ── FIX 2: Zone prioritisation helper ─────────────────────────────────────

    def _prioritise_zones_for_current_target(self) -> list:
        """
        Return the full zone list sorted so that:
          1. Zones already classified as the expected room come first.
          2. Unclassified zones come next.
          3. Zones known to be wrong come last (still visited as fallback).

        This is called at the start of each new target so Mission 2+ can
        skip straight to the corridor that was identified in Mission 1.
        """
        all_zones = list(self.zones.keys())

        if not self.use_semantic_map or not self.classified_rooms:
            return all_zones

        target = self._normalize_label(self.targets[self.target_index])
        expected_room = self.target_rooms.get(target, '')

        if not expected_room:
            return all_zones

        known_correct  = [z for z in all_zones if self.classified_rooms.get(z) == expected_room]
        known_wrong    = [z for z in all_zones
                          if z not in known_correct
                          and self.classified_rooms.get(z) is not None
                          and self.classified_rooms.get(z) != expected_room]
        unknown        = [z for z in all_zones if z not in known_correct and z not in known_wrong]

        ordered = known_correct + unknown + known_wrong

        if known_correct:
            self.get_logger().info(
                f'[MEMORY] Mission {self.target_index + 1}: target=[{self.targets[self.target_index]}] '
                f'expected_room=[{expected_room}] → going directly to {known_correct} '
                f'(skipping wrong: {known_wrong})')
        else:
            self.get_logger().info(
                f'[MEMORY] Mission {self.target_index + 1}: no classified corridor matches '
                f'[{expected_room}] yet — visiting in order: {ordered}')

        return ordered

    def _reset_classify_scan(self):
        self.classify_scan_start_time = None
        self.classify_scan_reference_yaw = None
        self.classify_scan_target_yaw = None
        self.classify_scan_direction = 1
        self.classify_scan_use_action = False
        self.classify_spin_active = False
        self.classify_spin_goal_handle = None
        self.classify_spin_cancel_requested = False
        self.classify_scan_seen_objects = set()

    def _start_classify_scan(self, now: float):
        # FIX 3: Use AMCL yaw as the reference so the sweep is anchored in
        # the map frame rather than the potentially drifted odom frame.
        ref_yaw = self.amcl_yaw if self.amcl_yaw is not None else self.robot_yaw
        self.classify_scan_start_time = now
        self.classify_scan_reference_yaw = ref_yaw
        self.classify_scan_direction = 1
        self.classify_scan_target_yaw = self._wrap_angle(
            ref_yaw + self.classify_scan_sweep)
        if self.spin_client.wait_for_server(timeout_sec=2.0):
            self.classify_scan_use_action = True
            delta = self._angle_diff(self.classify_scan_target_yaw, ref_yaw)
            self._send_classify_spin_goal(delta)
        else:
            self.classify_scan_use_action = False
            self.get_logger().warn(
                '[CLASSIFYING] Spin action server unavailable; falling back to raw Twist sweep')

    def _send_classify_spin_goal(self, target_yaw: float):
        goal = Spin.Goal()
        goal.target_yaw = target_yaw
        send_future = self.spin_client.send_goal_async(goal)
        send_future.add_done_callback(self._classify_spin_goal_accepted_cb)
        self.classify_spin_active = True

    def _classify_spin_goal_accepted_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('[CLASSIFYING] Spin goal rejected!')
            self.classify_spin_active = False
            self.classify_spin_goal_handle = None
            self.classify_scan_use_action = False
            return
        self.classify_spin_goal_handle = handle
        handle.get_result_async().add_done_callback(self._classify_spin_result_cb)

    def _classify_spin_result_cb(self, future):
        from action_msgs.msg import GoalStatus

        status = future.result().status
        self.classify_spin_active = False
        self.classify_spin_goal_handle = None
        self.classify_spin_cancel_requested = False

        if status == GoalStatus.STATUS_CANCELED:
            return

        if status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warn(f'[CLASSIFYING] Spin ended with status {status}; switching to raw sweep')
            self.classify_scan_use_action = False
            return

        if self.state != CLASSIFYING or self.classify_scan_start_time is None:
            return

        if time.monotonic() - self.classify_scan_start_time >= self.classify_dwell_s:
            return

        # FIX 3: Use AMCL yaw for the return sweep too
        current_yaw = self.amcl_yaw if self.amcl_yaw is not None else self.robot_yaw
        self.classify_scan_direction *= -1
        self.classify_scan_target_yaw = self._wrap_angle(
            self.classify_scan_reference_yaw +
            self.classify_scan_direction * self.classify_scan_sweep)
        delta = self._angle_diff(self.classify_scan_target_yaw, current_yaw)
        self._send_classify_spin_goal(delta)

    def _cancel_classify_spin(self):
        if self.classify_spin_cancel_requested:
            return
        self.classify_spin_cancel_requested = True
        if self.classify_spin_goal_handle:
            self.classify_spin_goal_handle.cancel_goal_async()

    def _classify_scan_twist(self, now: float) -> Twist:
        if (self.classify_scan_start_time is None
                or self.classify_scan_reference_yaw is None
                or self.classify_scan_target_yaw is None):
            self._start_classify_scan(now)

        # FIX 3: Use AMCL yaw for the twist-based sweep error too
        current_yaw = self.amcl_yaw if self.amcl_yaw is not None else self.robot_yaw
        err = self._angle_diff(self.classify_scan_target_yaw, current_yaw)
        if abs(err) <= math.radians(4.0):
            self.classify_scan_direction *= -1
            self.classify_scan_target_yaw = self._wrap_angle(
                self.classify_scan_reference_yaw
                + self.classify_scan_direction * self.classify_scan_sweep)
            err = self._angle_diff(self.classify_scan_target_yaw, current_yaw)

        twist = Twist()
        twist.angular.z = abs(self.classify_scan_speed) * math.copysign(1.0, err)
        return twist

    # ── Early-exit helper ─────────────────────────────────────────────────────

    def _check_early_exit(self):
        room_scores = {r: 0.0 for r in SEMANTIC_ROOMS}
        for cls_name, acc_conf in self.context_counts.items():
            if cls_name in ROOM_SCORES:
                for room, weight in ROOM_SCORES[cls_name].items():
                    if room in room_scores:
                        room_scores[room] += weight * acc_conf

        target_raw    = self.targets[self.target_index]
        target        = self._normalize_label(target_raw)
        expected_room = self.target_rooms.get(target, '')

        if len(room_scores) == 1:
            only_room = next(iter(room_scores.keys()))
            if expected_room in ('', only_room):
                return 'correct', only_room, expected_room or only_room

        best_room     = max(room_scores, key=room_scores.get)
        best_score    = room_scores[best_room]
        scores_sorted = sorted(room_scores.values(), reverse=True)
        margin = scores_sorted[0] - scores_sorted[1] if len(scores_sorted) > 1 else best_score
        expected_score = room_scores.get(expected_room, 0.0)

        if (best_room == expected_room
                and best_score > self.early_exit_correct_score
                and margin > self.early_exit_correct_margin):
            return 'correct', best_room, expected_room

        if (best_room != expected_room
                and best_score > self.early_exit_wrong_score
                and margin > self.early_exit_wrong_margin
                and expected_score <= 0.0):
            return 'wrong', best_room, expected_room

        return None, best_room, expected_room

    # ── Nav2 helpers ──────────────────────────────────────────────────────────

    def _go_to_next_zone(self):
        self.search_start_time = None
        if not self.unvisited_zones:
            self.get_logger().warn('All zones visited — resetting.')
            self.unvisited_zones = self._prioritise_zones_for_current_target()
        self.current_zone = self.unvisited_zones[0]
        x, y = self.zones[self.current_zone]

        # FIX 3: Set nav goal orientation to face into the corridor interior
        # rather than the hardcoded ±π/2. This means AMCL/Nav2 will try to
        # arrive already facing the right direction, minimising prescan time.
        if self.current_zone in self.inner_zones:
            ix, iy = self.inner_zones[self.current_zone]
            arrival_yaw = math.atan2(iy - y, ix - x)
        else:
            arrival_yaw = math.pi / 2 if y >= 0 else -math.pi / 2

        self.get_logger().info(
            f'Navigating to [{self.current_zone}] ({x:.2f}, {y:.2f}) '
            f'arrival_yaw={math.degrees(arrival_yaw):.1f}°')
        self._send_nav_goal(x, y, arrival_yaw)
        self.state = NAVIGATING

    def _go_to_inner_zone(self):
        self.search_start_time = None
        if self.current_zone in self.inner_zones:
            x, y = self.inner_zones[self.current_zone]
            # Face further into the corridor (same direction as entry→inner)
            ex, ey = self.zones[self.current_zone]
            inner_yaw = math.atan2(y - ey, x - ex)
            self.get_logger().info(
                f'Moving to INNER coordinate for [{self.current_zone}] ({x:.2f}, {y:.2f})')
            self._send_nav_goal(x, y, inner_yaw)
            self.state = NAVIGATING_INSIDE
        else:
            self.get_logger().info(
                f'No inner coordinate defined for [{self.current_zone}]. Proceeding to SEARCHING.')
            self.state = SEARCHING

    def _send_nav_goal(self, x: float, y: float, yaw: float = None):
        """
        FIX 3: Accept an explicit arrival yaw so the robot is oriented
        correctly when Nav2 finishes navigating to the goal pose.
        Falls back to ±π/2 only if no yaw is supplied.
        """
        if yaw is None:
            yaw = math.pi / 2 if y >= 0 else -math.pi / 2

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp    = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        self.nav_goal_active = True
        self.nav_result      = None
        send_future = self.nav_client.send_goal_async(goal)
        send_future.add_done_callback(self._goal_accepted_cb)

    def _goal_accepted_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('[NAV] Goal rejected!')
            self.nav_goal_active = False
            return
        self.nav_goal_handle = handle
        handle.get_result_async().add_done_callback(self._goal_result_cb)

    def _goal_result_cb(self, future):
        from action_msgs.msg import GoalStatus
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.nav_result = 'succeeded'
            self.nav_retry_count = 0
        elif status == GoalStatus.STATUS_CANCELED:
            self.nav_result = 'canceled'
            self.nav_retry_count = 0
        else:
            self.nav_retry_count += 1
            if self.nav_retry_count <= self.nav_max_retries:
                self.get_logger().warn(f'[NAV] Failed — retry {self.nav_retry_count}')
                self.nav_result      = None
                self.nav_goal_active = False
                if self.current_zone:
                    x, y = self.zones[self.current_zone]
                    self._send_nav_goal(x, y)
            else:
                self.get_logger().error('[NAV] Max retries reached → next zone')
                self.nav_result      = f'failed ({status})'
                self.nav_retry_count = 0

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _publish_target(self):
        if self.target_index < len(self.targets):
            msg = String()
            msg.data = self.targets[self.target_index]
            self.target_pub.publish(msg)
            self.get_logger().info(
                f'MISSION {self.target_index + 1}/{len(self.targets)}: '
                f'Find the [{msg.data}]')

    @staticmethod
    def _angle_diff(a, b):
        d = a - b
        while d >  math.pi: d -= 2 * math.pi
        while d < -math.pi: d += 2 * math.pi
        return d

    @staticmethod
    def _humanize_label(label: str):
        return str(label).replace('_', ' ')

    def _format_seen_objects(self):
        if not self.classify_scan_seen_objects:
            return 'none'
        items = sorted(
            self.classify_scan_seen_objects,
            key=lambda name: (-self.context_counts.get(name, 0.0), self._humanize_label(name))
        )
        return ', '.join(
            f'{self._humanize_label(name)}({self.context_counts.get(name, 0.0):.2f})'
            for name in items
        )

    @staticmethod
    def _format_room_scores(room_scores):
        return ', '.join(f'{room}={score:.1f}' for room, score in room_scores.items())

    @staticmethod
    def _wrap_angle(angle):
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle

    def _stop(self):
        self._publish_cmd(Twist())

    def _publish_cmd(self, twist: Twist):
        now = time.monotonic()
        total_subscribers = 0
        for pub in self.cmd_pubs:
            pub.publish(twist)
            total_subscribers += pub.get_subscription_count()

        if total_subscribers == 0 and now - self.last_cmd_warn_time > 5.0:
            self.last_cmd_warn_time = now
            self.get_logger().warn(
                f'No subscribers on cmd topics {self.cmd_vel_topics}; rotate/drive commands may be ignored.')

    def destroy_node(self):
        self._stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SearchNavigateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()