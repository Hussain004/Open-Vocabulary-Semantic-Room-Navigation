#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan
from nav2_msgs.action import NavigateToPose
import json
import math
import time


# ── States ────────────────────────────────────────────────────────
NAVIGATING    = 'NAVIGATING'
CLASSIFYING   = 'CLASSIFYING'
WRONG_ROOM    = 'WRONG_ROOM'
SEARCHING     = 'SEARCHING'
ALIGNING      = 'ALIGNING'
APPROACHING   = 'APPROACHING'
REACHED       = 'REACHED'
DONE          = 'DONE'

# ── Semantic room scoring ─────────────────────────────────────────
# NOTE: YOLO-World detects all tables (dining table, coffee table, desk) as 'desk'
# So 'desk' is a shared signal across kitchen, office, and livingroom.
# Room-exclusive objects (toilet, refrigerator, sofa, bookshelf) carry the most weight.
ROOM_SCORES = {
    # Bathroom-exclusive (very strong signal)
    'toilet':       {'bathroom':    +5.0},
    'bathtub':      {'bathroom':    +5.0},
    # Kitchen-exclusive
    'refrigerator': {'kitchen':    +5.0},
    # Office-exclusive (custom distinctive objects)
    'bookshelf':       {'office': +5.0},
    'fire extinguisher': {'office': +4.5},  # Highly distinctive
    'office chair':    {'office': +3.0},
    # Living room-exclusive
    'sofa':         {'livingroom': +5.0},
    'potted plant': {'livingroom': +2.0},
    # Shared/ambiguous signals
    'desk':         {'kitchen':    +1.0,   # dining table detected as desk
                     'office':     +1.5,   # actual desk detected as desk
                     'livingroom': +1.0},  # coffee table detected as desk
    'chair':        {'kitchen':    +0.5,
                     'livingroom': +0.5},
    'book':         {'office':     +2.0},
}

TARGET_ROOMS = {
    'refrigerator': 'kitchen'
}


class SearchNavigateNode(Node):

    def __init__(self):
        super().__init__('search_navigate_node')

        # ── Parameters ───────────────────────────────────────────
        self.declare_parameter('confidence_threshold', 0.28)
        self.declare_parameter('angle_tolerance_deg',  8.0)
        self.declare_parameter('stop_distance_m',      0.65)
        self.declare_parameter('rotate_speed',         0.25)
        self.declare_parameter('align_kp',             0.015)
        self.declare_parameter('drive_speed',          0.18)
        self.declare_parameter('targets',
            ['refrigerator'])
        self.declare_parameter('use_semantic_map', True)
        # Early exit thresholds
        self.declare_parameter('early_exit_min_rotation_deg', 30.0)
        self.declare_parameter('early_exit_correct_score', 2.0)
        self.declare_parameter('early_exit_correct_margin', 1.5)
        self.declare_parameter('early_exit_wrong_score', 2.0)
        self.declare_parameter('early_exit_wrong_margin', 1.5)
        # Navigation retry
        self.declare_parameter('nav_max_retries', 3)

        self.conf_thresh      = self.get_parameter('confidence_threshold').value
        self.angle_tol        = self.get_parameter('angle_tolerance_deg').value
        self.stop_dist        = self.get_parameter('stop_distance_m').value
        self.rotate_speed     = self.get_parameter('rotate_speed').value
        self.align_kp         = self.get_parameter('align_kp').value
        self.drive_speed      = self.get_parameter('drive_speed').value
        self.targets          = self.get_parameter('targets').value
        self.use_semantic_map = self.get_parameter('use_semantic_map').value
        self.early_exit_min_rot = math.radians(
            self.get_parameter('early_exit_min_rotation_deg').value)
        self.early_exit_correct_score = self.get_parameter(
            'early_exit_correct_score').value
        self.early_exit_correct_margin = self.get_parameter(
            'early_exit_correct_margin').value
        self.early_exit_wrong_score = self.get_parameter(
            'early_exit_wrong_score').value
        self.early_exit_wrong_margin = self.get_parameter(
            'early_exit_wrong_margin').value
        self.nav_max_retries = self.get_parameter('nav_max_retries').value
        self.nav_retry_count = 0

        # ── Zone waypoints (from real map coordinates) ────────────
        self.zones = {
            'office':     ( 5.18,  2.70),
            'livingroom': ( 5.01, -2.41),
            'bathroom':   (-5.27, -2.77),
            'kitchen':    (-5.10,  2.96),
        }

        self.target_rooms = TARGET_ROOMS

        # ── State ────────────────────────────────────────────────
        self.state              = NAVIGATING
        self.target_index       = 0
        self.current_zone       = None
        self.unvisited_zones    = list(self.zones.keys())

        # ── Nav2 action client ───────────────────────────────────
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.nav_goal_active   = False
        self.nav_goal_handle   = None
        self.nav_result        = None

        # ── Spin tracking ────────────────────────────────────────
        self.spin_start_yaw    = None
        self.total_rotated     = 0.0
        self.last_yaw          = None

        # ── Context accumulator ──────────────────────────────────
        self.context_counts    = {}
        self._scan_ready       = False

        # ── Alignment ────────────────────────────────────────────
        self.align_miss_count  = 0
        self.ALIGN_MISS_LIMIT  = 15

        # ── Robot pose ───────────────────────────────────────────
        self.robot_yaw         = 0.0

        # ── Metrics ──────────────────────────────────────────────
        self.zones_this_target         = 0
        self.total_zones_per_target    = []

        self.nav_detect_count = 0
        self.NAV_DETECT_THRESHOLD = 5

        # ── Sensor data ──────────────────────────────────────────
        self.latest_detection  = {
            'detected': False, 'angle_deg': 0.0, 'confidence': 0.0}
        self.latest_context    = []
        self.front_distance    = float('inf')

        # ── ROS ──────────────────────────────────────────────────
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel_unstamped', 10)
        self.target_pub = self.create_publisher(String, '/current_target', 10)

        self.create_subscription(
            String,    '/yolo_detection', self.detection_cb, 10)
        self.create_subscription(
            String,    '/yolo_context',   self.context_cb,   10)
        self.create_subscription(
            LaserScan, '/scan',           self.scan_cb,      10)

        # Get yaw from TF instead of odom to work with Nav2
        from nav_msgs.msg import Odometry
        self.create_subscription(
            Odometry, '/odom', self.odom_cb, 10)

        self.create_timer(0.1, self.control_loop)

        self.get_logger().info(
            f'YOLO-World Semantic Navigator'
            f'Mode : {"SEMANTIC" if self.use_semantic_map else "BASELINE (no semantics)"}{" " if self.use_semantic_map else ""}\n'
        )

        # Wait for Nav2 action server
        self.nav_client.wait_for_server()

        # Start by navigating to first zone
        self._publish_target()
        self._go_to_next_zone()

    # ── Callbacks ────────────────────────────────────────────────

    def detection_cb(self, msg: String):
        self.latest_detection = json.loads(msg.data)

    def context_cb(self, msg: String):
        self.latest_context = json.loads(msg.data)

    def scan_cb(self, msg: LaserScan):
        ranges = msg.ranges
        n      = len(ranges)
        valid  = [
            ranges[i % n] for i in range(-10, 11)
            if not math.isinf(ranges[i % n])
            and not math.isnan(ranges[i % n])
            and ranges[i % n] > 0.01
        ]
        self.front_distance = min(valid) if valid else float('inf')

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.robot_yaw = math.atan2(siny, cosy)

    # ── Main loop ────────────────────────────────────────────────

    def control_loop(self):
        if   self.state == NAVIGATING:  self._do_navigating()
        elif self.state == CLASSIFYING: self._do_classifying()
        elif self.state == WRONG_ROOM:  self._do_wrong_room()
        elif self.state == SEARCHING:   self._do_searching()
        elif self.state == ALIGNING:    self._do_aligning()
        elif self.state == APPROACHING: self._do_approaching()
        elif self.state == REACHED:     self._do_reached()
        elif self.state == DONE:        self._stop()

    # ── State handlers ───────────────────────────────────────────

    def _do_navigating(self):
        """Wait for Nav2 to reach the current zone."""
        if not self.nav_goal_active:
            return  # still waiting for goal to be accepted

        # Check if target visible while navigating
        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.nav_detect_count += 1
            if self.nav_detect_count >= self.NAV_DETECT_THRESHOLD:
                self.get_logger().info(
                    '[NAVIGATING] Target confirmed for 5 frames. Cancelling nav → ALIGNING'
                )
                if self.nav_goal_handle:
                    self.nav_goal_handle.cancel_goal_async()
                self.nav_goal_active  = False
                self.nav_detect_count = 0
                self.spin_start_yaw   = None
                self._scan_ready      = False
                self.state = ALIGNING
                return
        else:
            self.nav_detect_count = 0

        # Check if Nav2 reached the goal
        if self.nav_result is not None:
            result = self.nav_result
            self.nav_result      = None
            self.nav_goal_active = False

            if result == 'succeeded':
                zone_num = len(self.zones) - len(self.unvisited_zones) + 1
                self.get_logger().info(
                    f'Arrived at Room {zone_num}. Starting classification scan:'
                )
                self.context_counts = {}
                self._scan_ready    = False
                self.spin_start_yaw = None
                self.state = CLASSIFYING
            elif result == 'canceled':
                # Already handled in _do_navigating above — just clear result
                pass
            else:
                self._go_to_next_zone()

    def _do_classifying(self):
        """
        Spin up to 180° but exit early if room identity is already clear.
        Early exit fires when:
        - negative evidence is strong (clearly wrong room), OR
        - positive evidence is strong (clearly correct room → search)
        """
        # Phase 0 — orient to face room interior
        if not self._scan_ready:
            wx, wy = self.zones[self.current_zone]
            prescan_yaw = 0.0 if wy > 0 else math.pi
            err = self._angle_diff(prescan_yaw, self.robot_yaw)
            if abs(err) < math.radians(8.0):
                self._scan_ready = True
                zone_num = len(self.zones) - len(self.unvisited_zones) + 1
                self.get_logger().info(
                    f'Scanning Room {zone_num} ({math.degrees(0):.0f}° → 180°):'
                )
            else:
                twist = Twist()
                twist.angular.z = 0.5 * math.copysign(1.0, err)
                self.cmd_pub.publish(twist)
            return

        # Phase 1 — initialise spin
        if self.spin_start_yaw is None:
            self.spin_start_yaw = self.robot_yaw
            self.last_yaw       = self.robot_yaw
            self.total_rotated  = 0.0

        # Accumulate rotation
        delta = self._angle_diff(self.robot_yaw, self.last_yaw)
        self.total_rotated += abs(delta)
        self.last_yaw = self.robot_yaw

        # Accumulate context every frame
        for d in self.latest_context:
            name = d['class']
            conf = d['confidence']
            if conf >= 0.20:
                self.context_counts[name] = min(
                    3.0, self.context_counts.get(name, 0) + conf)

        # Target spotted — grab it immediately
        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.get_logger().info('[CLASSIFYING] Target spotted! → ALIGNING')
            self._stop()
            self.spin_start_yaw = None
            self._scan_ready    = False
            self.state = ALIGNING
            return

        # ── Early exit check (runs every frame after min rotation) ──
        # Only start checking after configured minimum rotation
        if self.total_rotated >= self.early_exit_min_rot and self.use_semantic_map:
            early_decision, best_room, expected_room = self._check_early_exit()
            if early_decision == 'wrong':
                self.get_logger().info(
                    f'Early exit after {math.degrees(self.total_rotated):.0f}° '
                    f'- [{best_room}] detected, not [{expected_room}]'
                )
                self.spin_start_yaw = None
                self._scan_ready    = False
                self._stop()
                self.zones_this_target += 1
                self.unvisited_zones = [
                    z for z in self.unvisited_zones
                    if z != self.current_zone
                ]
                self._go_to_next_zone()
                return
            elif early_decision == 'correct':
                self.get_logger().info(
                    f'Early confirmation after '
                    f'{math.degrees(self.total_rotated):.0f}° → correct room identified!'
                )
                self.spin_start_yaw = None
                self._scan_ready    = False
                self._stop()
                self.state = SEARCHING
                return

        # Full 180° done without early exit — make final decision
        if self.total_rotated >= math.pi - 0.1:
            self.spin_start_yaw = None
            self._scan_ready    = False
            self._stop()
            self._classify_and_decide()
            return

        # Keep spinning
        twist = Twist()
        twist.angular.z = self.rotate_speed
        self.cmd_pub.publish(twist)

        self.get_logger().info(
            f'   {math.degrees(self.total_rotated):.0f}°/180° | '
            f'Detected: {list(self.context_counts.keys())}',
            throttle_duration_sec=1.0
        )

    def _classify_and_decide(self):
        room_scores = {
            'kitchen': 0.0, 'office': 0.0,
            'bathroom': 0.0, 'livingroom': 0.0
        }
        for cls_name, acc_conf in self.context_counts.items():
            if cls_name in ROOM_SCORES:
                for room, weight in ROOM_SCORES[cls_name].items():
                    room_scores[room] += weight * acc_conf

        best_room  = max(room_scores, key=room_scores.get)
        best_score = room_scores[best_room]
        scores_sorted = sorted(room_scores.values(), reverse=True)
        margin = scores_sorted[0] - scores_sorted[1]

        target        = self.targets[self.target_index]
        expected_room = self.target_rooms.get(target, '')

        zone_num = len(self.zones) - len(self.unvisited_zones) + 1
        self.get_logger().info(
            f'Room {zone_num} classified as: [{best_room.upper()}] '
            f'(score={best_score:.1f})\n'
            f'   Objects seen: {list(self.context_counts.keys())}\n'
            f'   Looking for : [{expected_room.upper()}] to find [{target}]'
        )

        if self.use_semantic_map:
            correct = (
                best_room == expected_room and
                best_score > 1.0 and
                margin > 1.0
            )
        else:
            correct = True  # baseline: always search

        if correct:
            self.get_logger().info(
                f'Correct room! Switching to full search:'
            )
            self.spin_start_yaw = None
            self.state = SEARCHING
        else:
            self.get_logger().info(
                f'Wrong room - leaving immediately'
            )
            self.zones_this_target += 1
            self.state = WRONG_ROOM

    def _do_wrong_room(self):
        """Remove current zone and navigate to next."""
        self.unvisited_zones = [
            z for z in self.unvisited_zones
            if z != self.current_zone
        ]
        self._go_to_next_zone()

    def _do_searching(self):
        """Full 360° spin looking for target."""
        if self.spin_start_yaw is None:
            self.spin_start_yaw = self.robot_yaw
            self.last_yaw       = self.robot_yaw
            self.total_rotated  = 0.0
            self.get_logger().info(
                f'Full 360° search for [{self.targets[self.target_index]}]:'
            )

        delta = self._angle_diff(self.robot_yaw, self.last_yaw)
        self.total_rotated += abs(delta)
        self.last_yaw = self.robot_yaw

        det = self.latest_detection
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            self.get_logger().info(
                f'Target spotted! conf={det["confidence"]:.2f} '
                f'angle={det["angle_deg"]:+.1f}° → Aligning:'
            )
            self._stop()
            self.spin_start_yaw = None
            self.state = ALIGNING
            return

        # if self.total_rotated >= 2 * math.pi - 0.1:
        #     self.spin_start_yaw = None
        #     self.get_logger().warn(
        #         '[SEARCHING] 360° done, target not found → WRONG_ROOM'
        #     )
        #     self.zones_this_target += 1
        #     self.state = WRONG_ROOM
        #     return
        
        if self.total_rotated >= 2 * math.pi - 0.1:
            self.spin_start_yaw = None
            self.get_logger().warn(
                f'[SEARCHING] 360° done, target not found in [{self.current_zone}]'
                f' → moving to next zone'
            )
            self.unvisited_zones = [
                z for z in self.unvisited_zones
                if z != self.current_zone
            ]
            self._go_to_next_zone()
            return

        twist = Twist()
        twist.angular.z = self.rotate_speed
        self.cmd_pub.publish(twist)

    def _do_aligning(self):
        det = self.latest_detection
        if not det['detected'] or det['confidence'] < self.conf_thresh:
            self.align_miss_count += 1
            if self.align_miss_count >= self.ALIGN_MISS_LIMIT:
                self.get_logger().warn('[ALIGNING] Lost target → SEARCHING')
                self.align_miss_count = 0
                self.spin_start_yaw   = None
                self.state = SEARCHING
            else:
                self._stop()
            return

        self.align_miss_count = 0
        angle = det['angle_deg']

        if abs(angle) <= self.angle_tol:
            self.get_logger().info('[ALIGNING] Centered! → APPROACHING')
            self._stop()
            self.state = APPROACHING
            return

        w = max(-0.25, min(0.25, -0.015 * angle * 10.0))
        twist = Twist()
        twist.angular.z = w
        self.cmd_pub.publish(twist)

    def _do_approaching(self):
        if self.front_distance <= self.stop_dist:
            self.zones_this_target += 1
            self.get_logger().info(
                f'[APPROACHING] ✓ TARGET REACHED!\n'
                f'  Target : [{self.targets[self.target_index]}]\n'
                f'  Zone   : [{self.current_zone}]\n'
                f'  Zones  : {self.zones_this_target}'
            )
            self._stop()
            self.state = REACHED
            return

        det = self.latest_detection
        correction = 0.0
        if det['detected'] and det['confidence'] >= self.conf_thresh:
            correction = max(
                -0.3, min(0.3, -self.align_kp * det['angle_deg'] * 5.0))

        twist = Twist()
        twist.linear.x  = self.drive_speed
        twist.angular.z = correction
        self.cmd_pub.publish(twist)

        self.get_logger().info(
            f'Approaching target: {self.front_distance:.2f}m remaining',
            throttle_duration_sec=1.0
        )

    def _do_reached(self):
        self._stop()
        target_name = self.targets[self.target_index]
        self.total_zones_per_target.append(self.zones_this_target)

        self.get_logger().info(
            f'  [{target_name.upper()}] FOUND\n'
            f'  Rooms entered : {self.zones_this_target}\n'
            f'  Target        : {self.target_index + 1}/{len(self.targets)}\n'
        )

        self.target_index += 1

        if self.target_index >= len(self.targets):
            avg = sum(self.total_zones_per_target) / \
                  len(self.total_zones_per_target)
            self.get_logger().info(
                f'  MISSION COMPLETE - ALL TARGETS FOUND\n'
                f'  Mode             : {"SEMANTIC" if self.use_semantic_map else "BASELINE"}\n'
                f'  Rooms per target : {self.total_zones_per_target}\n'
                f'  Average rooms    : {avg:.1f}\n'
            )
            self.state = DONE
            return

        # Reset for next target
        self.unvisited_zones   = list(self.zones.keys())
        self.zones_this_target = 0
        self.spin_start_yaw    = None
        self.align_miss_count  = 0
        self.context_counts    = {}
        self._scan_ready       = False
        self._publish_target()
        self._go_to_next_zone()

    def _check_early_exit(self):
        """
        Compute current room scores and decide if evidence is
        already conclusive enough to exit early.

        Returns:
        (decision, best_room, expected_room)
        decision: 'wrong', 'correct', or None
        """
        room_scores = {
            'kitchen': 0.0, 'office': 0.0,
            'bathroom': 0.0, 'livingroom': 0.0
        }
        for cls_name, acc_conf in self.context_counts.items():
            if cls_name in ROOM_SCORES:
                for room, weight in ROOM_SCORES[cls_name].items():
                    room_scores[room] += weight * acc_conf

        target        = self.targets[self.target_index]
        expected_room = self.target_rooms.get(target, '')

        best_room  = max(room_scores, key=room_scores.get)
        best_score = room_scores[best_room]
        scores_sorted = sorted(room_scores.values(), reverse=True)
        margin = scores_sorted[0] - scores_sorted[1]

        expected_score = room_scores[expected_room]

        # Early CORRECT: expected room is clearly winning
        if (best_room == expected_room and
                best_score > self.early_exit_correct_score and
                margin > self.early_exit_correct_margin):
            return 'correct', best_room, expected_room

        # Early WRONG: a different room is clearly winning
        # AND the expected room has a negative or zero score
        if (best_room != expected_room and
                best_score > self.early_exit_wrong_score and
                margin > self.early_exit_wrong_margin and
                expected_score <= 0.0):
            return 'wrong', best_room, expected_room

        return None, best_room, expected_room  # inconclusive, keep scanning

    # ── Nav2 helpers ─────────────────────────────────────────────

    def _go_to_next_zone(self):
        if not self.unvisited_zones:
            self.get_logger().warn('All zones visited, resetting.')
            self.unvisited_zones = list(self.zones.keys())

        # Both modes visit in same fixed order
        # Semantic advantage is in CLASSIFYING — skipping wrong rooms fast
        self.current_zone = self.unvisited_zones[0]
        x, y = self.zones[self.current_zone]

        zone_num = len(self.zones) - len(self.unvisited_zones) + 1
        self.get_logger().info(
            f'Navigating to Room {zone_num}/{len(self.zones)}'
        )
        self._send_nav_goal(x, y)
        self.state = NAVIGATING

    def _send_nav_goal(self, x: float, y: float):
        """Send a NavigateToPose goal to Nav2."""
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp    = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.position.z = 0.0
        # Face into the room: north rooms face north, south rooms face south
        yaw = math.pi / 2 if y > 0 else -math.pi / 2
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
        result_future = handle.get_result_async()
        result_future.add_done_callback(self._goal_result_cb)

    def _goal_result_cb(self, future):
        status = future.result().status
        from action_msgs.msg import GoalStatus
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.nav_result = 'succeeded'
            self.nav_retry_count = 0  # Reset retry count on success
        elif status == GoalStatus.STATUS_CANCELED:
            # Expected cancellation when target spotted during navigation
            self.nav_result = 'canceled'
            self.nav_retry_count = 0  # Don't trigger retry
            self.get_logger().info('[NAV] Goal canceled (target spotted)')
        else:
            # STATUS_ABORTED or other failure — retry logic
            self.nav_retry_count += 1
            if self.nav_retry_count <= self.nav_max_retries:
                self.get_logger().warn(
                    f'[NAV] Navigation failed (attempt {self.nav_retry_count}/{self.nav_max_retries}). Retrying.'
                )
                self.nav_result = None
                self.nav_goal_active = False
                # Retry with same zone
                if self.current_zone:
                    x, y = self.zones[self.current_zone]
                    self._send_nav_goal(x, y)
            else:
                self.get_logger().error(
                    f'[NAV] Navigation failed after {self.nav_max_retries} attempts. Moving to next zone.'
                )
                self.nav_result = f'failed ({status})'
                self.nav_retry_count = 0

    # ── Helpers ──────────────────────────────────────────────────

    def _publish_target(self):
        if self.target_index < len(self.targets):
            msg      = String()
            msg.data = self.targets[self.target_index]
            self.target_pub.publish(msg)
            self.get_logger().info(
                f'MISSION {self.target_index + 1}/{len(self.targets)}: '
                f'Find the [{msg.data}]'
            )

    @staticmethod
    def _angle_diff(a, b):
        d = a - b
        while d >  math.pi: d -= 2 * math.pi
        while d < -math.pi: d += 2 * math.pi
        return d

    def _stop(self):
        self.cmd_pub.publish(Twist())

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