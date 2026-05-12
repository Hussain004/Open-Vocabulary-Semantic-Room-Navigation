import time
import math
import rclpy
import sys
import types

# Workaround for robomaster SDK trying to import media codecs on non-embedded systems
dummy = types.ModuleType("libmedia_codec")
dummy.H264Decoder = lambda: None
dummy.OpusDecoder = lambda: None
sys.modules["libmedia_codec"] = dummy

from robomaster import robot
from rclpy.node import Node
from geometry_msgs.msg import Twist

# --- Global Handlers exactly matching go2goal script ---
def sub_position_handler(position_info):
    pass

def sub_attitude_info_handler(attitude_info):
    pass

class CmdVelSubscriber(Node):
    def __init__(self):
        super().__init__('robomaster_cmd_vel_bridge')
        
        self.declare_parameter('max_linear_speed', 0.5)
        self.declare_parameter('max_angular_speed_deg', 90.0)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel_smoothed')
        
        self.max_linear = self.get_parameter('max_linear_speed').value
        self.max_angular = self.get_parameter('max_angular_speed_deg').value
        cmd_topic = self.get_parameter('cmd_vel_topic').value
        
        self.subscription = self.create_subscription(
            Twist,
            cmd_topic,
            self.cmd_vel_callback,
            10
        )
        
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.last_cmd_time = time.time()
        
    def cmd_vel_callback(self, msg):
        self.last_cmd_time = time.time()
        vx = msg.linear.x
        vy = msg.linear.y
        wz_rad = msg.angular.z

        self.vx = max(-self.max_linear, min(self.max_linear, vx))
        self.vy = max(-self.max_linear, min(self.max_linear, vy))

        wz_deg = math.degrees(wz_rad)
        self.wz = max(-self.max_angular, min(self.max_angular, wz_deg))


def main(args=None):
    rclpy.init(args=args)
    cmd_node = CmdVelSubscriber()

    cmd_node.get_logger().info('Initializing RoboMaster EP connection...')
    ep_robot = robot.Robot()
    
    try:
        ep_robot.initialize(conn_type="rndis")
        ep_chassis = ep_robot.chassis
        
        # Exactly matching go2goal subscriptions
        ep_chassis.sub_attitude(freq=10, callback=sub_attitude_info_handler)
        ep_chassis.sub_position(freq=10, callback=sub_position_handler)
        
        time.sleep(0.5)
        cmd_node.get_logger().info('RoboMaster EP connected and subscribed!')

        # Control Loop: Non-blocking standard velocity streaming
        count = 0
        cmd_node.get_logger().info('Entering manual control loop. Waiting for Nav2...')
        
        # Initialize watchdog time
        cmd_node.last_cmd_time = time.time()
        
        while rclpy.ok():
            # Spin to process incoming cmd_vel ROS messages
            rclpy.spin_once(cmd_node, timeout_sec=0.05)
            
            # Watchdog: Stop the robot if no Nav2 velocity commands arrive for 0.5s
            if time.time() - cmd_node.last_cmd_time > 0.5:
                cmd_node.vx = 0.0
                cmd_node.vy = 0.0
                cmd_node.wz = 0.0
            
            # Send NON-BLOCKING continuous drive command (Omit timeout)
            # Providing a timeout causes Action preemption and stalls the chassis motors.
            ep_chassis.drive_speed(x=cmd_node.vx, y=cmd_node.vy, z=-cmd_node.wz)
            
            # Log periodically if the robot is actually trying to move
            count += 1
            if count % 10 == 0 and (abs(cmd_node.vx) > 0.01 or abs(cmd_node.wz) > 0.01):
                cmd_node.get_logger().info(f'[Streaming] Sending drive_speed: x={cmd_node.vx:.3f}, z={cmd_node.wz:.3f}')
                
            # Maintain a steady ~20Hz loop rate
            time.sleep(0.05)

    except KeyboardInterrupt:
        cmd_node.get_logger().info('Bridge shutting down via KeyboardInterrupt...')
    except Exception as e:
        cmd_node.get_logger().error(f'Runtime Error: {e}')
    finally:
        try:
            cmd_node.get_logger().info('Sending stop command and unsubscribing...')
            ep_chassis.drive_speed(x=0, y=0, z=0, timeout=1.0)
            ep_chassis.unsub_attitude()
            ep_chassis.unsub_position()
            ep_robot.close()
        except:
            pass
        
        cmd_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

