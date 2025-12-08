# import rclpy
# from rclpy.node import Node
# from std_msgs.msg import Float64MultiArray
# from sensor_msgs.msg import JointState
# from tf2_ros.buffer import Buffer
# from tf2_ros.transform_listener import TransformListener
# import numpy as np
# import tensorflow as tf
# import joblib
# import time
#
# # Load model and scalers
# model = tf.keras.models.load_model("/home/robot/models/reacher3_model.h5")
# scaler_X = joblib.load("/home/robot/models/reacher3_scaler_X.gz")
# scaler_Y = joblib.load("/home/robot/models/reacher3_scaler_Y.gz")
#
# x_dim = 2
# q_dim = 3
#
#
# class Controller(Node):
#     def __init__(self):
#         super().__init__("ml_control_node")
#
#         self.q = None
#         self.x = None
#
#         # Subscriber for joint states
#         self.joint_sub = self.create_subscription(
#             JointState,
#             "/joint_states",
#             self.joint_callback,
#             10
#         )
#
#         # TF listener to get end-effector position
#         self.tf_buffer = Buffer()
#         self.tf_listener = TransformListener(self.tf_buffer, self)
#
#         # Publisher to control joints
#         self.cmd_pub = self.create_publisher(
#             Float64MultiArray,
#             "/arm_position_controller/commands",
#             10
#         )
#
#     def joint_callback(self, msg):
#         self.q = list(msg.position[:3])
#
#     def read_x(self):
#         try:
#             t = self.tf_buffer.lookup_transform(
#                 "base_link",
#                 "tip_link",
#                 rclpy.time.Time()
#             )
#             self.x = np.array([
#                 t.transform.translation.x,
#                 t.transform.translation.y
#             ])
#         except:
#             self.x = None
#
#     def run_step(self, target):
#         self.read_x()
#
#         if self.x is None or self.q is None:
#             return
#
#         x = self.x
#         q = np.array(self.q)
#
#         # Compute dx
#         dt = target - x
#         dist = np.linalg.norm(dt)
#
#         if dist < 0.01:
#             print("Target reached")
#             return
#
#         dx = dt / dist  # normalize
#
#         inp = np.concatenate([x, q, dx]).reshape(1, -1)
#         inp_scaled = scaler_X.transform(inp)
#
#         dq_scaled = model.predict(inp_scaled)[0]
#         dq = scaler_Y.inverse_transform([dq_scaled])[0]
#
#         q_new = q + dq
#
#         msg = Float64MultiArray()
#         msg.data = q_new.tolist()
#         self.cmd_pub.publish(msg)
#
#
# def main():
#     rclpy.init()
#     node = Controller()
#
#     target = np.array([0.3, 0.3])
#
#     print("ML controller running...")
#     print("Target:", target)
#
#     while rclpy.ok():
#         node.run_step(target)
#         rclpy.spin_once(node, timeout_sec=0.05)
#         time.sleep(0.05)
#
#
# if __name__ == "__main__":
#     main()
