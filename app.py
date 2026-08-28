import math
import random
import hashlib
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

st.set_page_config(
    page_title="Visual SLAM Multi-Object Tracking Rover",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

if st_autorefresh is not None:
    st_autorefresh(interval=700, key="live_demo_refresh")
else:
    st.markdown('<meta http-equiv="refresh" content="0.7">', unsafe_allow_html=True)

ROOM_W = 22.0
ROOM_H = 13.0
CAM_FOV = 1.15
CAM_RANGE = 9.0
PRED_STEPS = 6

PALETTE = [
    "#ff6b6b",
    "#ffd166",
    "#06d6a0",
    "#4dabf7",
    "#e599f7",
    "#ffa94d",
]

PACKAGE_STRUCTURE = """
ros2_ws/src/
└── slam_multi_tracker/
    ├── package.xml
    ├── setup.py
    ├── launch/
    │   └── demo_bringup.launch.py
    ├── msg/
    │   ├── WorldTrack.msg
    │   ├── WorldTrackArray.msg
    │   ├── PredictedTrack.msg
    │   └── PredictedTrackArray.msg
    ├── config/
    │   └── tracker_params.yaml
    └── slam_multi_tracker/
        ├── __init__.py
        ├── multi_object_tracker.py
        ├── trajectory_predictor.py
        └── marker_publisher.py
"""

MSG_DEFS = """
# WorldTrack.msg
std_msgs/Header header
uint32 id
float64 world_x
float64 world_y
float64 world_z
string class_name
float64 velocity
string embedding_hash
builtin_interfaces/Time last_seen

# WorldTrackArray.msg
std_msgs/Header header
slam_multi_tracker/WorldTrack[] tracks

# PredictedTrack.msg
uint32 id
geometry_msgs/Point[] path

# PredictedTrackArray.msg
std_msgs/Header header
slam_multi_tracker/PredictedTrack[] predictions
"""

TRACKER_CODE = """
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
import tf2_ros
from cv_bridge import CvBridge

from slam_multi_tracker.msg import WorldTrack, WorldTrackArray

# Replace these pseudo-imports with your actual YOLOv9 TensorRT + DeepSORT wrappers.
from yolo_tensorrt import YoloV9TensorRT
from deepsort_osnet import DeepSortOSNet


class MultiObjectTracker(Node):
    def __init__(self):
        super().__init__("multi_object_tracker")

        self.declare_parameter("engine_path", "/opt/models/yolov9.trt")
        self.declare_parameter("conf_thres", 0.35)
        self.declare_parameter("camera_frame", "camera_link")
        self.declare_parameter("world_frame", "map")
        self.declare_parameter("depth_min", 0.35)
        self.declare_parameter("depth_max", 8.0)

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.rgb = None
        self.depth = None
        self.info = None

        self.detector = YoloV9TensorRT(
            self.get_parameter("engine_path").value,
            conf_thres=self.get_parameter("conf_thres").value,
        )
        self.tracker = DeepSortOSNet()

        self.pub = self.create_publisher(WorldTrackArray, "/world_tracks", 10)

        self.create_subscription(Image, "/camera/color/image_raw", self.rgb_cb, 10)
        self.create_subscription(Image, "/camera/depth/image_raw", self.depth_cb, 10)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.info_cb, 10)

    def rgb_cb(self, msg):
        self.rgb = msg
        self.process()

    def depth_cb(self, msg):
        self.depth = msg
        self.process()

    def info_cb(self, msg):
        self.info = msg

    def process(self):
        if self.rgb is None or self.depth is None or self.info is None:
            return

        rgb_img = self.bridge.imgmsg_to_cv2(self.rgb, desired_encoding="bgr8")
        depth_img = self.bridge.imgmsg_to_cv2(self.depth, desired_encoding="passthrough")

        detections = self.detector.infer(rgb_img)
        tracks = self.tracker.update(detections, rgb_img)

        out = WorldTrackArray()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.get_parameter("world_frame").value

        for trk in tracks:
            u, v = trk.center
            depth_value = self.sample_depth(depth_img, int(u), int(v))

            if not self.valid_depth(depth_value):
                continue

            cam_pt = PointStamped()
            cam_pt.header = self.rgb.header
            cam_pt.header.frame_id = self.get_parameter("camera_frame").value
            cam_pt.point.x, cam_pt.point.y, cam_pt.point.z = self.depth_to_point(
                int(u), int(v), float(depth_value), self.info
            )

            try:
                world_pt = self.tf_buffer.transform(
                    cam_pt,
                    self.get_parameter("world_frame").value,
                    timeout=rclpy.duration.Duration(seconds=0.1),
                )
            except Exception:
                continue

            msg = WorldTrack()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.get_parameter("world_frame").value
            msg.id = int(trk.id)
            msg.world_x = float(world_pt.point.x)
            msg.world_y = float(world_pt.point.y)
            msg.world_z = float(world_pt.point.z)
            msg.class_name = str(trk.class_name)
            msg.velocity = float(trk.velocity)
            msg.embedding_hash = str(trk.embedding_hash)
            msg.last_seen = self.get_clock().now().to_msg()
            out.tracks.append(msg)

        self.pub.publish(out)

    def sample_depth(self, depth_img, u, v):
        h, w = depth_img.shape[:2]
        u = max(0, min(w - 1, u))
        v = max(0, min(h - 1, v))
        return depth_img[v, u]

    def valid_depth(self, depth_value):
        if depth_value is None:
            return False
        depth_value = float(depth_value)
        if np.isnan(depth_value) or depth_value <= 0.0:
            return False
        return (
            self.get_parameter("depth_min").value
            <= depth_value
            <= self.get_parameter("depth_max").value
        )

    def depth_to_point(self, u, v, depth_value, info):
        fx = info.k[0]
        fy = info.k[4]
        cx = info.k[2]
        cy = info.k[5]
        z = depth_value
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        return x, y, z


def main():
    rclpy.init()
    node = MultiObjectTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
"""

PREDICTOR_CODE = """
from collections import defaultdict, deque

import rclpy
from rclpy.node import Node

from slam_multi_tracker.msg import WorldTrackArray, PredictedTrack, PredictedTrackArray
from geometry_msgs.msg import Point


class TrajectoryPredictor(Node):
    def __init__(self):
        super().__init__("trajectory_predictor")

        self.declare_parameter("predictor", "kalman")  # kalman or lstm
        self.declare_parameter("horizon_s", 3.0)
        self.declare_parameter("history_len", 60)

        self.predictor = self.get_parameter("predictor").value
        self.horizon = float(self.get_parameter("horizon_s").value)
        self.history = defaultdict(lambda: deque(maxlen=self.get_parameter("history_len").value))

        self.pub = self.create_publisher(PredictedTrackArray, "/predicted_tracks", 10)
        self.sub = self.create_subscription(WorldTrackArray, "/world_tracks", self.cb, 10)

    def cb(self, msg):
        out = PredictedTrackArray()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = msg.header.frame_id

        for track in msg.tracks:
            stamp_sec = float(track.header.stamp.sec) + float(track.header.stamp.nanosec) * 1e-9
            self.history[track.id].append((stamp_sec, track.world_x, track.world_y, track.world_z))

            pred = PredictedTrack()
            pred.id = track.id

            if self.predictor == "lstm":
                points = self.predict_lstm(track)
            else:
                points = self.predict_cv(track)

            pred.path = points
            out.predictions.append(pred)

        self.pub.publish(out)

    def predict_cv(self, track):
        pts = []
        dt = self.horizon / 6.0

        for i in range(1, 7):
            p = Point()
            p.x = float(track.world_x + track.velocity * dt * float(i))
            p.y = float(track.world_y)
            p.z = float(track.world_z)
            pts.append(p)

        return pts

    def predict_lstm(self, track):
        # Replace this with your trained LSTM inference path.
        # This reference implementation uses a simple accelerated model as a placeholder.
        pts = []
        dt = self.horizon / 6.0

        for i in range(1, 7):
            p = Point()
            p.x = float(track.world_x + track.velocity * dt * float(i))
            p.y = float(track.world_y + 0.02 * float(i))
            p.z = float(track.world_z)
            pts.append(p)

        return pts


def main():
    rclpy.init()
    node = TrajectoryPredictor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
"""

MARKER_CODE = """
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

from slam_multi_tracker.msg import WorldTrackArray, PredictedTrackArray


class MarkerPublisher(Node):
    def __init__(self):
        super().__init__("marker_publisher")

        self.world_tracks = None
        self.predictions = None

        self.pub = self.create_publisher(MarkerArray, "/world_tracks_markers", 10)

        self.create_subscription(WorldTrackArray, "/world_tracks", self.world_cb, 10)
        self.create_subscription(PredictedTrackArray, "/predicted_tracks", self.pred_cb, 10)

    def world_cb(self, msg):
        self.world_tracks = msg
        self.publish_markers()

    def pred_cb(self, msg):
        self.predictions = msg
        self.publish_markers()

    def publish_markers(self):
        if self.world_tracks is None:
            return

        markers = MarkerArray()
        now = self.get_clock().now().to_msg()

        for track in self.world_tracks.tracks:
            sphere = Marker()
            sphere.header.frame_id = self.world_tracks.header.frame_id
            sphere.header.stamp = now
            sphere.ns = "world_tracks"
            sphere.id = int(track.id)
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = track.world_x
            sphere.pose.position.y = track.world_y
            sphere.pose.position.z = track.world_z
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = 0.35
            sphere.scale.y = 0.35
            sphere.scale.z = 0.35
            sphere.color.a = 0.95
            sphere.color.r = 0.2
            sphere.color.g = 0.8
            sphere.color.b = 0.2
            markers.markers.append(sphere)

        if self.predictions is not None:
            for pred in self.predictions.predictions:
                line = Marker()
                line.header.frame_id = self.predictions.header.frame_id
                line.header.stamp = now
                line.ns = "predicted_tracks"
                line.id = int(pred.id) + 10000
                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD
                line.scale.x = 0.03
                line.color.a = 0.9
                line.color.r = 1.0
                line.color.g = 0.8
                line.color.b = 0.0

                for p in pred.path:
                    line.points.append(p)

                markers.markers.append(line)

        self.pub.publish(markers)


def main():
    rclpy.init()
    node = MarkerPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
"""

LAUNCH_CODE = """
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    predictor = LaunchConfiguration("predictor")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "predictor",
                default_value="kalman",
                description="Choose predictor: kalman or lstm",
            ),
            Node(
                package="slam_multi_tracker",
                executable="multi_object_tracker",
                name="multi_object_tracker",
                output="screen",
            ),
            Node(
                package="slam_multi_tracker",
                executable="trajectory_predictor",
                name="trajectory_predictor",
                parameters=[{"predictor": predictor}],
                output="screen",
            ),
            Node(
                package="slam_multi_tracker",
                executable="marker_publisher",
                name="marker_publisher",
                output="screen",
            ),
        ]
    )
"""

TENSORRT_GUIDE = """
# Convert YOLOv9 .pt to TensorRT on Jetson

# 1) Export YOLOv9 .pt to ONNX.
#    Use the export script from your YOLOv9 repository.
python export.py --weights yolov9.pt --img 640 --batch 1 --include onnx

# 2) Build the TensorRT engine.
#    FP16 is usually the best real-time choice on Jetson.
trtexec \\
  --onnx=yolov9.onnx \\
  --saveEngine=yolov9.engine \\
  --fp16 \\
  --workspace=4096 \\
  --verbose

# 3) Optional: validate the engine with a test image or video.
python detect_tensorrt.py --engine yolov9.engine --source test.mp4

# Notes:
# - Build the engine on the same Jetson device and TensorRT version that will run it.
# - Use dynamic shapes only if your inference pipeline changes input resolution.
# - For ZED 2i / RealSense D435i, keep RGB and depth aligned before projection.
"""

DEMO_SCRIPT = """
DEMO SCRIPT - Visual SLAM Multi-Object Tracking Rover
--------------------------------------------------------

1. This rover builds a live map of the room while tracking every moving object
   inside that map, not just inside the camera frame.

   $ ros2 launch slam_tracker demo_bringup.launch.py

2. Drive/push the rover slowly around the room.
   -> Show RViz2: That is the live SLAM map forming in real time.

3. Have 2-3 people walk around in view.
   -> Each person gets a colored marker and a trailing line showing exactly
      where they have walked on the map - not just on screen.

4. Have one person leave the camera's view and re-enter from another side.
   -> Watch: same ID (#3) is re-assigned when they reappear, thanks to the
      Re-ID embedding, instead of becoming a brand-new track.

5. Point at the dashed prediction line ahead of a moving person.
   -> This dashed line is the model's 3-second-ahead forecast - useful for
      collision avoidance and proactive path planning.

6. Close with:
   Because tracking happens in the SLAM world frame, this same pipeline scales
   to warehouse robots, delivery bots, or multi-floor security patrols where
   "where has this object been" matters as much as "where is it now".
"""


def embed_hash(class_name, object_id):
    return hashlib.sha256(f"{class_name}-{object_id}".encode()).hexdigest()[:14]


def norm_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a, b):
    return norm_angle(a - b)


def angle_diff_vec(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def angle_lerp(a, b, alpha):
    return a + angle_diff(b, a) * alpha


def random_target(rng):
    return (
        float(rng.uniform(1.5, ROOM_W - 1.5)),
        float(rng.uniform(1.5, ROOM_H - 1.5)),
    )


def make_map_points(np_rng):
    xs = []
    ys = []

    step = 0.35

    for x in np.arange(0.0, ROOM_W + step, step):
        xs.extend([x, x])
        ys.extend([0.0, ROOM_H])

    for y in np.arange(0.0, ROOM_H + step, step):
        xs.extend([0.0, ROOM_W])
        ys.extend([y, y])

    obstacles = [
        (5.5, 4.0, 1.2),
        (13.5, 8.5, 1.4),
        (9.5, 10.5, 1.0),
        (17.5, 3.5, 0.9),
    ]

    for cx, cy, r in obstacles:
        n = int(70.0 * r)
        theta = np_rng.uniform(0.0, 2.0 * np.pi, n)
        rr = r + np_rng.normal(0.0, 0.05, n)
        xs.extend((cx + rr * np.cos(theta)).tolist())
        ys.extend((cy + rr * np.sin(theta)).tolist())

    n_features = 260
    xs.extend(np_rng.uniform(1.0, ROOM_W - 1.0, n_features).tolist())
    ys.extend(np_rng.uniform(1.0, ROOM_H - 1.0, n_features).tolist())

    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def new_sim():
    rng = random.Random(28)
    np_rng = np.random.default_rng(28)

    map_x, map_y = make_map_points(np_rng)
    discovered = np.zeros(map_x.shape, dtype=bool)

    rover = dict(
        x=2.0,
        y=2.0,
        yaw=0.35,
        path_x=deque(maxlen=600),
        path_y=deque(maxlen=600),
    )

    dx = map_x - rover["x"]
    dy = map_y - rover["y"]
    discovered[(dx * dx + dy * dy) < 2.0] = True

    rover["path_x"].append(rover["x"])
    rover["path_y"].append(rover["y"])

    waypoints = [
        (2.0, 2.0),
        (19.0, 2.0),
        (19.0, 11.0),
        (3.0, 11.0),
        (3.0, 6.0),
        (11.0, 6.0),
        (16.0, 9.0),
        (7.0, 10.0),
    ]

    specs = [
        (1, "person", (7.0, 3.0), 1.05, 0.9, 1.7),
        (2, "person", (14.0, 9.0), 0.95, 0.9, 1.7),
        (3, "person", (18.0, 3.5), 1.18, 0.9, 1.7),
        (4, "cart", (5.0, 9.5), 0.55, 0.45, 1.0),
    ]

    objects = []

    for oid, cls, pos, speed, z, height in specs:
        x, y = pos
        target = random_target(rng)
        obj = dict(
            id=oid,
            class_name=cls,
            x=float(x),
            y=float(y),
            z=float(z),
            height=float(height),
            speed=float(speed),
            target=target,
            vx=0.0,
            vy=0.0,
            vx_est=0.0,
            vy_est=0.0,
            visible=True,
            was_detected=False,
            occluded=False,
            occl_timer=float(rng.uniform(8.0, 18.0)),
            last_seen=0.0,
            lost_announced=False,
            embedding_hash=embed_hash(cls, oid),
            history=deque([(0.0, float(x), float(y))], maxlen=300),
            pred=[],
        )
        objects.append(obj)

    events = deque(maxlen=18)
    events.appendleft("🚀 Demo started: SLAM mapping + multi-object tracking simulation is live.")

    return dict(
        t=0.0,
        rng=rng,
        rover=rover,
        waypoints=waypoints,
        wp_idx=1,
        objects=objects,
        map_x=map_x,
        map_y=map_y,
        discovered=discovered,
        map_count=int(discovered.sum()),
        detections=[],
        events=events,
        predictor="Constant-velocity Kalman",
    )


def project_to_camera(obj, rover):
    dx = obj["x"] - rover["x"]
    dy = obj["y"] - rover["y"]

    c = math.cos(rover["yaw"])
    s = math.sin(rover["yaw"])

    x_cam = dx * c + dy * s
    y_cam = -dx * s + dy * c

    if x_cam < 0.25:
        return None

    fx = 620.0
    cx = 640.0
    cy = 360.0
    cam_z = 0.55

    u = cx + fx * y_cam / x_cam
    v = cy - fx * (obj["z"] - cam_z) / x_cam

    h_px = fx * obj["height"] / x_cam
    w_px = h_px * 0.42

    if u < -120.0 or u > 1400.0 or v < -120.0 or v > 840.0:
        return None

    return dict(
        id=obj["id"],
        class_name=obj["class_name"],
        u=float(u),
        v=float(v),
        w=float(w_px),
        h=float(h_px),
        dist=float(x_cam),
        color=PALETTE[(obj["id"] - 1) % len(PALETTE)],
    )


def predict_track(obj, horizon, predictor, now):
    hist = list(obj["history"])

    if len(hist) < 2:
        return []

    last_t, last_x, last_y = hist[-1]
    future = []

    vx = obj.get("vx_est", 0.0)
    vy = obj.get("vy_est", 0.0)

    if predictor.startswith("Constant"):
        for i in range(1, PRED_STEPS + 1):
            dt_f = horizon * float(i) / float(PRED_STEPS)
            future.append(
                (
                    last_t + dt_f,
                    last_x + vx * dt_f,
                    last_y + vy * dt_f,
                    obj["z"],
                )
            )
    else:
        ax = 0.0
        ay = 0.0

        if len(hist) >= 3:
            t0, x0, y0 = hist[-3]
            t1, x1, y1 = hist[-2]
            t2, x2, y2 = hist[-1]

            dt1 = max(1e-3, t1 - t0)
            dt2 = max(1e-3, t2 - t1)

            vx1 = (x1 - x0) / dt1
            vy1 = (y1 - y0) / dt1
            vx2 = (x2 - x1) / dt2
            vy2 = (y2 - y1) / dt2

            avg_dt = max(1e-3, (dt1 + dt2) * 0.5)

            ax = (vx2 - vx1) / avg_dt
            ay = (vy2 - vy1) / avg_dt

            ax = float(np.clip(ax, -1.35, 1.35))
            ay = float(np.clip(ay, -1.35, 1.35))

            ax += 0.12 * math.sin(now * 1.3 + float(obj["id"]))
            ay += 0.12 * math.cos(now * 1.1 + float(obj["id"]))

        for i in range(1, PRED_STEPS + 1):
            dt_f = horizon * float(i) / float(PRED_STEPS)
            x = last_x + vx * dt_f + 0.5 * ax * dt_f * dt_f
            y = last_y + vy * dt_f + 0.5 * ay * dt_f * dt_f
            future.append((last_t + dt_f, x, y, obj["z"]))

    clamped = []
    for ft, fx, fy, fz in future:
        fx = float(np.clip(fx, 0.3, ROOM_W - 0.3))
        fy = float(np.clip(fy, 0.3, ROOM_H - 0.3))
        clamped.append((ft, fx, fy, fz))

    return clamped


def update_sim(sim, dt, predictor, horizon):
    sim["predictor"] = predictor
    sim["t"] += dt
    t = sim["t"]
    rng = sim["rng"]
    rover = sim["rover"]

    wps = sim["waypoints"]
    wp = wps[sim["wp_idx"]]

    dx = wp[0] - rover["x"]
    dy = wp[1] - rover["y"]
    dist = math.hypot(dx, dy)

    if dist < 0.4:
        sim["wp_idx"] = (sim["wp_idx"] + 1) % len(wps)
    else:
        target_yaw = math.atan2(dy, dx)
        rover["yaw"] = angle_lerp(rover["yaw"], target_yaw, min(1.0, dt * 3.0))

        rover_speed = 0.9
        rover["x"] += math.cos(rover["yaw"]) * rover_speed * dt
        rover["y"] += math.sin(rover["yaw"]) * rover_speed * dt

        rover["x"] = float(np.clip(rover["x"], 0.5, ROOM_W - 0.5))
        rover["y"] = float(np.clip(rover["y"], 0.5, ROOM_H - 0.5))

    rover["path_x"].append(rover["x"])
    rover["path_y"].append(rover["y"])

    mx = sim["map_x"]
    my = sim["map_y"]

    dx = mx - rover["x"]
    dy = my - rover["y"]
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    in_fov = np.abs(angle_diff_vec(rover["yaw"], ang)) < 1.25
    near_fov = (dist < 5.2) & in_fov
    near_any = dist < 1.7

    new_pts = (~sim["discovered"]) & (near_fov | near_any)

    if np.any(new_pts):
        sim["discovered"][new_pts] = True
        sim["map_count"] += int(np.sum(new_pts))

    sim["detections"] = []

    for obj in sim["objects"]:
        tx, ty = obj["target"]
        dx = tx - obj["x"]
        dy = ty - obj["y"]
        dist = math.hypot(dx, dy)

        if dist < 0.7:
            obj["target"] = random_target(rng)
        else:
            desired_vx = dx / max(1e-3, dist) * obj["speed"]
            desired_vy = dy / max(1e-3, dist) * obj["speed"]

            desired_vx += rng.uniform(-0.12, 0.12)
            desired_vy += rng.uniform(-0.12, 0.12)

            alpha = min(1.0, dt * 2.0)

            obj["vx"] = (1.0 - alpha) * obj.get("vx", 0.0) + alpha * desired_vx
            obj["vy"] = (1.0 - alpha) * obj.get("vy", 0.0) + alpha * desired_vy

            obj["x"] += obj["vx"] * dt
            obj["y"] += obj["vy"] * dt

        if not (0.8 < obj["x"] < ROOM_W - 0.8) or not (0.8 < obj["y"] < ROOM_H - 0.8):
            obj["x"] = float(np.clip(obj["x"], 0.8, ROOM_W - 0.8))
            obj["y"] = float(np.clip(obj["y"], 0.8, ROOM_H - 0.8))
            obj["target"] = random_target(rng)

        if obj["id"] == 3:
            cycle = t % 34.0
            obj["occluded"] = 20.0 < cycle < 27.5
        else:
            obj["occl_timer"] -= dt
            if obj["occl_timer"] <= 0.0:
                obj["occluded"] = not obj["occluded"]
                obj["occl_timer"] = (
                    rng.uniform(0.7, 1.8) if obj["occluded"] else rng.uniform(9.0, 22.0)
                )

        rdx = obj["x"] - rover["x"]
        rdy = obj["y"] - rover["y"]
        range_obj = math.hypot(rdx, rdy)
        bearing = math.atan2(rdy, rdx)

        in_view = range_obj < CAM_RANGE and abs(angle_diff(rover["yaw"], bearing)) < CAM_FOV
        detected = in_view and not obj["occluded"]

        if detected:
            if (
                not obj["was_detected"]
                and obj["last_seen"] > 0.0
                and (t - obj["last_seen"] > 2.0)
            ):
                sim["events"].appendleft(
                    f"✅ Re-identified {obj['class_name']} #{obj['id']} via OSNet-AIN Re-ID "
                    f"(embedding {obj['embedding_hash'][:8]}…)"
                )
            elif not obj["was_detected"] and obj["last_seen"] <= 0.0:
                sim["events"].appendleft(
                    f"🆕 New track {obj['class_name']} #{obj['id']} initialized in world frame"
                )

            if len(obj["history"]) > 0:
                pt, px, py = obj["history"][-1]
                dt_meas = max(0.05, t - pt)

                meas_vx = (obj["x"] - px) / dt_meas
                meas_vy = (obj["y"] - py) / dt_meas

                alpha_v = 0.42
                obj["vx_est"] = (1.0 - alpha_v) * obj["vx_est"] + alpha_v * meas_vx
                obj["vy_est"] = (1.0 - alpha_v) * obj["vy_est"] + alpha_v * meas_vy

            obj["last_seen"] = t
            obj["history"].append((t, obj["x"], obj["y"]))
            obj["lost_announced"] = False

            det = project_to_camera(obj, rover)
            if det is not None:
                sim["detections"].append(det)

        else:
            if obj["was_detected"] and not obj["lost_announced"]:
                sim["events"].appendleft(
                    f"🚪 {obj['class_name']} #{obj['id']} left camera view / occluded"
                )
                obj["lost_announced"] = True

            age = t - obj["last_seen"]
            if age > 2.0:
                decay = max(0.0, 1.0 - 0.06 * dt)
                obj["vx_est"] *= decay
                obj["vy_est"] *= decay

        obj["was_detected"] = detected
        obj["visible"] = detected
        obj["pred"] = predict_track(obj, horizon, predictor, t)


def build_records(sim):
    rows = []

    for obj in sim["objects"]:
        if len(obj["history"]) == 0:
            continue

        last_t, x, y = obj["history"][-1]
        velocity = math.hypot(obj["vx_est"], obj["vy_est"])
        age = sim["t"] - last_t

        if age < 1.2:
            status = "active"
        elif age < 5.0:
            status = "coasting"
        else:
            status = "lost"

        rows.append(
            {
                "id": obj["id"],
                "world_x": round(float(x), 2),
                "world_y": round(float(y), 2),
                "world_z": round(float(obj["z"]), 2),
                "class": obj["class_name"],
                "velocity_m_s": round(float(velocity), 2),
                "embedding_hash": obj["embedding_hash"],
                "last_seen_s": round(float(last_t), 2),
                "age_s": round(float(age), 2),
                "status": status,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "id",
                "world_x",
                "world_y",
                "world_z",
                "class",
                "velocity_m_s",
                "embedding_hash",
                "last_seen_s",
                "age_s",
                "status",
            ]
        )

    return pd.DataFrame(rows)


def make_map_figure(sim, show_trails, show_predictions, show_labels, show_truth, follow):
    fig = go.Figure()

    discovered = sim["discovered"]

    fig.add_trace(
        go.Scattergl(
            x=sim["map_x"][discovered],
            y=sim["map_y"][discovered],
            mode="markers",
            marker=dict(size=3, color="rgba(100,170,255,0.35)"),
            name="SLAM point cloud",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=list(sim["rover"]["path_x"]),
            y=list(sim["rover"]["path_y"]),
            mode="lines",
            line=dict(color="rgba(0,255,255,0.55)", width=2),
            name="Rover path",
        )
    )

    for obj in sim["objects"]:
        color = PALETTE[(obj["id"] - 1) % len(PALETTE)]
        hist = list(obj["history"])

        if show_trails and len(hist) > 1:
            xs = [p[1] for p in hist]
            ys = [p[2] for p in hist]

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=color, width=3),
                    opacity=0.8,
                    legendgroup=f"track_{obj['id']}",
                    showlegend=False,
                    name=f"Track {obj['id']} trail",
                )
            )

        if hist:
            last = hist[-1]
            age = sim["t"] - last[0]

            if age < 8.0:
                fig.add_trace(
                    go.Scatter(
                        x=[last[1]],
                        y=[last[2]],
                        mode="markers+text" if show_labels else "markers",
                        marker=dict(
                            size=13,
                            color=color,
                            line=dict(width=2, color="white"),
                        ),
                        text=[f"#{obj['id']} {obj['class_name']}"] if show_labels else None,
                        textposition="top center",
                        legendgroup=f"track_{obj['id']}",
                        showlegend=True,
                        name=f"#{obj['id']} {obj['class_name']}",
                    )
                )

        if show_predictions and obj["pred"]:
            px = [p[1] for p in obj["pred"]]
            py = [p[2] for p in obj["pred"]]

            if hist:
                px = [hist[-1][1]] + px
                py = [hist[-1][2]] + py

            fig.add_trace(
                go.Scatter(
                    x=px,
                    y=py,
                    mode="lines",
                    line=dict(color=color, width=2, dash="dash"),
                    legendgroup=f"track_{obj['id']}",
                    showlegend=False,
                    name=f"Prediction {obj['id']}",
                )
            )

        if show_truth:
            fig.add_trace(
                go.Scatter(
                    x=[obj["x"]],
                    y=[obj["y"]],
                    mode="markers",
                    marker=dict(size=8, symbol="x", color=color),
                    opacity=0.5,
                    legendgroup=f"track_{obj['id']}",
                    showlegend=False,
                    name=f"Ground truth {obj['id']}",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=[sim["rover"]["x"]],
            y=[sim["rover"]["y"]],
            mode="markers",
            marker=dict(
                size=14,
                symbol="triangle-up",
                color="white",
                line=dict(color="cyan", width=2),
            ),
            name="Rover",
        )
    )

    rover = sim["rover"]

    if follow:
        half = 7.5
        xrange = [rover["x"] - half, rover["x"] + half]
        yrange = [rover["y"] - half, rover["y"] + half]
    else:
        xrange = [-0.5, ROOM_W + 0.5]
        yrange = [-0.5, ROOM_H + 0.5]

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f14",
        plot_bgcolor="#0b0f14",
        xaxis=dict(range=xrange, title="x (m)", gridcolor="rgba(120,140,160,0.12)"),
        yaxis=dict(
            range=yrange,
            title="y (m)",
            scaleanchor="x",
            scaleratio=1,
            gridcolor="rgba(120,140,160,0.12)",
        ),
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0.25)",
        ),
        height=560,
        title="Live SLAM world map with tracked objects",
    )

    return fig


def make_camera_figure(sim):
    fig = go.Figure()

    fig.add_shape(
        type="rect",
        x0=0,
        y0=0,
        x1=1280,
        y1=720,
        fillcolor="#05070a",
        line=dict(width=0),
    )

    for det in sim["detections"]:
        x0 = det["u"] - det["w"] / 2.0
        y0 = det["v"] - det["h"] / 2.0
        x1 = det["u"] + det["w"] / 2.0
        y1 = det["v"] + det["h"] / 2.0

        fig.add_shape(
            type="rect",
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            line=dict(color=det["color"], width=2.5),
            fillcolor="rgba(0,0,0,0)",
        )

        fig.add_annotation(
            x=x0,
            y=y0 - 8,
            text=f"#{det['id']} {det['class_name']} {det['dist']:.1f}m",
            showarrow=False,
            font=dict(size=11, color=det["color"]),
            xanchor="left",
            yanchor="bottom",
        )

        fig.add_trace(
            go.Scatter(
                x=[det["u"]],
                y=[det["v"]],
                mode="markers",
                marker=dict(size=4, color=det["color"]),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    if not sim["detections"]:
        fig.add_annotation(
            x=640,
            y=360,
            text="No detections in current stereo FOV",
            showarrow=False,
            font=dict(size=18, color="#8899aa"),
        )

    fig.add_annotation(
        x=12,
        y=16,
        text=f"t={sim['t']:.1f}s  predictor={sim.get('predictor', 'Constant-velocity Kalman')}",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(color="#67e8f9", size=12),
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis=dict(range=[0, 1280], visible=False),
        yaxis=dict(range=[720, 0], visible=False),
        height=460,
        margin=dict(l=0, r=0, t=35, b=0),
        title="Live stereo RGB detection (simulated)",
        paper_bgcolor="#0b0f14",
        plot_bgcolor="#05070a",
    )

    return fig


def render_plotly(fig, key):
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key=key,
    )


if "running" not in st.session_state:
    st.session_state.running = True

if "sim" not in st.session_state:
    st.session_state.sim = new_sim()

sim = st.session_state.sim

with st.sidebar:
    st.header("Controls")

    c1, c2 = st.columns(2)

    if c1.button(
        "Pause" if st.session_state.running else "Resume",
        use_container_width=True,
        key="toggle_running_btn",
    ):
        st.session_state.running = not st.session_state.running
        st.rerun()

    if c2.button(
        "Reset simulation",
        use_container_width=True,
        key="reset_simulation_btn",
    ):
        st.session_state.sim = new_sim()
        st.session_state.running = True
        st.rerun()

    speed = st.slider(
        "Simulation speed",
        0.25,
        2.0,
        1.0,
        0.05,
        key="simulation_speed_slider",
    )

    predictor = st.selectbox(
        "Prediction model",
        options=["Constant-velocity Kalman", "Small LSTM"],
        help="Equivalent to a ROS 2 launch argument: predictor:=kalman or predictor:=lstm",
        key="prediction_model_select",
    )

    horizon = st.slider(
        "Prediction horizon (s)",
        1.0,
        5.0,
        3.0,
        0.5,
        key="prediction_horizon_slider",
    )

    st.subheader("Visualization")

    show_trails = st.checkbox("Show trails", value=True, key="show_trails_checkbox")
    show_predictions = st.checkbox("Show prediction lines", value=True, key="show_predictions_checkbox")
    show_labels = st.checkbox("Show labels", value=True, key="show_labels_checkbox")
    show_truth = st.checkbox("Show ground truth", value=False, key="show_truth_checkbox")
    follow = st.checkbox("Follow rover", value=False, key="follow_rover_checkbox")

    st.caption("No API key required. Realistic synthetic demo data starts automatically.")

if st.session_state.running:
    update_sim(sim, dt=0.52 * speed, predictor=predictor, horizon=horizon)

records = build_records(sim)
active_tracks = len([o for o in sim["objects"] if sim["t"] - o["last_seen"] < 2.0])

st.title("🤖 Visual SLAM Multi-Object Tracking Rover")
st.caption(
    "Live demo: SLAM map formation, world-frame multi-object tracking, Re-ID persistence, "
    "and 3-second trajectory prediction. The demo starts automatically and updates in real time."
)

m1, m2, m3, m4, m5, m6 = st.columns(6)

m1.metric("Status", "Running" if st.session_state.running else "Paused")
m2.metric("Sim time", f"{sim['t']:.1f} s")
m3.metric("Active tracks", active_tracks)
m4.metric("SLAM points", f"{sim['map_count']:,}")
m5.metric("Predictor", predictor)
m6.metric("Horizon", f"{horizon:.1f} s")

tab_live, tab_tracks, tab_camera, tab_ros, tab_demo = st.tabs(
    ["Live Demo", "World Tracks", "Camera View", "ROS 2 Blueprint", "Demo Script"]
)

with tab_live:
    st.subheader("Live demo video feed and SLAM world map")

    col_map, col_cam = st.columns([3, 2])

    with col_map:
        render_plotly(
            make_map_figure(
                sim,
                show_trails=show_trails,
                show_predictions=show_predictions,
                show_labels=show_labels,
                show_truth=show_truth,
                follow=follow,
            ),
            key="live_map_chart",
        )

    with col_cam:
        render_plotly(
            make_camera_figure(sim),
            key="live_camera_chart",
        )

    col_table, col_events = st.columns([2, 1])

    with col_table:
        st.subheader("/world_tracks")
        st.dataframe(
            records,
            use_container_width=True,
            key="live_world_tracks_table",
        )

        with st.expander("Raw /world_tracks JSON sample"):
            st.json(records.to_dict(orient="records"))

    with col_events:
        st.subheader("Tracker events")

        for event in sim["events"]:
            st.caption(event)

with tab_tracks:
    st.subheader("/world_tracks topic")
    st.write(
        "Each track is published in the SLAM world frame with ID, world position, class, "
        "velocity, Re-ID embedding hash, and last seen timestamp."
    )

    st.dataframe(
        records,
        use_container_width=True,
        key="world_tracks_table",
    )

    st.subheader("Track detail")

    if not records.empty:
        selected_id = st.selectbox(
            "Select track ID",
            records["id"].tolist(),
            key="track_detail_select",
        )

        row = records[records["id"] == selected_id].iloc[0].to_dict()
        st.json(row)
    else:
        st.info("No tracks yet.")

with tab_camera:
    st.subheader("Simulated ZED 2i / RealSense D435i RGB stream")

    render_plotly(
        make_camera_figure(sim),
        key="camera_tab_chart",
    )

    if sim["detections"]:
        det_df = pd.DataFrame(sim["detections"])
        det_df = det_df[["id", "class_name", "u", "v", "w", "h", "dist"]]

        st.dataframe(
            det_df,
            use_container_width=True,
            key="camera_detection_table",
        )
    else:
        st.info("No current detections in camera FOV.")

with tab_ros:
    st.subheader("ROS 2 package structure")
    st.code(PACKAGE_STRUCTURE, language="text")

    st.subheader("Message definitions")
    st.code(MSG_DEFS, language="text")

    with st.expander("multi_object_tracker.py", expanded=False):
        st.code(TRACKER_CODE, language="python")

    with st.expander("trajectory_predictor.py", expanded=False):
        st.code(PREDICTOR_CODE, language="python")

    with st.expander("marker_publisher.py", expanded=False):
        st.code(MARKER_CODE, language="python")

    with st.expander("demo_bringup.launch.py", expanded=False):
        st.code(LAUNCH_CODE, language="python")

    with st.expander("YOLOv9 .pt to TensorRT engine on Jetson", expanded=False):
        st.code(TENSORRT_GUIDE, language="bash")

with tab_demo:
    st.subheader("Live demo script")
    st.code(DEMO_SCRIPT, language="text")