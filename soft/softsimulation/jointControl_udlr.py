import pybullet as p
import math
import os

import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath


def _normalize(v):
    n = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if n < 1e-12:
        return [0.0, 0.0, 0.0]
    return [v[0]/n, v[1]/n, v[2]/n]

def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def get_camera_basis():
    cam = p.getDebugVisualizerCamera()
    yaw_deg = cam[8]
    pitch_deg = cam[9]
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    forward = [
        math.cos(pitch) * math.cos(yaw),
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
    ]
    forward = _normalize(forward)

    world_up = [0.0, 0.0, 1.0]
    right = _normalize(_cross(forward, world_up))
    up = world_up
    return forward, right, up

def arrow_keys_to_world_velocity(base_speed=0.25, fast_mul=3.0):
    """
    修正后的映射（符合屏幕直觉）：
      RIGHT_ARROW -> 向屏幕右前方
      LEFT_ARROW  -> 向屏幕左后方
      DOWN_ARROW  -> 向屏幕右后方
      UP_ARROW    -> 向屏幕左前方
      PGUP/PGDN   -> +Z / -Z
    """
    keys = p.getKeyboardEvents()

    def down(k):
        return (k in keys) and (keys[k] & p.KEY_IS_DOWN)

    forward, right, up = get_camera_basis()

    forward = [-forward[0], -forward[1], -forward[2]]
    right   = [-right[0],   -right[1],   -right[2]]

    speed = base_speed
    if (p.B3G_SHIFT in keys) and (keys[p.B3G_SHIFT] & p.KEY_IS_DOWN):
        speed *= fast_mul

    v = [0.0, 0.0, 0.0]

    cam = p.getDebugVisualizerCamera()
    horiz = list(cam[6])  # screen-right direction in world

    # 归一化，避免速度随向量长度变化
    def norm(v):
        n = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) ** 0.5
        return [0.0, 0.0, 0.0] if n < 1e-12 else [v[0]/n, v[1]/n, v[2]/n]

    horiz = norm(horiz)

    # → / ← : 屏幕左右（绝不会变成斜向）
    if down(p.B3G_LEFT_ARROW):
        v[0] += horiz[0] * speed
        v[1] += horiz[1] * speed
        v[2] += horiz[2] * speed
    if down(p.B3G_RIGHT_ARROW):
        v[0] -= horiz[0] * speed
        v[1] -= horiz[1] * speed
        v[2] -= horiz[2] * speed

    if down(p.B3G_UP_ARROW):
        v[0] += right[0] * speed
        v[1] += right[1] * speed
        v[2] += right[2] * speed
    if down(p.B3G_DOWN_ARROW):
        v[0] -= right[0] * speed
        v[1] -= right[1] * speed
        v[2] -= right[2] * speed

    # PgUp / PgDn : 上下
    if down(p.B3G_PAGE_DOWN):
        v[2] += speed
    if down(p.B3G_PAGE_UP):
        v[2] -= speed

    return v


def disable_all_joint_motors(body_id: int):
    """把所有关节 motor 关掉（force=0）"""
    num = p.getNumJoints(body_id)
    for j in range(num):
        p.setJointMotorControl2(body_id, j, p.VELOCITY_CONTROL, force=0)


def print_joints(body_id: int, title=""):
    if title:
        print("\n====", title, "====")
    num = p.getNumJoints(body_id)
    print("body", body_id, "numJoints =", num)
    for j in range(num):
        info = p.getJointInfo(body_id, j)
        joint_name = info[1].decode("utf-8")
        link_name = info[12].decode("utf-8")  # child link name
        joint_type = info[2]
        print(f"  joint[{j:2d}] name={joint_name:30s} link={link_name:30s} type={joint_type}")


def find_joint_index_by_name(body_id: int, joint_name: str) -> int:
    """按 joint name 查 joint index，找不到就抛错"""
    num = p.getNumJoints(body_id)
    for j in range(num):
        info = p.getJointInfo(body_id, j)
        name = info[1].decode("utf-8")
        if name == joint_name:
            return j
    raise RuntimeError(f"Joint '{joint_name}' not found in body {body_id}")


def find_link_index_by_name(body_id: int, link_name: str) -> int:
    """
    按 link name 查 link index（PyBullet里 child link 的 linkIndex 通常等于创建它的 jointIndex）
    注意：base link 的 linkIndex = -1；这里只用于找普通 link（left_hinge, gripper_left 等）
    """
    num = p.getNumJoints(body_id)
    for j in range(num):
        info = p.getJointInfo(body_id, j)
        child_link_name = info[12].decode("utf-8")
        if child_link_name == link_name:
            return j
    raise RuntimeError(f"Link '{link_name}' not found in body {body_id}")


def add_one_motor_closed_loop_constraints_by_link_name(gripper_id: int):
    """
    用 link name 找 index，避免你以后插 link/joint 导致 index 变化
      left_hinge   ↔ gripper_left
      right_hinge  ↔ gripper_right
    """
    left_hinge_idx = find_link_index_by_name(gripper_id, "left_hinge")
    right_hinge_idx = find_link_index_by_name(gripper_id, "right_hinge")
    gripper_left_idx = find_link_index_by_name(gripper_id, "gripper_left")
    gripper_right_idx = find_link_index_by_name(gripper_id, "gripper_right")

    c1 = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=left_hinge_idx,
        childBodyUniqueId=gripper_id,
        childLinkIndex=gripper_left_idx,
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[-0.055, 0, 0.02],
        childFramePosition=[0, 0, 0],
    )

    c2 = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=right_hinge_idx,
        childBodyUniqueId=gripper_id,
        childLinkIndex=gripper_right_idx,
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[+0.055, 0, 0.02],
        childFramePosition=[0, 0, 0],
    )

    p.changeConstraint(c1, maxForce=3e4, erp=0.3)
    p.changeConstraint(c2, maxForce=3e4, erp=0.3)
    return c1, c2


def get_whole_body_aabb_center(body_id: int):
    # 合并 base(-1) + 所有关节link(0..n-1) 的 AABB
    n = p.getNumJoints(body_id)
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]

    for link in [-1] + list(range(n)):
        aabb_min, aabb_max = p.getAABB(body_id, link)
        mins[0] = min(mins[0], aabb_min[0])
        mins[1] = min(mins[1], aabb_min[1])
        mins[2] = min(mins[2], aabb_min[2])
        maxs[0] = max(maxs[0], aabb_max[0])
        maxs[1] = max(maxs[1], aabb_max[1])
        maxs[2] = max(maxs[2], aabb_max[2])

    return [(mins[0] + maxs[0]) * 0.5,
            (mins[1] + maxs[1]) * 0.5,
            (mins[2] + maxs[2]) * 0.5]

def smooth_vec(prev, cur, alpha):
    return [
        prev[0] * (1.0 - alpha) + cur[0] * alpha,
        prev[1] * (1.0 - alpha) + cur[1] * alpha,
        prev[2] * (1.0 - alpha) + cur[2] * alpha,
    ]


def follow_gripper_center_smooth(body_id: int,
                                state: dict,
                                distance=0.5,
                                yaw_deg=90.0,
                                pitch_deg=-60.0,
                                alpha=0.15):
    """
    state: 用来保存平滑状态的 dict，外部传入并长期复用
    alpha: 平滑系数，0.05~0.25 常用；越小越顺滑但越“滞后”
    """
    raw = get_whole_body_aabb_center(body_id)

    if "target" not in state:
        state["target"] = raw[:]  # 初始化

    state["target"] = smooth_vec(state["target"], raw, alpha)

    p.resetDebugVisualizerCamera(
        cameraDistance=distance,
        cameraYaw=yaw_deg,
        cameraPitch=pitch_deg,
        cameraTargetPosition=state["target"]
    )

def follow_gripper_center_rate_limited(body_id: int, state: dict,
                                       distance=0.5, yaw_deg=90.0, pitch_deg=-60.0,
                                       max_speed=2.0, dt=1.0/240.0):
    raw = get_whole_body_aabb_center(body_id)

    if "target" not in state:
        state["target"] = raw[:]
    else:
        cur = state["target"]
        dx = raw[0] - cur[0]
        dy = raw[1] - cur[1]
        dz = raw[2] - cur[2]
        dist = (dx*dx + dy*dy + dz*dz) ** 0.5

        max_step = max_speed * dt
        if dist > 1e-9:
            s = 1.0 if dist <= max_step else (max_step / dist)
            state["target"] = [cur[0] + dx*s, cur[1] + dy*s, cur[2] + dz*s]

    p.resetDebugVisualizerCamera(distance, yaw_deg, pitch_deg, state["target"])


def follow_link_top_down(gripper_id: int, link_idx: int,
                         height=0.35, look_down_extra=0.10,
                         fixed_yaw_deg=90.0, pitch_deg=-89.0):
    """
    相机始终在某个 link 的上方，并朝下看。
    注意：这里用 getLinkState 的世界坐标，而不是 getBasePosition。
    """
    link_pos = p.getLinkState(gripper_id, link_idx, computeForwardKinematics=True)[0]

    target = [link_pos[0], link_pos[1], link_pos[2] - look_down_extra]

    p.resetDebugVisualizerCamera(
        cameraDistance=height,
        cameraYaw=fixed_yaw_deg,
        cameraPitch=pitch_deg,
        cameraTargetPosition=target
    )

def move_camera_to_front_of_gripper(gripper_id: int, distance=0.6):
    """
    把相机移到夹子“正前方”附近：
    - target = gripper base 的世界坐标
    - yaw/pitch 选一个容易看到夹子正面的视角
    """
    pos, _ = p.getBasePositionAndOrientation(gripper_id)

    # 你觉得“前方”反了：把 yaw 改成 -90 或 270 即可
    yaw = 90    # deg
    pitch = -15 # deg（稍微俯视）
    p.resetDebugVisualizerCamera(cameraDistance=distance,
                                 cameraYaw=yaw,
                                 cameraPitch=pitch,
                                 cameraTargetPosition=pos)



# ------------------ connect ------------------
p.connect(p.GUI)

p.setAdditionalSearchPath(getDataPath())
p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)
p.setGravity(0, 0, -10)
p.setTimeStep(1.0 / 240.0)
p.setPhysicsEngineParameter(
    fixedTimeStep=1.0 / 240.0,
    numSubSteps=4,
    numSolverIterations=200,
    sparseSdfVoxelSize=0.25,
)

planeId = p.loadURDF("plane.urdf", basePosition=[0, 0, -2], baseOrientation=[0, 0, 0, 1])

# ------------------ soft body (your torus) ------------------
yaw_r = math.pi / 3
pitch_r = math.pi / 4
roll_r = math.pi / 4
orn = p.getQuaternionFromEuler([roll_r, pitch_r, yaw_r])

torusId = p.loadSoftBody(
    "torus/torus_textured.obj",
    simFileName="torus.vtk",
    basePosition=[0.01, 0.01, -2],
    baseOrientation=orn,
    mass=0.1,
    scale=0.2,
    useNeoHookean=1,
     NeoHookeanMu=4000,        # 原来 400  -> 4000
    NeoHookeanLambda=12000,   # 原来 600  -> 12000（更抗压扁）
    NeoHookeanDamping=0.05,   # 原来 0.01 -> 0.05（更稳）
    collisionMargin=0.003,    # 原来 0.006 -> 0.003（接触更“硬”）
    useSelfCollision=0,
    frictionCoeff=0.5,
    repulsionStiffness=3000   # 原来 800 -> 3000（更抗穿透/挤压）
)

# ------------------ load gripper SDF ------------------
this_dir = os.path.dirname(os.path.abspath(__file__))
sdf_file = os.path.normpath(os.path.join(this_dir, "..", "assets", "mygripper", "wsg50_one_motor_gripper_new_xyz.sdf"))

bodies = p.loadSDF(sdf_file)
if not bodies:
    raise RuntimeError("loadSDF failed, returned empty list.")
gripper_id = bodies[0]

# 初始位姿（整体放置）
gripper_pos = [0.0, 0.0, -1.0]
gripper_orn = p.getQuaternionFromEuler([math.pi, 0, 0])
p.resetBasePositionAndOrientation(gripper_id, gripper_pos, gripper_orn)

print_joints(gripper_id, "Loaded gripper joints (XYZ version)")

# 相机移到夹子正前方
move_camera_to_front_of_gripper(gripper_id, distance=0.6)

# ------------------ find joint indices by name ------------------
j_x = find_joint_index_by_name(gripper_id, "base_joint_x")
j_y = find_joint_index_by_name(gripper_id, "base_joint_y")
j_z = find_joint_index_by_name(gripper_id, "base_joint_z")
j_close = find_joint_index_by_name(gripper_id, "base_joint_motor")
j_yaw = find_joint_index_by_name(gripper_id, "base_joint_yaw")

base_link_idx = find_link_index_by_name(gripper_id, "base_link")  # 这是会动的
# 你如果更想绑在 motor 顶上，也可以用：
# base_link_idx = find_link_index_by_name(gripper_id, "motor")


# ------------------ motors/constraints ------------------
disable_all_joint_motors(gripper_id)
add_one_motor_closed_loop_constraints_by_link_name(gripper_id)

# ------------------ sliders ------------------
s_close = p.addUserDebugParameter("Closing velocity", -1, 1, 0.0)

# ------------------ friction tweaks ------------------
p.changeDynamics(planeId, -1, lateralFriction=1.5, spinningFriction=0.1, rollingFriction=0.0)

for link in range(-1, p.getNumJoints(gripper_id)):
    p.changeDynamics(gripper_id, link, lateralFriction=2.0, spinningFriction=0.2, rollingFriction=0.01)

try:
    p.changeDynamics(torusId, -1, lateralFriction=1.0, spinningFriction=0.05, rollingFriction=0.0)
except Exception as e:
    print("soft changeDynamics not supported:", e)

# 三轴“速度控制”推力别太大，否则接触时也会抖
maxF_xyz = 25.0
maxF_close = 80.0
cam_state = {}

while p.isConnected():
    # ---- 方向键 -> 世界速度 ----
    v_world = arrow_keys_to_world_velocity(base_speed=5.25, fast_mul=3.0)

    # 你的三轴 prismatic axis 分别是 world X/Y/Z，所以直接取分量
    vx, vy, vz = v_world[0], v_world[1], v_world[2]

    p.setJointMotorControl2(gripper_id, j_x, p.VELOCITY_CONTROL, targetVelocity=vx, force=maxF_xyz)
    p.setJointMotorControl2(gripper_id, j_y, p.VELOCITY_CONTROL, targetVelocity=vy, force=maxF_xyz)
    p.setJointMotorControl2(gripper_id, j_z, p.VELOCITY_CONTROL, targetVelocity=vz, force=maxF_xyz)

    # ---- 夹取动作保持你现在逻辑 ----
    vclose = p.readUserDebugParameter(s_close)
    p.setJointMotorControl2(gripper_id, j_close, p.VELOCITY_CONTROL, targetVelocity=vclose, force=maxF_close)
    
    # ---- Q / E : yaw (绕 Z 轴旋转) ----
    keys = p.getKeyboardEvents()
    yaw_speed = 0.0
    yaw_rate = 5   # rad/s，可自行调（1~3 比较舒服）

    if (ord('q') in keys) and (keys[ord('q')] & p.KEY_IS_DOWN):
        yaw_speed = +yaw_rate
    if (ord('e') in keys) and (keys[ord('e')] & p.KEY_IS_DOWN):
        yaw_speed = -yaw_rate

    p.setJointMotorControl2(
        gripper_id,
        j_yaw,
        p.VELOCITY_CONTROL,
        targetVelocity=yaw_speed,
        force=maxF_xyz   # 用和 XYZ 一样的力上限即可
    )

    p.stepSimulation()

p.disconnect()
