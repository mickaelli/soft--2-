import pybullet as p
import math
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath

import math
import time

def _normalize(v):
    n = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if n < 1e-12:
        return [0.0, 0.0, 0.0]
    return [v[0]/n, v[1]/n, v[2]/n]

def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def _add(a, b):
    return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]

def _mul(v, s):
    return [v[0]*s, v[1]*s, v[2]*s]

def update_camera_wasd(dt: float, base_speed: float = 0.6, fast_mul: float = 3.0):
    """
    WASD: 平移 camera target（等价相机位置跟着走），不改 yaw/pitch/dist
    Shift: 加速
    Q/E: 上下
    """
    keys = p.getKeyboardEvents()

    # 读取当前相机状态（鼠标拖拽改变的 yaw/pitch/dist 都在这里）
    cam = p.getDebugVisualizerCamera()
    # cam tuple doc: (width,height,viewMat,projMat,camUp,camForward,horiz,vert,yaw,pitch,dist,target)
    yaw_deg = cam[8]
    pitch_deg = cam[9]
    dist = cam[10]
    target = list(cam[11])

    # 由 yaw/pitch 计算 forward/right（世界坐标）
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    # PyBullet 相机 forward 的定义和常见右手系一致：用 yaw/pitch 得到一个方向向量
    forward = [
        math.cos(pitch) * math.cos(yaw),
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
    ]
    forward = _normalize(forward)

    world_up = [0.0, 0.0, 1.0]
    right = _normalize(_cross(forward, world_up))
    up = world_up  # 我们用世界Z做上下，手感更稳定

    # 速度：跟 distance 轻微相关，越远移动越快，更符合直觉
    speed = base_speed * max(0.2, dist)  # dist太小时也别太慢
    # Shift 加速
    if (p.B3G_SHIFT in keys) and (keys[p.B3G_SHIFT] & p.KEY_IS_DOWN):
        speed *= fast_mul

    step = speed * dt

    move = [0.0, 0.0, 0.0]

    def down(k):
        return (k in keys) and (keys[k] & p.KEY_IS_DOWN)

        # 方向键：PyBullet用 B3G_* 常量
    if down(p.B3G_RIGHT_ARROW):
        move = _add(move, _mul(forward, +step))
    if down(p.B3G_LEFT_ARROW):
        move = _add(move, _mul(forward, -step))
    if down(p.B3G_DOWN_ARROW):
        move = _add(move, _mul(right, +step))
    if down(p.B3G_UP_ARROW):
        move = _add(move, _mul(right, -step))

    # 可选：PgUp/PgDn 控制升降（如果你想要）
    if down(p.B3G_PAGE_UP):
        move = _add(move, _mul(up, +step))
    if down(p.B3G_PAGE_DOWN):
        move = _add(move, _mul(up, -step))

    if abs(move[0]) + abs(move[1]) + abs(move[2]) > 0.0:
        target = _add(target, move)
        # 只写回 target；yaw/pitch/dist 保持用户鼠标操作后的值
        p.resetDebugVisualizerCamera(cameraDistance=dist,
                                     cameraYaw=yaw_deg,
                                     cameraPitch=pitch_deg,
                                     cameraTargetPosition=target)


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
    numSubSteps=8,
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
    scale=0.1,
    useNeoHookean=1,
    NeoHookeanMu=400,
    NeoHookeanLambda=600,
    NeoHookeanDamping=0.01,
    collisionMargin=0.006,
    useSelfCollision=0,
    frictionCoeff=0.5,
    repulsionStiffness=800,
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

# ------------------ motors/constraints ------------------
disable_all_joint_motors(gripper_id)
add_one_motor_closed_loop_constraints_by_link_name(gripper_id)

# ------------------ sliders ------------------
s_vx = p.addUserDebugParameter("X velocity", -2, 2, 0.0)
s_vy = p.addUserDebugParameter("Y velocity", -2, 2, 0.0)
s_vz = p.addUserDebugParameter("Z velocity", -2, 2, 0.0)
s_close = p.addUserDebugParameter("Closing velocity", -1, 1, 0.0)

# force limits
maxF_x = 30.0
maxF_y = 30.0
maxF_z = 30.0
maxF_close = 80.0

# ------------------ friction tweaks ------------------
p.changeDynamics(planeId, -1, lateralFriction=1.5, spinningFriction=0.1, rollingFriction=0.0)

for link in range(-1, p.getNumJoints(gripper_id)):
    p.changeDynamics(gripper_id, link, lateralFriction=2.0, spinningFriction=0.2, rollingFriction=0.01)

try:
    p.changeDynamics(torusId, -1, lateralFriction=1.0, spinningFriction=0.05, rollingFriction=0.0)
except Exception as e:
    print("soft changeDynamics not supported:", e)

last_t = time.time()
# ------------------ main loop ------------------
while p.isConnected():
    now = time.time()
    dt = now - last_t
    last_t = now
    # ✅ WASD 更新相机 target（鼠标仍然照常改变 yaw/pitch/dist）
    update_camera_wasd(dt, base_speed=0.8, fast_mul=3.0)

    vx = p.readUserDebugParameter(s_vx)
    vy = p.readUserDebugParameter(s_vy)
    vz = p.readUserDebugParameter(s_vz)
    vclose = p.readUserDebugParameter(s_close)

    # whole-gripper translation (outside loop closure)
    p.setJointMotorControl2(gripper_id, j_x, p.VELOCITY_CONTROL, targetVelocity=vx, force=maxF_x)
    p.setJointMotorControl2(gripper_id, j_y, p.VELOCITY_CONTROL, targetVelocity=vy, force=maxF_y)
    p.setJointMotorControl2(gripper_id, j_z, p.VELOCITY_CONTROL, targetVelocity=vz, force=maxF_z)

    # closing motor (inside loop closure)
    p.setJointMotorControl2(gripper_id, j_close, p.VELOCITY_CONTROL, targetVelocity=vclose, force=maxF_close)

    p.stepSimulation()

p.disconnect()
