import pybullet as p
import math
import os

import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath


def create_static_cylinder(radius, height, base_pos, rgba=(0.7, 0.7, 0.7, 1.0)):
    col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
    vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=list(rgba))
    body_id = p.createMultiBody(
        baseMass=0.0,  # 关键：0 => 静态刚体（等价“焊死”）
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=base_pos,
        baseOrientation=(0, 0, 0, 1),
    )
    return body_id


def quat_to_rotmat(q):
    # q = (x,y,z,w)
    x, y, z, w = q
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    # 3x3 rotation matrix, local -> world
    return [
        [1 - 2*(yy+zz),     2*(xy - wz),     2*(xz + wy)],
        [    2*(xy + wz), 1 - 2*(xx+zz),     2*(yz - wx)],
        [    2*(xz - wy),     2*(yz + wx), 1 - 2*(xx+yy)],
    ]

def mat_vec_mul(R, v):
    return [
        R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
        R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
        R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
    ]

def arrow_keys_to_gripper_velocity(gripper_id: int, base_speed=0.25, fast_mul=3.0,
                                  use_link=False, link_idx=-1,
                                  forward_axis="x"):
    """
    方向键在“夹子局部坐标系”里定义：
      ↑  沿夹子 forward 走
      ↓  沿夹子 backward
      ←/→ 沿夹子左/右平移
      PgUp/PgDn 沿 world Z 上下（也可以改成夹子 local z）

    forward_axis: 夹子“正前方”是哪根局部轴？常见是 "x" 或 "y"
      - 如果你发现 ↑ 不是你想要的“前方”，把 "x" 改 "y" 试试（或者取负号）
    """

    keys = p.getKeyboardEvents()
    def down(k):
        return (k in keys) and (keys[k] & p.KEY_IS_DOWN)

    speed = base_speed
    if (p.B3G_SHIFT in keys) and (keys[p.B3G_SHIFT] & p.KEY_IS_DOWN):
        speed *= fast_mul

    # ---- 取夹子的姿态 q（决定局部坐标系相对于世界怎么转）----
    if use_link and link_idx != -1:
        q = p.getLinkState(gripper_id, link_idx, computeForwardKinematics=True)[1]
    else:
        q = p.getBasePositionAndOrientation(gripper_id)[1]

    R = quat_to_rotmat(q)  # local -> world

    # ---- 定义夹子局部坐标系的 forward/right ----
    # local basis in local frame:
    # ex=[1,0,0], ey=[0,1,0], ez=[0,0,1]
    if forward_axis == "x":
        f_local = [1.0, 0.0, 0.0]
        r_local = [0.0, 1.0, 0.0]
    elif forward_axis == "y":
        f_local = [0.0, 1.0, 0.0]
        r_local = [1.0, 0.0, 0.0]
    else:
        f_local = [1.0, 0.0, 0.0]
        r_local = [0.0, 1.0, 0.0]

    v_local = [0.0, 0.0, 0.0]

    # ↑/↓：沿 forward
    if down(p.B3G_DOWN_ARROW):
        v_local[0] += f_local[0] * speed
        v_local[1] += f_local[1] * speed
        v_local[2] += f_local[2] * speed
    if down(p.B3G_UP_ARROW):
        v_local[0] -= f_local[0] * speed
        v_local[1] -= f_local[1] * speed
        v_local[2] -= f_local[2] * speed

    # ←/→：沿 right（按你习惯：左就是 -right，右就是 +right）
    if down(p.B3G_LEFT_ARROW):
        v_local[0] -= r_local[0] * speed
        v_local[1] -= r_local[1] * speed
        v_local[2] -= r_local[2] * speed
    if down(p.B3G_RIGHT_ARROW):
        v_local[0] += r_local[0] * speed
        v_local[1] += r_local[1] * speed
        v_local[2] += r_local[2] * speed

    # PgUp/PgDn：上下（这里用 world Z 更符合“升降”直觉）
    v_world = mat_vec_mul(R, v_local)
    if down(p.B3G_PAGE_DOWN):
        v_world[2] += speed
    if down(p.B3G_PAGE_UP):
        v_world[2] -= speed

    return v_world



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

# torusId0 = p.loadSoftBody(
#     "torus/torus_textured.obj",
#     simFileName="torus.vtk",
#     basePosition=[0.0, 1.0, -2],
#     baseOrientation=orn,
#     mass=0.1,
#     scale=0.2,
#     useNeoHookean=1,
#     collisionMargin=0.006,
#     useSelfCollision=0,

#     # NeoHookeanMu=4000,        # 原来 400  -> 4000              越大越硬，控制剪切刚度
#     # NeoHookeanLambda=12000,   # 原来 600  -> 12000（更抗压扁）  越大越难压缩
#     # NeoHookeanDamping=0.05,   # 原来 0.01 -> 0.05（更稳）
#     # collisionMargin=0.003,    # 原来 0.006 -> 0.003（接触更“硬”）
#     # repulsionStiffness=3000   # 原来 800 -> 3000（更抗穿透/挤压）

#     NeoHookeanMu=400,
#     NeoHookeanLambda=600,
#     NeoHookeanDamping=0.01,
#     frictionCoeff=0.5,
#     repulsionStiffness=800,
# )

torusId0 = p.loadURDF("cube.urdf", basePosition=[0.0, 1.0, -2], globalScaling=0.1)

# ------------------ load gripper SDF ------------------
this_dir = os.path.dirname(os.path.abspath(__file__))
sdf_file = os.path.normpath(os.path.join(this_dir, "..", "assets", "mygripper", "wsg50_one_motor_gripper_new_xyz.sdf"))

bodies = p.loadSDF(sdf_file)
if not bodies:
    raise RuntimeError("loadSDF failed, returned empty list.")
gripper_id = bodies[0]

# 初始位姿（整体放置）
gripper_pos = [0.0, 1.0, -1.0]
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
    p.changeDynamics(torusId0, -1, lateralFriction=1.0, spinningFriction=0.05, rollingFriction=0.0)
except Exception as e:
    print("soft changeDynamics not supported:", e)

# 三轴“速度控制”推力别太大，否则接触时也会抖
maxF_xyz = 25.0
maxF_close = 80.0
cam_state = {}


###############################################################################
# 三个柱子：并排（沿 x 轴排开，你也可以改成沿 y 轴）
radius = 0.02
height = 1.20
z0 = -2.0  # 让柱子“站”在地面上

gap = 1.15  # 柱子中心间距（要 > 2*radius 才不会互相重叠）
x_center = 0.0
y_line = 0.0

xs = [x_center - gap, x_center, x_center + gap]
pillar_ids = []
for x in xs:
    pillar_ids.append(create_static_cylinder(radius, height, base_pos=(x, y_line, z0)))

# 摩擦（静态也可以设，影响接触行为）
for bid in pillar_ids:
    p.changeDynamics(bid, -1, lateralFriction=1.0)


while p.isConnected():
    # ---- 方向键 -> 世界速度 ----
    v_world = arrow_keys_to_gripper_velocity(
    gripper_id,
    base_speed=0.05,
    fast_mul=3.0,
    use_link=True,
    link_idx=base_link_idx,   # 你前面已经找到了 base_link_idx
    forward_axis="x"          # 如果方向不对，改成 "y" 或者把 f_local 取负
    )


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
