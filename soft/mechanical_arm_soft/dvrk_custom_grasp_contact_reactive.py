import os
import sys
import time
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

# =========================================================
# Config
# =========================================================
DT = 1.0 / 480.0
S = 10.0
DEG2RAD = np.pi / 180.0

this_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.normpath(os.path.join(this_dir, "../assets"))
# URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_rigidbody.urdf"))
URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_box.urdf"))
# OBJ_URDF = "sphere_small.urdf"
OBJ_URDF = "cube_small.urdf"
PACKAGE_ROOTS = [assets_dir]

USE_FIXED_BASE = True
URDF_FLAGS = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_MAINTAIN_LINK_ORDER

MAIN_CHAIN_JOINT_NAMES = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]
TIP_LINK_NAME = "PSM1_tool_tip_link"
JAW_JOINT_NAME = "jaw"
IK_POS_JOINT_NAMES = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]
POSTURE_JOINTS = ["roll", "wrist_pitch", "wrist_yaw"]
INS_NAME = "insertion"

KEY_SPEED_XY = 0.005 * S
KEY_SPEED_Z = 0.05 * S
KEY_FAST_MUL = 3.0

REV_VEL_KP = 4.0
PRI_VEL_KP = 4.0
REV_MAX_VEL = 2.0
PRI_MAX_VEL = 0.25
REV_FORCE = 1200
PRI_FORCE = 80

JAW_FORCE_FREE = 30.0
JAW_MIN_SAFE = 0.05

# 自定义抓取参数
GRASP_ENTER_GAP = 0.0018 * S         # 左右面到物体距离都小于该值时，允许锁定抓取
GRASP_RELEASE_GAP = 0.0060 * S       # 释放判定的距离阈值
GRASP_MIN_LONG_OVERLAP = 0.006 * S   # 物体与手指沿长边方向最小重叠
GRASP_MIN_VERT_OVERLAP = 0.001 * S   # 物体与手指沿厚度方向最小重叠
GRASP_NORMAL_DOT_MAX = -0.85         # 左右内法向应近似相反
GRASP_CANDIDATE_FRAMES = 1           # 这里只用于进入“持续接触保持”模式，不做永久锁存
PRELOAD_CLOSE_DELTA = 0.002          # 接触保持时，给一点点继续闭合的预紧量
HOLD_KP = 2200.0
HOLD_KD = 35.0
HOLD_MAX_FORCE = 260.0
HOLD_CLOSING_BIAS = 12.0
CONTACT_APPROACH_GAP = 0.0035 * S    # 进入接触保持模式的几何阈值
CONTACT_RELEASE_GAP = 0.0100 * S     # 离开该阈值就退出保持
CONTACT_OPEN_RELIEF_GAIN = 10.0      # 几何压缩量->jaw开口修正增益
CLOSE_SPEED_FREE = -0.25
CLOSE_SPEED_NEAR = -0.05
OPEN_SPEED = +0.25

# 抓取增强参数
BALL_LATERAL_FRICTION = 4.0
BALL_SPINNING_FRICTION = 0.2
BALL_ROLLING_FRICTION = 0.002
BALL_LINEAR_DAMPING = 0.04
BALL_ANGULAR_DAMPING = 0.04

FINGER_LATERAL_FRICTION = 8.0
FINGER_SPINNING_FRICTION = 0.8
FINGER_ROLLING_FRICTION = 0.0

HOLD_PRELOAD_EXTRA = 0.0035
HOLD_MAX_FORCE_CONTACT = 420.0
HOLD_CLOSING_BIAS_CONTACT = 22.0

ANTI_SLIP_ENABLE = True
SLIP_REL_VZ_THRESH = 0.01      # 物体相对夹爪沿 z 方向向下滑的阈值
SLIP_CLOSE_RATE = 0.18         # 发生滑移时 jaw_hold_pos 的收紧速度（关节单位/秒）
SLIP_RELEASE_RATE = 0.05       # 不滑时，额外收紧量缓慢释放
SLIP_CLOSE_MAX = 0.010         # 防止无限收紧

PHYSICS_PARAM = dict(
    allowedCcdPenetration=0.0005,
    useSplitImpulse=1,
    splitImpulsePenetrationThreshold=-0.002,
    fixedTimeStep=DT,
    numSolverIterations=240,
    numSubSteps=4,
    erp=0.1,
    contactERP=0.1,
    frictionERP=0.2,
    enableConeFriction=1,
)

# --- Bullet 老问题对应的修复开关 ---
ENABLE_RUNTIME_FINGER_BOX_PATCH = False   # 2) contact manifold：把活动手指优先改成 box-box 接触
ENABLE_CCD = True                        # 1) tunneling：关键接触体启用 CCD
PROXIMITY_SLOWDOWN = False                # 1) tunneling：靠近物体时自动减速
PROXIMITY_DIST = 0.015 * S
PROXIMITY_SCALE = 0.20
FINGER_BOX_SPECS = {
    "PSM1_tool_wrist_sca_ee_link_1": dict(xyz=(0.00124909, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), size=(0.00124909, 0.0202, 0.00225)),
    "PSM1_tool_wrist_sca_ee_link_2": dict(xyz=(-0.00124909, 0.0, 0.0), rpy=(0.0, 3.1516, 0.0), size=(0.00124909, 0.0202, 0.00225)),
}


# =========================================================
# Helpers
# =========================================================
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def normalize(v, eps=1e-12):
    v = np.array(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / n


def quat_to_mat(q):
    return np.array(p.getMatrixFromQuaternion(q), dtype=np.float64).reshape(3, 3)


def tf_mul(pos_a, orn_a, pos_b, orn_b):
    pa = np.array(pos_a, dtype=np.float64)
    pb = np.array(pos_b, dtype=np.float64)
    Ra = quat_to_mat(orn_a)
    p_out = pa + Ra @ pb
    orn_out = p.multiplyTransforms([0, 0, 0], orn_a, [0, 0, 0], orn_b)[1]
    return p_out.tolist(), orn_out


def tf_apply(pos, orn, pts_local):
    R = quat_to_mat(orn)
    pos = np.array(pos, dtype=np.float64)
    pts_local = np.array(pts_local, dtype=np.float64)
    return (pts_local @ R.T) + pos


def get_link_world_tf(body_id, link_idx):
    if link_idx == -1:
        return p.getBasePositionAndOrientation(body_id)
    ls = p.getLinkState(body_id, link_idx, computeForwardKinematics=True)
    return ls[4], ls[5]


def get_aabb_corners(aabb_min, aabb_max):
    mn = np.array(aabb_min, dtype=float)
    mx = np.array(aabb_max, dtype=float)
    return np.array([
        [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]],
        [mn[0], mx[1], mn[2]], [mx[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]],
        [mn[0], mx[1], mx[2]], [mx[0], mx[1], mx[2]],
    ], dtype=float)


def project_interval(points, axis):
    axis = normalize(axis)
    vals = np.asarray(points) @ axis
    return float(vals.min()), float(vals.max())


# =========================================================
# Keyboard -> target velocity
# =========================================================
def keys_to_target_velocity_world(keys, base_xy=0.03, base_z=0.1, fast_mul=3.0):
    def down(k):
        return (k in keys) and (keys[k] & p.KEY_IS_DOWN)

    s_xy = base_xy
    s_z = base_z
    if down(p.B3G_SHIFT):
        s_xy *= fast_mul
        s_z *= fast_mul

    vx = vy = vz = 0.0
    if down(p.B3G_UP_ARROW):
        vx += s_xy
    if down(p.B3G_DOWN_ARROW):
        vx -= s_xy
    if down(p.B3G_RIGHT_ARROW):
        vy += s_xy
    if down(p.B3G_LEFT_ARROW):
        vy -= s_xy

    # z 方向：兼容 space/alt，也兼容 w/s
    if down(p.B3G_SPACE) or down(ord('w')):
        vz += s_z
    if down(p.B3G_ALT) or down(ord('s')):
        vz -= s_z

    return np.array([vx, vy, vz], dtype=float)


# =========================================================
# URDF patch + mimic
# =========================================================
def resolve_package_uri(uri: str) -> str:
    if not uri.startswith("package://"):
        return uri
    rest = uri[len("package://"):]
    for root in PACKAGE_ROOTS:
        cand = os.path.join(root, rest)
        if os.path.exists(cand):
            return cand
    return uri



def patch_urdf_mesh_paths_to_abs(urdf_abs: str) -> str:
    """
    在不改你项目原路径组织方式的前提下，运行时做两件事：
    1) 把 package:// mesh 路径改成绝对路径；
    2) 针对 Bullet 常见问题 2/3：把两根活动手指的 collision 统一改成 box，
       避免 moving concave / mesh contact 带来的接触点不稳定。
    """
    tree = ET.parse(urdf_abs)
    root = tree.getroot()

    # mesh -> absolute path
    for mesh_tag in root.iter("mesh"):
        fn = mesh_tag.get("filename")
        if not fn:
            continue
        fn2 = resolve_package_uri(fn)
        if not os.path.isabs(fn2):
            fn2 = os.path.join(os.path.dirname(urdf_abs), fn2)
        abs_path = os.path.abspath(fn2)
        if os.path.exists(abs_path):
            mesh_tag.set("filename", abs_path)

    if ENABLE_RUNTIME_FINGER_BOX_PATCH:
        for link in root.findall("link"):
            lname = link.get("name")
            if lname not in FINGER_BOX_SPECS:
                continue
            # 删除旧 collision，避免 moving mesh / concave contact
            for child in list(link):
                if child.tag == "collision":
                    link.remove(child)

            spec = FINGER_BOX_SPECS[lname]
            collision = ET.SubElement(link, "collision")
            ET.SubElement(
                collision, "origin",
                xyz=f"{spec['xyz'][0]} {spec['xyz'][1]} {spec['xyz'][2]}",
                rpy=f"{spec['rpy'][0]} {spec['rpy'][1]} {spec['rpy'][2]}",
            )
            geom = ET.SubElement(collision, "geometry")
            ET.SubElement(
                geom, "box",
                size=f"{spec['size'][0]} {spec['size'][1]} {spec['size'][2]}"
            )

    out_dir = os.path.join(tempfile.gettempdir(), "dvrk_pybullet_patched_abs")
    os.makedirs(out_dir, exist_ok=True)
    patched = os.path.join(out_dir, os.path.basename(urdf_abs).replace(".urdf", "_contactpatched.urdf"))
    tree.write(patched)
    return patched


def try_change_dynamics(body_id, link_idx, **kwargs):
    """
    Robust wrapper for p.changeDynamics across different PyBullet builds.

    Key point: DO NOT blindly drop CCD parameters when some other kwarg is unsupported.
    Instead, drop only the offending key(s) and retry.
    """
    if not kwargs:
        return

    pending = dict(kwargs)

    def drop_key(k):
        if k in pending:
            pending.pop(k)

    for _ in range(8):
        try:
            p.changeDynamics(body_id, link_idx, **pending)
            return
        except TypeError as e:
            msg = str(e)

            # Try to extract the offending key from the error text: "'key' is an invalid keyword argument"
            m = re.search(r"'([^']+)' is an invalid keyword argument", msg)
            if m:
                drop_key(m.group(1))
                continue

            # Common unsupported args on some builds (keep CCD unless it's specifically unsupported)
            if "contactStiffness" in msg:
                drop_key("contactStiffness"); continue
            if "contactDamping" in msg:
                drop_key("contactDamping"); continue
            if "frictionAnchor" in msg:
                drop_key("frictionAnchor"); continue
            if "contactProcessingThreshold" in msg:
                drop_key("contactProcessingThreshold"); continue
            if "collisionMargin" in msg:
                drop_key("collisionMargin"); continue
            if "ccdSweptSphereRadius" in msg:
                drop_key("ccdSweptSphereRadius"); continue

            # If we can't identify, drop least-important keys first
            dropped = False
            for k in ["contactStiffness", "contactDamping", "frictionAnchor", "contactProcessingThreshold", "collisionMargin"]:
                if k in pending:
                    drop_key(k)
                    dropped = True
                    break
            if dropped:
                continue
            raise
    p.changeDynamics(body_id, link_idx, **pending)

def get_min_distance_to_object(robot_id, link_indices, object_id, threshold):
    dmin = np.inf
    for lk in link_indices:
        pts = p.getClosestPoints(robot_id, object_id, distance=threshold, linkIndexA=lk, linkIndexB=-1)
        for cp in pts:
            dmin = min(dmin, float(cp[8]))
    return dmin


def parse_mimic_map(urdf_path: str):
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    mimic_map = {}
    for joint in root.findall("joint"):
        jname = joint.get("name")
        mimic = joint.find("mimic")
        if mimic is None:
            continue
        parent = mimic.get("joint")
        mult = float(mimic.get("multiplier", "1"))
        offs = float(mimic.get("offset", "0"))
        mimic_map[jname] = (parent, mult, offs)
    return mimic_map


# =========================================================
# Name maps + control utils
# =========================================================
def get_name_maps(robot_id):
    joint_name_to_idx = {}
    link_name_to_idx = {}
    movable_joint_idxs = []
    numJ = p.getNumJoints(robot_id)
    for j in range(numJ):
        info = p.getJointInfo(robot_id, j)
        jname = info[1].decode("utf-8")
        lname = info[12].decode("utf-8")
        joint_name_to_idx[jname] = j
        link_name_to_idx[lname] = j
        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            movable_joint_idxs.append(j)
    return joint_name_to_idx, link_name_to_idx, movable_joint_idxs


def build_ik_index_map(movable_joint_idxs):
    return {j: k for k, j in enumerate(movable_joint_idxs)}


def build_cmd_with_mimic(cmd_base, mimic_map):
    cmd = dict(cmd_base)
    unresolved = True
    guard = 0
    while unresolved and guard < 20:
        unresolved = False
        guard += 1
        for child, (parent, mult, offs) in mimic_map.items():
            if parent in cmd:
                cmd[child] = cmd[parent] * mult + offs
            else:
                unresolved = True
    return cmd


def compute_mult_to_jaw(jname: str, mimic_map: dict, jaw_name: str):
    if jname == jaw_name:
        return 1.0
    mult_acc = 1.0
    cur = jname
    visited = set()
    while cur in mimic_map:
        if cur in visited:
            return None
        visited.add(cur)
        parent, mult, _offs = mimic_map[cur]
        mult_acc *= float(mult)
        if parent == jaw_name:
            return mult_acc
        cur = parent
    return None


def apply_all_velocity_tracking(robot_id, joint_name_to_idx, movable_joint_idxs,
                                qdes_map, gripper_joint_names,
                                ins_name="insertion", scale=S):
    for jidx in movable_joint_idxs:
        info = p.getJointInfo(robot_id, jidx)
        jname = info[1].decode("utf-8")
        jtype = info[2]
        if jname in gripper_joint_names:
            continue
        q_now = float(p.getJointState(robot_id, jidx)[0])
        q_des = float(qdes_map.get(jname, q_now))
        lo, hi = float(info[8]), float(info[9])
        if jtype == p.JOINT_PRISMATIC and jname == ins_name and lo <= hi:
            q_des = clamp(q_des, lo * scale, hi * scale)
        elif jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC) and lo <= hi:
            q_des = clamp(q_des, lo, hi)
        err = q_des - q_now
        if jtype == p.JOINT_PRISMATIC:
            v = clamp(PRI_VEL_KP * err, -PRI_MAX_VEL, PRI_MAX_VEL)
            p.setJointMotorControl2(robot_id, jidx, p.VELOCITY_CONTROL,
                                    targetVelocity=float(v), force=float(PRI_FORCE))
        elif jtype == p.JOINT_REVOLUTE:
            v = clamp(REV_VEL_KP * err, -REV_MAX_VEL, REV_MAX_VEL)
            p.setJointMotorControl2(robot_id, jidx, p.VELOCITY_CONTROL,
                                    targetVelocity=float(v), force=float(REV_FORCE))


def apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                   jaw_name, jaw_vel_cmd, jaw_force,
                                   jaw_lo, jaw_hi, jaw_min_safe=0.0):
    jaw_idx = joint_name_to_idx[jaw_name]
    jaw_now = float(p.getJointState(robot_id, jaw_idx)[0])
    if (jaw_now <= jaw_lo + 1e-6) and (jaw_vel_cmd < 0.0):
        jaw_vel_cmd = 0.0
    if (jaw_now >= jaw_hi - 1e-6) and (jaw_vel_cmd > 0.0):
        jaw_vel_cmd = 0.0
    if (jaw_now <= jaw_min_safe + 1e-6) and (jaw_vel_cmd < 0.0):
        jaw_vel_cmd = 0.0

    p.setJointMotorControl2(robot_id, jaw_idx, p.VELOCITY_CONTROL,
                            targetVelocity=float(jaw_vel_cmd), force=float(jaw_force))
    for child_name in mimic_map.keys():
        if child_name not in joint_name_to_idx:
            continue
        mult_to_jaw = compute_mult_to_jaw(child_name, mimic_map, jaw_name)
        if mult_to_jaw is None:
            continue
        child_idx = joint_name_to_idx[child_name]
        p.setJointMotorControl2(robot_id, child_idx, p.VELOCITY_CONTROL,
                                targetVelocity=float(jaw_vel_cmd * mult_to_jaw), force=float(jaw_force))


def apply_gripper_hold_torque(robot_id, joint_name_to_idx, mimic_map,
                              jaw_name, jaw_des,
                              kp=HOLD_KP, kd=HOLD_KD,
                              max_force=HOLD_MAX_FORCE,
                              closing_bias=HOLD_CLOSING_BIAS):
    desired = build_cmd_with_mimic({jaw_name: jaw_des}, mimic_map)
    for jname, q_des in desired.items():
        if jname not in joint_name_to_idx:
            continue
        jidx = joint_name_to_idx[jname]
        q, qd, _, _ = p.getJointState(robot_id, jidx)
        err = float(q_des - q)
        u = kp * err - kd * float(qd)
        if abs(err) > 1e-6:
            u += closing_bias * np.sign(err)
        u = clamp(u, -max_force, max_force)
        p.setJointMotorControl2(robot_id, jidx, p.TORQUE_CONTROL, force=float(u))


# =========================================================
# Custom grasp geometry
# =========================================================
def extract_first_box_collision(body_id, link_idx):
    for sd in p.getCollisionShapeData(body_id, link_idx):
        geom_type = sd[2]
        dims = sd[3]
        local_pos = sd[5]
        local_orn = sd[6]
        if geom_type == p.GEOM_BOX:
            return {
                "half_extents": np.array(dims, dtype=float),
                "local_pos": np.array(local_pos, dtype=float),
                "local_orn": local_orn,
            }
    return None


def get_finger_inner_face(body_id, link_idx):
    box = extract_first_box_collision(body_id, link_idx)
    if box is None:
        return None
    link_pos, link_orn = get_link_world_tf(body_id, link_idx)
    col_pos, col_orn = tf_mul(link_pos, link_orn, box["local_pos"], box["local_orn"])
    R = quat_to_mat(col_orn)
    hx, hy, hz = box["half_extents"]
    # 对你这份 URDF，两根手指 inner face 都可用 collision 局部 +x 面表示
    face_center_local = np.array([hx, 0.0, 0.0], dtype=float)
    normal_local = np.array([1.0, 0.0, 0.0], dtype=float)
    long_local = np.array([0.0, 1.0, 0.0], dtype=float)
    vert_local = np.array([0.0, 0.0, 1.0], dtype=float)
    return {
        "face_center": np.array(col_pos, dtype=float) + R @ face_center_local,
        "normal": normalize(R @ normal_local),
        "long_axis": normalize(R @ long_local),
        "vert_axis": normalize(R @ vert_local),
        "half_extents": np.array([hx, hy, hz], dtype=float),
    }


def detect_grasp_between_fingers(robot_id, left_idx, right_idx, object_id):
    left = get_finger_inner_face(robot_id, left_idx)
    right = get_finger_inner_face(robot_id, right_idx)
    if left is None or right is None:
        return {"candidate": False}

    nL = normalize(left["normal"])
    nR = normalize(right["normal"])
    ndot = float(np.dot(nL, nR))
    axis = normalize(nL - nR)
    if np.linalg.norm(nL - nR) < 1e-8:
        axis = nL

    sL = float(np.dot(left["face_center"], axis))
    sR = float(np.dot(right["face_center"], axis))
    if sL > sR:
        left, right = right, left
        nL, nR = nR, nL
        sL, sR = sR, sL

    aabb_min, aabb_max = p.getAABB(object_id, -1)
    obj_corners = get_aabb_corners(aabb_min, aabb_max)
    obj_center = 0.5 * (np.array(aabb_min, dtype=float) + np.array(aabb_max, dtype=float))

    o_min, o_max = project_interval(obj_corners, axis)
    gap_left = o_min - sL
    gap_right = sR - o_max
    gap_between_planes = sR - sL
    obj_width = o_max - o_min
    center_s = float(np.dot(obj_center, axis))
    centered = (center_s >= sL - 0.5 * GRASP_RELEASE_GAP) and (center_s <= sR + 0.5 * GRASP_RELEASE_GAP)

    long_axis = normalize(left["long_axis"])
    vert_axis = normalize(left["vert_axis"])
    lmin, lmax = project_interval(obj_corners, long_axis)
    vmin, vmax = project_interval(obj_corners, vert_axis)

    left_box_center = left["face_center"] - left["normal"] * left["half_extents"][0]
    hy = left["half_extents"][1]
    hz = left["half_extents"][2]
    finger_long_min = float(np.dot(left_box_center, long_axis)) - hy
    finger_long_max = float(np.dot(left_box_center, long_axis)) + hy
    finger_vert_min = float(np.dot(left_box_center, vert_axis)) - hz
    finger_vert_max = float(np.dot(left_box_center, vert_axis)) + hz

    long_overlap = min(lmax, finger_long_max) - max(lmin, finger_long_min)
    vert_overlap = min(vmax, finger_vert_max) - max(vmin, finger_vert_min)

    both_close = (gap_left <= GRASP_ENTER_GAP) and (gap_right <= GRASP_ENTER_GAP)
    candidate = (
        ndot <= GRASP_NORMAL_DOT_MAX and
        centered and
        both_close and
        long_overlap >= GRASP_MIN_LONG_OVERLAP and
        vert_overlap >= GRASP_MIN_VERT_OVERLAP and
        obj_width <= gap_between_planes + 2.0 * GRASP_ENTER_GAP
    )

    still_inside = (
        ndot <= -0.5 and
        centered and
        gap_left <= GRASP_RELEASE_GAP and
        gap_right <= GRASP_RELEASE_GAP and
        long_overlap > 0.0 and
        vert_overlap > 0.0
    )

    near_contact = (
        ndot <= -0.5 and centered and
        long_overlap > 0.0 and vert_overlap > 0.0 and
        gap_left <= CONTACT_APPROACH_GAP and gap_right <= CONTACT_APPROACH_GAP
    )
    compression = max(0.0, (obj_width + 2.0 * GRASP_ENTER_GAP) - gap_between_planes)

    return {
        "candidate": candidate,
        "still_inside": still_inside,
        "near_contact": near_contact,
        "centered": centered,
        "gap_left": float(gap_left),
        "gap_right": float(gap_right),
        "gap_between_planes": float(gap_between_planes),
        "obj_width": float(obj_width),
        "compression": float(compression),
        "normal_dot": float(ndot),
    }




# =========================================================
# Collision debug drawing
# =========================================================
COLLISION_DEBUG_REFRESH_EVERY = 10

def draw_box_lines(center, orn, half_extents, color=(1, 0, 0), width=1.5, lifeTime=0):
    hx, hy, hz = map(float, half_extents)
    corners_local = np.array([
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
    ], dtype=float)
    corners_world = tf_apply(center, orn, corners_local)
    edges = [
        (0,1),(1,2),(2,3),(3,0),
        (4,5),(5,6),(6,7),(7,4),
        (0,4),(1,5),(2,6),(3,7),
    ]
    ids = []
    for i, j in edges:
        ids.append(p.addUserDebugLine(corners_world[i], corners_world[j], color, width, lifeTime=lifeTime))
    return ids

def draw_sphere_lines(center, orn, radius, color=(0, 1, 0), width=1.5, lifeTime=0, segments=20):
    radius = float(radius)
    ids = []
    thetas = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    rings = [
        np.array([[radius*np.cos(t), radius*np.sin(t), 0.0] for t in thetas], dtype=float),
        np.array([[0.0, radius*np.cos(t), radius*np.sin(t)] for t in thetas], dtype=float),
        np.array([[radius*np.cos(t), 0.0, radius*np.sin(t)] for t in thetas], dtype=float),
    ]
    for ring in rings:
        pts = tf_apply(center, orn, ring)
        for i in range(len(pts)):
            ids.append(p.addUserDebugLine(pts[i], pts[(i+1) % len(pts)], color, width, lifeTime=lifeTime))
    return ids

def draw_cylinder_lines(center, orn, radius, length, color=(0, 0, 1), width=1.5, lifeTime=0, segments=20):
    radius = float(radius)
    length = float(length)
    ids = []
    thetas = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    z0, z1 = -0.5 * length, 0.5 * length
    ring0_local = np.array([[radius*np.cos(t), radius*np.sin(t), z0] for t in thetas], dtype=float)
    ring1_local = np.array([[radius*np.cos(t), radius*np.sin(t), z1] for t in thetas], dtype=float)
    ring0 = tf_apply(center, orn, ring0_local)
    ring1 = tf_apply(center, orn, ring1_local)
    for i in range(len(ring0)):
        ids.append(p.addUserDebugLine(ring0[i], ring0[(i+1) % len(ring0)], color, width, lifeTime=lifeTime))
        ids.append(p.addUserDebugLine(ring1[i], ring1[(i+1) % len(ring1)], color, width, lifeTime=lifeTime))
    for i in range(0, len(ring0), max(1, len(ring0)//8)):
        ids.append(p.addUserDebugLine(ring0[i], ring1[i], color, width, lifeTime=lifeTime))
    return ids

def draw_all_collision_shapes(body_id, lifeTime=0):
    debug_ids = []
    link_indices = [-1] + list(range(p.getNumJoints(body_id)))
    for link_idx in link_indices:
        shape_data_list = p.getCollisionShapeData(body_id, link_idx)
        if not shape_data_list:
            continue
        for shp in shape_data_list:
            geom_type = shp[2]
            dims = shp[3]
            local_pos = shp[5]
            local_orn = shp[6]

            if link_idx == -1:
                parent_pos, parent_orn = p.getBasePositionAndOrientation(body_id)
            else:
                parent_pos, parent_orn = get_link_world_tf(body_id, link_idx)
            world_pos, world_orn = tf_mul(parent_pos, parent_orn, local_pos, local_orn)

            if geom_type == p.GEOM_BOX:
                debug_ids += draw_box_lines(world_pos, world_orn, dims, color=(1, 0, 0), width=1.5, lifeTime=lifeTime)
            elif geom_type == p.GEOM_SPHERE:
                rad = dims[0] if isinstance(dims, (list, tuple)) else float(dims)
                debug_ids += draw_sphere_lines(world_pos, world_orn, rad, color=(0, 1, 0), width=1.2, lifeTime=lifeTime)
            elif geom_type in (p.GEOM_CYLINDER, p.GEOM_CAPSULE):
                radius = float(dims[0]); length = float(dims[1])
                debug_ids += draw_cylinder_lines(world_pos, world_orn, radius, length, color=(0, 0, 1), width=1.2, lifeTime=lifeTime)
            elif geom_type == p.GEOM_MESH:
                try:
                    aabb_min, aabb_max = p.getAABB(body_id, link_idx)
                    center = 0.5 * (np.array(aabb_min, dtype=float) + np.array(aabb_max, dtype=float))
                    half = 0.5 * (np.array(aabb_max, dtype=float) - np.array(aabb_min, dtype=float))
                    debug_ids += draw_box_lines(center.tolist(), [0, 0, 0, 1], half, color=(1, 1, 0), width=1.0, lifeTime=lifeTime)
                except Exception:
                    pass
    return debug_ids

def dump_link_collision(robot_id, link_name_to_idx):
    for name, idx in link_name_to_idx.items():
        data = p.getCollisionShapeData(robot_id, idx)
        print(name, "link_idx=", idx)
        if not data:
            print("  NO COLLISION")
            continue
        for d in data:
            geom_type = d[2]
            dims = d[3]
            fname = d[4]
            print("  geom_type=", geom_type, "dims=", dims, "mesh=", fname)

# =========================================================
# Main
# =========================================================
def main():
    urdf_abs = os.path.abspath(URDF_PATH)
    if not os.path.exists(urdf_abs):
        raise FileNotFoundError(f"URDF not found: {urdf_abs}")

    patched_urdf = patch_urdf_mesh_paths_to_abs(urdf_abs)
    mimic_map = parse_mimic_map(patched_urdf)

    p.connect(p.GUI)
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)
    p.setPhysicsEngineParameter(**PHYSICS_PARAM)

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from assets import getDataPath
    p.setAdditionalSearchPath(getDataPath())

    plane_id = p.loadURDF("plane.urdf", basePosition=[0.0, 0.0, 0.0])
    robot_id = p.loadURDF(patched_urdf, useFixedBase=USE_FIXED_BASE, flags=URDF_FLAGS, globalScaling=S)

    joint_name_to_idx, link_name_to_idx, movable_joint_idxs = get_name_maps(robot_id)
    ik_index_map = build_ik_index_map(movable_joint_idxs)

    tip_idx = link_name_to_idx[TIP_LINK_NAME]
    jaw_idx = joint_name_to_idx[JAW_JOINT_NAME]
    jaw_info = p.getJointInfo(robot_id, jaw_idx)
    jaw_lo, jaw_hi = float(jaw_info[8]), float(jaw_info[9])

    main_joint_idxs = [joint_name_to_idx[n] for n in MAIN_CHAIN_JOINT_NAMES]
    ik_pos_joint_idxs = [joint_name_to_idx[n] for n in IK_POS_JOINT_NAMES]
    ik_pos_dof_cols = [ik_index_map[j] for j in ik_pos_joint_idxs]

    ee1 = link_name_to_idx.get("PSM1_tool_wrist_sca_ee_link_1", None)
    ee2 = link_name_to_idx.get("PSM1_tool_wrist_sca_ee_link_2", None)
    if ee1 is None or ee2 is None:
        raise RuntimeError("ee finger links not found.")

    proximity_links = [ee1, ee2]

    # dynamics
    # 1) tunneling：关键体加 CCD；2) manifold：提高 frictionAnchor；3) moving mesh：活动手指已在 runtime patch 成 box
    try_change_dynamics(plane_id, -1,
                        lateralFriction=2.0, spinningFriction=0.05, rollingFriction=0.0,
                        restitution=0.0)
    for lk in (ee1, ee2):
        try_change_dynamics(robot_id, lk,
                            lateralFriction=FINGER_LATERAL_FRICTION,
                            spinningFriction=FINGER_SPINNING_FRICTION,
                            rollingFriction=FINGER_ROLLING_FRICTION,
                            restitution=0.0,
                            contactStiffness=6e4,
                            contactDamping=2e3,
                            frictionAnchor=1,
                            contactProcessingThreshold=0.0,
                            ccdSweptSphereRadius=(0.010 * S if ENABLE_CCD else 0.0),
                            collisionMargin=0.0005 * S)

    # disable default motors first
    for j in range(p.getNumJoints(robot_id)):
        p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, force=0)

    gripper_joint_names = {JAW_JOINT_NAME}
    for child_name in mimic_map.keys():
        if compute_mult_to_jaw(child_name, mimic_map, JAW_JOINT_NAME) is not None:
            gripper_joint_names.add(child_name)

    # 先让机器人静置几帧，再生成球，避免一开始与末端/地面产生非对称接触把球“弹走”
    for _ in range(20):
        p.stepSimulation()

    object_id = p.loadURDF(OBJ_URDF, basePosition=[-2.8, 0.0, 0.031], globalScaling=1)
    p.resetBaseVelocity(object_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    try_change_dynamics(object_id, -1,
                        lateralFriction=BALL_LATERAL_FRICTION,
                        spinningFriction=BALL_SPINNING_FRICTION,
                        rollingFriction=BALL_ROLLING_FRICTION,
                        restitution=0.0,
                        linearDamping=BALL_LINEAR_DAMPING,
                        angularDamping=BALL_ANGULAR_DAMPING,
                        frictionAnchor=1,
                        contactProcessingThreshold=0.0,
                        ccdSweptSphereRadius=(0.020 if ENABLE_CCD else 0.0))

    # initial arm control state
    fk_mode = False
    tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
    tgt_tip = np.array(tip_state[4], dtype=float)
    posture_hold = {name: float(p.getJointState(robot_id, joint_name_to_idx[name])[0]) for name in POSTURE_JOINTS}
    cmd_cached = None

    collision_debug_ids = []
    step_counter = 0

    # grasp/contact state
    contact_hold = False
    candidate_count = 0
    jaw_hold_pos = float(p.getJointState(robot_id, jaw_idx)[0])
    slip_squeeze = 0.0
    jaw_pause = False

    COLLISION_DEBUG_DRAW = False

    print("Running custom grasp version (Bullet contact fixes enabled)")
    print("Arrow: x/y, Space/W: z+, Alt/S: z-, e: close, q: open, p: pause jaw, f: IK/FK")
    print("抓取逻辑：按 e 时若检测到物体已被两指几何夹住，则自动进入接触保持；物体移开后，e 会再次正常闭合。")
    print(f"Runtime finger-box patch: {ENABLE_RUNTIME_FINGER_BOX_PATCH}, CCD: {ENABLE_CCD}, slowdown: {PROXIMITY_SLOWDOWN}")

    if COLLISION_DEBUG_DRAW:
        collision_debug_ids = draw_all_collision_shapes(robot_id, lifeTime=0)

    try:
        while True:
            keys = p.getKeyboardEvents()

            if (ord('f') in keys) and (keys[ord('f')] & p.KEY_WAS_TRIGGERED):
                fk_mode = not fk_mode
                if not fk_mode:
                    for name in POSTURE_JOINTS:
                        posture_hold[name] = float(p.getJointState(robot_id, joint_name_to_idx[name])[0])
                    tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
                    tgt_tip = np.array(tip_state[4], dtype=float)
                    cmd_cached = None

            if (ord('p') in keys) and (keys[ord('p')] & p.KEY_WAS_TRIGGERED):
                jaw_pause = not jaw_pause

            if (ord('r') in keys) and (keys[ord('r')] & p.KEY_WAS_TRIGGERED):
                for uid in collision_debug_ids:
                    p.removeUserDebugItem(uid)
                COLLISION_DEBUG_DRAW = not COLLISION_DEBUG_DRAW

            # movement target
            if not fk_mode:
                v_world = keys_to_target_velocity_world(keys, base_xy=KEY_SPEED_XY, base_z=KEY_SPEED_Z, fast_mul=KEY_FAST_MUL)

                # 1) tunneling：靠近被操作物时主动减速，减少“一帧跨过去”
                if PROXIMITY_SLOWDOWN:
                    dmin = get_min_distance_to_object(robot_id, proximity_links, object_id, PROXIMITY_DIST)
                    if dmin < PROXIMITY_DIST:
                        v_world = v_world * PROXIMITY_SCALE

                tgt_tip = tgt_tip + v_world * DT

                q_dof = [p.getJointState(robot_id, j)[0] for j in movable_joint_idxs]
                zero_dof = [0.0] * len(q_dof)
                q_all = [p.getJointState(robot_id, j)[0] for j in range(p.getNumJoints(robot_id))]
                tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
                tip_pos = np.array(tip_state[4], dtype=float)
                e_pos = (np.array(tgt_tip, dtype=float) - tip_pos).reshape(3, 1)
                Jt_lin, _ = p.calculateJacobian(robot_id, tip_idx, [0, 0, 0], q_dof, zero_dof, zero_dof)
                Jv3 = np.array([[Jt_lin[r][c] for c in ik_pos_dof_cols] for r in range(3)], dtype=float)
                lam_pos = 1e-2
                dq3 = np.linalg.solve(Jv3.T @ Jv3 + lam_pos * np.eye(6), Jv3.T @ e_pos).reshape(6)
                dq3 = 0.5 * dq3
                cmd_cached = {}
                for k, name in enumerate(IK_POS_JOINT_NAMES):
                    jidx = joint_name_to_idx[name]
                    cmd_cached[name] = float(q_all[jidx] + dq3[k])
                for name in POSTURE_JOINTS:
                    cmd_cached[name] = float(posture_hold[name])
            else:
                q_all = [p.getJointState(robot_id, j)[0] for j in range(p.getNumJoints(robot_id))]
                cmd_cached = {name: float(q_all[jidx]) for name, jidx in zip(MAIN_CHAIN_JOINT_NAMES, main_joint_idxs)}

            if cmd_cached is None:
                cmd_cached = {}

            qdes = build_cmd_with_mimic(dict(cmd_cached), mimic_map)
            apply_all_velocity_tracking(robot_id, joint_name_to_idx, movable_joint_idxs,
                                        qdes_map=qdes, gripper_joint_names=gripper_joint_names,
                                        ins_name=INS_NAME, scale=S)

            close_pressed = (ord('e') in keys) and (keys[ord('e')] & p.KEY_IS_DOWN)
            open_pressed = (ord('q') in keys) and (keys[ord('q')] & p.KEY_IS_DOWN)

            det = detect_grasp_between_fingers(robot_id, ee1, ee2, object_id)
            jaw_now = float(p.getJointState(robot_id, jaw_idx)[0])
            dmin_contact = get_min_distance_to_object(robot_id, proximity_links, object_id, PROXIMITY_DIST)
            tip_ls = p.getLinkState(robot_id, tip_idx, computeLinkVelocity=True, computeForwardKinematics=True)
            tip_linvel = np.array(tip_ls[6], dtype=float)
            obj_linvel, obj_angvel = p.getBaseVelocity(object_id)
            obj_linvel = np.array(obj_linvel, dtype=float)

            # 连续几何接触保持：不是“一次锁存后彻底屏蔽 e”，而是每帧重新判断
            if open_pressed:
                contact_hold = False
                candidate_count = 0
                slip_squeeze = 0.0
            else:
                if close_pressed and det.get("near_contact", False):
                    candidate_count += 1
                elif not det.get("still_inside", False):
                    candidate_count = 0
                    contact_hold = False
                    slip_squeeze = 0.0

                if close_pressed and candidate_count >= GRASP_CANDIDATE_FRAMES:
                    contact_hold = True
                    candidate_count = GRASP_CANDIDATE_FRAMES
                    # 每帧都允许更新保持位置，所以物体移开后不会“永久失效”
                    jaw_hold_pos = jaw_now

                if contact_hold and not det.get("still_inside", False):
                    contact_hold = False
                    candidate_count = 0
                    slip_squeeze = 0.0

            # gripper actuation
            if jaw_pause:
                apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                               JAW_JOINT_NAME, 0.0, JAW_FORCE_FREE,
                                               jaw_lo, jaw_hi, JAW_MIN_SAFE)
            elif open_pressed:
                apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                               JAW_JOINT_NAME, OPEN_SPEED, JAW_FORCE_FREE,
                                               jaw_lo, jaw_hi, JAW_MIN_SAFE)
            elif close_pressed:
                if det.get("near_contact", False):
                    # 接触附近：转成“虚拟接触弹簧+阻尼+较强预紧”，给足法向力形成摩擦
                    compression = float(det.get("compression", 0.0))
                    jaw_des = jaw_now + CONTACT_OPEN_RELIEF_GAIN * compression - (PRELOAD_CLOSE_DELTA + HOLD_PRELOAD_EXTRA)
                    jaw_des = clamp(jaw_des, jaw_lo, jaw_hi)
                    jaw_hold_pos = jaw_des
                    contact_hold = True
                    apply_gripper_hold_torque(robot_id, joint_name_to_idx, mimic_map,
                                              JAW_JOINT_NAME, jaw_des,
                                              kp=HOLD_KP, kd=HOLD_KD,
                                              max_force=HOLD_MAX_FORCE_CONTACT,
                                              closing_bias=HOLD_CLOSING_BIAS_CONTACT)
                elif det.get("centered", False):
                    # 物体在中间但尚未双侧接触：减速靠近，减少一步穿过去
                    apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                                   JAW_JOINT_NAME, CLOSE_SPEED_NEAR, JAW_FORCE_FREE,
                                                   jaw_lo, jaw_hi, JAW_MIN_SAFE)
                else:
                    contact_hold = False
                    apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                                   JAW_JOINT_NAME, (CLOSE_SPEED_NEAR if dmin_contact < PROXIMITY_DIST else CLOSE_SPEED_FREE), JAW_FORCE_FREE,
                                                   jaw_lo, jaw_hi, JAW_MIN_SAFE)
            elif contact_hold and det.get("still_inside", False):
                # 用户没继续按 e，但物体还夹在中间：继续输出保持力矩，维持正压力和摩擦
                compression = float(det.get("compression", 0.0))
                rel_vz = float(obj_linvel[2] - tip_linvel[2])
                if ANTI_SLIP_ENABLE and rel_vz < -SLIP_REL_VZ_THRESH:
                    slip_squeeze = min(SLIP_CLOSE_MAX, slip_squeeze + SLIP_CLOSE_RATE * DT)
                else:
                    slip_squeeze = max(0.0, slip_squeeze - SLIP_RELEASE_RATE * DT)

                jaw_des = jaw_hold_pos + CONTACT_OPEN_RELIEF_GAIN * compression - slip_squeeze
                jaw_des = clamp(jaw_des, jaw_lo, jaw_hi)
                apply_gripper_hold_torque(robot_id, joint_name_to_idx, mimic_map,
                                          JAW_JOINT_NAME, jaw_des,
                                          kp=HOLD_KP, kd=HOLD_KD,
                                          max_force=HOLD_MAX_FORCE_CONTACT,
                                          closing_bias=HOLD_CLOSING_BIAS_CONTACT)
            else:
                contact_hold = False
                slip_squeeze = 0.0
                apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                               JAW_JOINT_NAME, 0.0, JAW_FORCE_FREE,
                                               jaw_lo, jaw_hi, JAW_MIN_SAFE)
                
            # dump_link_collision(robot_id, link_name_to_idx)

            p.stepSimulation()
            step_counter += 1
            if COLLISION_DEBUG_DRAW and (step_counter % COLLISION_DEBUG_REFRESH_EVERY == 0):
                for uid in collision_debug_ids:
                    p.removeUserDebugItem(uid)
                collision_debug_ids = draw_all_collision_shapes(robot_id, lifeTime=0)

    except KeyboardInterrupt:
        pass
    finally:
        for uid in collision_debug_ids:
            try:
                p.removeUserDebugItem(uid)
            except Exception:
                pass
        p.disconnect()


if __name__ == "__main__":
    main()
