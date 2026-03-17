import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import time
import numpy as np
import pybullet as p


# =========================================================
# 0) 全局配置区
# =========================================================

DT = 1.0 / 240.0
S = 10.0
DEG2RAD = np.pi / 180.0

this_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.normpath(os.path.join(this_dir, "../assets"))
URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_box.urdf"))
PACKAGE_ROOTS = [assets_dir]

USE_FIXED_BASE = True
URDF_FLAGS = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_MAINTAIN_LINK_ORDER

MAIN_CHAIN_JOINT_NAMES = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]
TIP_LINK_NAME = "PSM1_tool_tip_link"

JAW_JOINT_NAME = "jaw"

IK_POS_JOINT_NAMES = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]
POSTURE_JOINTS = []  # (unused) IK now controls all 6 joints

KEY_SPEED = 0.005 * S
KEY_FAST_MUL = 3.0

# ====== 速度控制参数 ======
REV_VEL_KP = 6.0      # revolute: rad/s per rad
PRI_VEL_KP = 6.0      # prismatic: m/s per m

# 限制最大速度
REV_MAX_VEL = 6.0     # rad/s
PRI_MAX_VEL = 1.0     # m/s

# 力/力矩上限
REV_FORCE = 20000
PRI_FORCE = 200

# 夹爪速度控制的力（夹紧能力）
JAW_FORCE = 80

# 夹爪最小安全开口（防止两侧交叉）
JAW_MIN_SAFE = 0.05


PHYSICS_PARAM = dict(
    fixedTimeStep=DT,
    numSolverIterations=80,
    numSubSteps=8,
    erp=0.2,
    contactERP=0.2,
    frictionERP=0.2,
)


# =========================================================
# 1) 小工具
# =========================================================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _normalize_vec(v, eps=1e-12):
    v = np.array(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / n



# =========================================================
# 1.2) SE(3) / Lie algebra helpers (for 6D pose IK)
# =========================================================

def quat_xyzw_to_R(q_xyzw):
    """xyzw quaternion -> 3x3 rotation matrix"""
    m = p.getMatrixFromQuaternion([float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])])
    return np.array(m, dtype=float).reshape(3, 3)

def hat3(w):
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array([[0.0, -wz,  wy],
                     [wz,  0.0, -wx],
                     [-wy, wx,  0.0]], dtype=float)

def so3_log(R):
    """SO(3) log: R -> rotation vector w (axis*angle), shape (3,)"""
    tr = float(np.trace(R))
    cos_th = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    th = float(np.arccos(cos_th))

    if th < 1e-8:
        W = 0.5 * (R - R.T)
        return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)

    W = (th / (2.0 * np.sin(th))) * (R - R.T)
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)

def se3_log(T):
    """SE(3) log: T -> xi=[v; w] in R^6"""
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    w = so3_log(R)
    th = float(np.linalg.norm(w))

    if th < 1e-8:
        w_hat = hat3(w)
        V_inv = np.eye(3) - 0.5 * w_hat + (1.0 / 12.0) * (w_hat @ w_hat)
        v = V_inv @ t
        return np.concatenate([v, w], axis=0)

    w_hat = hat3(w)
    th2 = th * th
    A = np.sin(th) / th
    B = (1.0 - np.cos(th)) / th2
    C = (1.0 - A) / th2
    V = np.eye(3) + B * w_hat + C * (w_hat @ w_hat)
    v = np.linalg.solve(V, t)
    return np.concatenate([v, w], axis=0)

def pose_to_T(pos, quat_xyzw):
    R = quat_xyzw_to_R(quat_xyzw)
    T = np.eye(4, dtype=float)
    T[0:3, 0:3] = R
    T[0:3, 3] = np.array(pos, dtype=float).reshape(3)
    return T


# =========================================================
# 1.5) 【新增】从 URDF collision BOX 读取并画棱线（ee1/ee2）
# =========================================================

# 12 条棱，角点索引顺序固定
BOX_EDGE_IDXS = [
    (0, 1), (1, 3), (3, 2), (2, 0),  # bottom
    (4, 5), (5, 7), (7, 6), (6, 4),  # top
    (0, 4), (1, 5), (2, 6), (3, 7)   # vertical
]

def quat_to_mat(q):
    """四元数 -> 3x3 旋转矩阵"""
    return np.array(p.getMatrixFromQuaternion(q), dtype=np.float64).reshape(3, 3)

def tf_mul(pos_a, orn_a, pos_b, orn_b):
    """
    组合两个刚体变换：T = Ta * Tb
    输入/输出都是 (pos, orn)
    """
    pa = np.array(pos_a, dtype=np.float64)
    pb = np.array(pos_b, dtype=np.float64)
    Ra = quat_to_mat(orn_a)
    p_out = pa + Ra @ pb
    orn_out = p.multiplyTransforms([0, 0, 0], orn_a, [0, 0, 0], orn_b)[1]
    return p_out.tolist(), orn_out

def tf_apply(pos, orn, pts_local):
    """把局部点 (N,3) 通过 (pos,orn) 变换到 world"""
    R = quat_to_mat(orn)
    pos = np.array(pos, dtype=np.float64)
    return (pts_local @ R.T) + pos

def box_corners_from_half_extents(half_extents):
    """half_extents=(hx,hy,hz) -> 8 corners in collision local frame"""
    hx, hy, hz = half_extents
    return np.array([
        [-hx, -hy, -hz],
        [ hx, -hy, -hz],
        [-hx,  hy, -hz],
        [ hx,  hy, -hz],
        [-hx, -hy,  hz],
        [ hx, -hy,  hz],
        [-hx,  hy,  hz],
        [ hx,  hy,  hz],
    ], dtype=np.float64)

def get_link_world_tf(body_id, link_idx):
    """
    返回 link 坐标系在 world 下的 (pos, orn)
    link_idx=-1 表示 base
    """
    if link_idx == -1:
        return p.getBasePositionAndOrientation(body_id)
    ls = p.getLinkState(body_id, link_idx, computeForwardKinematics=True)
    return ls[4], ls[5]

def extract_urdf_box_collisions_via_bullet(body_id, link_idx):
    """
    从 Bullet 里读取该 link 的 collision shapes，筛出 GEOM_BOX
    返回 list: {half_extents, local_pos, local_orn}
    - half_extents 是 Bullet 返回的(=URDF box size / 2)，不涉及 CBB
    - local_pos/local_orn 对应 URDF collision origin
    """
    out = []
    for sd in p.getCollisionShapeData(body_id, link_idx):
        geom_type = sd[2]
        dims      = sd[3]   # for BOX: (hx,hy,hz)
        local_pos = sd[5]
        local_orn = sd[6]
        if geom_type == p.GEOM_BOX:
            out.append({"half_extents": dims, "local_pos": local_pos, "local_orn": local_orn})
    return out

def init_ee_boxes_wireframes(robot_id, ee_link_indices, color=(1, 0, 0), width=2.0):
    """
    只对 ee1/ee2 这两个 link：
    - 读取 URDF collision 的 box
    - 画 12 条棱线并缓存 line ids
    - 打印 box 的全尺寸 L/W/H = 2*half_extents
    """
    cache = []
    for link_idx in ee_link_indices:
        boxes = extract_urdf_box_collisions_via_bullet(robot_id, link_idx)
        if not boxes:
            print(f"[URDF-BOX] link={link_idx} has NO GEOM_BOX collision.")
        for b in boxes:
            hx, hy, hz = b["half_extents"]
            print(f"[URDF-BOX] link={link_idx} size(L,W,H)=({2*hx:.6g}, {2*hy:.6g}, {2*hz:.6g})")

            corners_local = box_corners_from_half_extents(b["half_extents"])

            w_pos_link, w_orn_link = get_link_world_tf(robot_id, link_idx)
            w_pos_col, w_orn_col = tf_mul(w_pos_link, w_orn_link, b["local_pos"], b["local_orn"])
            corners_world = tf_apply(w_pos_col, w_orn_col, corners_local)

            line_ids = []
            for i, j in BOX_EDGE_IDXS:
                a = corners_world[i].tolist()
                c = corners_world[j].tolist()
                lid = p.addUserDebugLine(a, c, lineColorRGB=color, lineWidth=width, lifeTime=0)
                line_ids.append(lid)

            cache.append({"link_idx": link_idx, "box": b, "line_ids": line_ids})
    return cache

def update_ee_boxes_wireframes(robot_id, cache, color=(1, 0, 0), width=2.0):
    """每帧更新 ee1/ee2 的线框（replace），不新增线段"""
    for item in cache:
        link_idx = item["link_idx"]
        b = item["box"]
        line_ids = item["line_ids"]

        corners_local = box_corners_from_half_extents(b["half_extents"])

        w_pos_link, w_orn_link = get_link_world_tf(robot_id, link_idx)
        w_pos_col, w_orn_col = tf_mul(w_pos_link, w_orn_link, b["local_pos"], b["local_orn"])
        corners_world = tf_apply(w_pos_col, w_orn_col, corners_local)

        for k, (i, j) in enumerate(BOX_EDGE_IDXS):
            a = corners_world[i].tolist()
            c = corners_world[j].tolist()
            p.addUserDebugLine(
                a, c,
                lineColorRGB=color,
                lineWidth=width,
                lifeTime=0,
                replaceItemUniqueId=line_ids[k]
            )


# =========================================================
# 2) 相机
# =========================================================

def set_camera_from_pose(cam_pos_world, cam_forward_world, cam_up_world=(0, 0, 1), target_dist=1.0):
    cam_pos = np.array(cam_pos_world, dtype=float).reshape(3)
    fwd = _normalize_vec(cam_forward_world)
    up = _normalize_vec(cam_up_world)

    if abs(float(np.dot(fwd, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0], dtype=float)
        if abs(float(np.dot(fwd, up))) > 0.999:
            up = np.array([1.0, 0.0, 0.0], dtype=float)

    target = cam_pos + float(target_dist) * fwd
    fx, fy, fz = float(fwd[0]), float(fwd[1]), float(fwd[2])
    yaw = np.degrees(np.arctan2(fy, fx))
    pitch = np.degrees(np.arcsin(np.clip(-fz, -1.0, 1.0)))
    distance = float(np.linalg.norm(cam_pos - target))
    p.resetDebugVisualizerCamera(distance, yaw, pitch, target.tolist())


# =========================================================
# 3) 键盘 -> 目标点速度（world）
# =========================================================

def keys_to_target_velocity_world(keys, base_speed=0.03, fast_mul=3.0):
    def down(k):
        return (k in keys) and (keys[k] & p.KEY_IS_DOWN)

    speed = base_speed
    if (p.B3G_SHIFT in keys) and (keys[p.B3G_SHIFT] & p.KEY_IS_DOWN):
        speed *= fast_mul

    vx = vy = vz = 0.0
    if down(p.B3G_UP_ARROW):    vx += speed
    if down(p.B3G_DOWN_ARROW):  vx -= speed
    if down(p.B3G_RIGHT_ARROW): vy += speed
    if down(p.B3G_LEFT_ARROW):  vy -= speed
    if down(p.B3G_SPACE):     vz += speed
    if down(p.B3G_ALT):   vz -= speed

    return np.array([vx, vy, vz], dtype=float)


# =========================================================
# 4) URDF patch + mimic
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
    tree = ET.parse(urdf_abs)
    root = tree.getroot()

    missing = []
    replaced = 0

    for mesh_tag in root.iter("mesh"):
        fn = mesh_tag.get("filename")
        if not fn:
            continue

        fn2 = resolve_package_uri(fn)
        if not os.path.isabs(fn2):
            fn2 = os.path.join(os.path.dirname(urdf_abs), fn2)

        abs_path = os.path.abspath(fn2)
        if not os.path.exists(abs_path):
            missing.append(fn)
            continue

        mesh_tag.set("filename", abs_path)
        replaced += 1

    out_dir = os.path.join(tempfile.gettempdir(), "dvrk_pybullet_patched_abs")
    os.makedirs(out_dir, exist_ok=True)
    patched = os.path.join(out_dir, os.path.basename(urdf_abs).replace(".urdf", "_absmesh.urdf"))
    tree.write(patched)

    print("[INFO] patched urdf:", patched)
    print("[INFO] mesh replaced:", replaced)
    if missing:
        print("[WARN] missing mesh files (first 10):")
        for m in missing[:10]:
            print("  -", m)
        print("[HINT] PACKAGE_ROOTS 需要包含 dvrk_model 所在的父目录。")
    return patched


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

    print("[INFO] mimic joints:", len(mimic_map))
    return mimic_map


# =========================================================
# 5) Name maps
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

        jtype = info[2]
        if jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            movable_joint_idxs.append(j)

    return joint_name_to_idx, link_name_to_idx, movable_joint_idxs


def build_ik_index_map(movable_joint_idxs):
    return {j: k for k, j in enumerate(movable_joint_idxs)}


# =========================================================
# 7) 控制：全部速度控制
# =========================================================

def build_cmd_with_mimic(cmd_base, mimic_map):
    cmd = dict(cmd_base)
    for child, (parent, mult, offs) in mimic_map.items():
        if parent in cmd:
            cmd[child] = cmd[parent] * mult + offs
    return cmd


def compute_mult_to_jaw(jname: str, mimic_map: dict, jaw_name: str):
    """vel(child)=vel(jaw)*mult_to_jaw（offset不影响速度）"""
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
            v = PRI_VEL_KP * err
            v = clamp(v, -PRI_MAX_VEL, PRI_MAX_VEL)
            p.setJointMotorControl2(
                robot_id, jidx,
                p.VELOCITY_CONTROL,
                targetVelocity=float(v),
                force=float(PRI_FORCE)
            )
        elif jtype == p.JOINT_REVOLUTE:
            v = REV_VEL_KP * err
            v = clamp(v, -REV_MAX_VEL, REV_MAX_VEL)
            p.setJointMotorControl2(
                robot_id, jidx,
                p.VELOCITY_CONTROL,
                targetVelocity=float(v),
                force=float(REV_FORCE)
            )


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

    p.setJointMotorControl2(
        robot_id, jaw_idx,
        p.VELOCITY_CONTROL,
        targetVelocity=float(jaw_vel_cmd),
        force=float(jaw_force)
    )

    for child_name in mimic_map.keys():
        if child_name not in joint_name_to_idx:
            continue
        mult_to_jaw = compute_mult_to_jaw(child_name, mimic_map, jaw_name)
        if mult_to_jaw is None:
            continue
        child_idx = joint_name_to_idx[child_name]
        p.setJointMotorControl2(
            robot_id, child_idx,
            p.VELOCITY_CONTROL,
            targetVelocity=float(jaw_vel_cmd * mult_to_jaw),
            force=float(jaw_force)
        )


# =========================================================
# 8) 主程序
# =========================================================

def main():
    # ---- URDF patch + mimic ----
    urdf_abs = os.path.abspath(URDF_PATH)
    if not os.path.exists(urdf_abs):
        raise FileNotFoundError(f"URDF not found: {urdf_abs}")

    patched_urdf = patch_urdf_mesh_paths_to_abs(urdf_abs)
    mimic_map = parse_mimic_map(patched_urdf)

    # ---- Bullet init ----
    p.connect(p.GUI)
    p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)
    p.setPhysicsEngineParameter(**PHYSICS_PARAM)

    # ---- Camera ----
    set_camera_from_pose(
        cam_pos_world=[-0.2, 1.0, 0.0],
        cam_forward_world=[0.0, -1.0, 0.0],
        target_dist=1.0
    )

    # ---- Load assets ----
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from assets import getDataPath
    p.setAdditionalSearchPath(getDataPath())

    planeId = p.loadURDF("plane.urdf", basePosition=[0.0, 0.0, 0.0])
    objectId = p.loadURDF("cube.urdf", basePosition=[-2.5, 0.0, 0.0], globalScaling=0.03)

    # ---- Load robot ----
    robot_id = p.loadURDF(
        patched_urdf,
        useFixedBase=USE_FIXED_BASE,
        flags=URDF_FLAGS,
        globalScaling=S
    )

    # ---- maps ----
    joint_name_to_idx, link_name_to_idx, movable_joint_idxs = get_name_maps(robot_id)
    ik_index_map = build_ik_index_map(movable_joint_idxs)

    if TIP_LINK_NAME not in link_name_to_idx:
        raise RuntimeError(f"TIP_LINK_NAME='{TIP_LINK_NAME}' not found.")
    tip_idx = link_name_to_idx[TIP_LINK_NAME]
    print(f"[INFO] tip link = {TIP_LINK_NAME}, joint index = {tip_idx}")

    # 主链关节 idx
    main_joint_idxs = []
    for n in MAIN_CHAIN_JOINT_NAMES:
        if n not in joint_name_to_idx:
            raise RuntimeError(f"Main joint '{n}' not found.")
        main_joint_idxs.append(joint_name_to_idx[n])

    # jaw limit
    if JAW_JOINT_NAME not in joint_name_to_idx:
        raise RuntimeError(f"Jaw joint '{JAW_JOINT_NAME}' not found.")
    jaw_idx = joint_name_to_idx[JAW_JOINT_NAME]
    jaw_info = p.getJointInfo(robot_id, jaw_idx)
    jaw_lo, jaw_hi = float(jaw_info[8]), float(jaw_info[9])
    print(f"[INFO] jaw joint index={jaw_idx}, limits=[{jaw_lo:.4f}, {jaw_hi:.4f}]")

    # ---- dynamics ----
    p.changeDynamics(planeId, -1,
                     lateralFriction=3.0,
                     spinningFriction=0.2,
                     rollingFriction=0.3,
                     restitution=0.0)

    p.changeDynamics(objectId, -1,
                     lateralFriction=3.0,
                     spinningFriction=0.3,
                     rollingFriction=0.3,
                     restitution=0.0,
                     linearDamping=0.2,
                     angularDamping=0.4,
                     contactStiffness=1e4,
                     contactDamping=5e2)

    # 末端两侧夹爪 link index
    ee1 = link_name_to_idx.get("PSM1_tool_wrist_sca_ee_link_1", None)
    ee2 = link_name_to_idx.get("PSM1_tool_wrist_sca_ee_link_2", None)

    if ee1 is not None:
        p.changeDynamics(robot_id, ee1,
                         lateralFriction=4.0,
                         spinningFriction=0.4,
                         rollingFriction=0.2,
                         restitution=0.0,
                         contactStiffness=2e4,
                         contactDamping=1e3)
    if ee2 is not None:
        p.changeDynamics(robot_id, ee2,
                         lateralFriction=4.0,
                         spinningFriction=0.4,
                         rollingFriction=0.2,
                         restitution=0.0,
                         contactStiffness=2e4,
                         contactDamping=1e3)

    # =====================================================
    # 【新增】wire_cache 初始化：只画 ee1 和 ee2 的 URDF collision BOX
    # =====================================================
    ee_links = []
    if ee1 is not None: ee_links.append(ee1)
    if ee2 is not None: ee_links.append(ee2)

    wire_cache = init_ee_boxes_wireframes(
        robot_id,
        ee_links,
        color=(1, 0, 0),
        width=2.0
    )

    # ---- UI sliders ----
    tr = p.addUserDebugParameter("target_roll",  -130, 130, 0.0)
    tp_ = p.addUserDebugParameter("target_pitch", -90, 90, 0.0)
    ty_ = p.addUserDebugParameter("target_yaw",   -80, 80, 0.0)

    jaw_vel_sl = p.addUserDebugParameter("jaw_vel_cmd", -2.0, 2.0, 0.0)

    # ---- 全部关节先关闭默认 motor ----
    for j in range(p.getNumJoints(robot_id)):
        p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, force=0)

    # 识别 gripper 系列关节（jaw + jaw驱动的 mimic）
    gripper_joint_names = set([JAW_JOINT_NAME])
    for child_name in mimic_map.keys():
        if compute_mult_to_jaw(child_name, mimic_map, JAW_JOINT_NAME) is not None:
            gripper_joint_names.add(child_name)

    # 让 gripper 系列先以 0 速度持有（避免刚启动乱跳）
    for name in gripper_joint_names:
        if name in joint_name_to_idx:
            p.setJointMotorControl2(robot_id, joint_name_to_idx[name],
                                    p.VELOCITY_CONTROL, targetVelocity=0.0, force=JAW_FORCE)

    # ---- 控制状态 ----
    INITIAL_TIP_POS = np.array([-2.5, 0.0, 2], dtype=float)
    tgt_tip = INITIAL_TIP_POS

    IK_DIVIDER = 1
    ik_counter = 0
    cmd_cached = None

    # IK：dof 列
    ik_pos_joint_idxs = [joint_name_to_idx[n] for n in IK_POS_JOINT_NAMES]
    ik_pos_dof_cols = [ik_index_map[j] for j in ik_pos_joint_idxs]

    posture_hold = {}  # (unused)
    INS_NAME = "insertion"

    jaw_paused = False

    print("✅ Running.")
    print("  - Arrow/PgUp/PgDn move target point (IK mode)")
    print("  - Slider jaw_vel_cmd in [-2,2] controls gripper velocity")
    print("  - q/e (hold) overrides slider sign (open/close) with |slider| magnitude")
    print("  - Space pause/resume gripper velocity")
    print("  - r reset target point")

    # 可选：忽略某些 link 之间的碰撞
    p.setCollisionFilterPair(robot_id, robot_id, 9, 10, 0)
    lam = 1e-2
    alpha = np.diag([0.5, 0.5, 0.5, 1.0, 1.0, 1.0])

    try:
        while True:
            keys = p.getKeyboardEvents()
            # ---- Space：夹爪暂停/恢复 ----
            if (p.B3G_SPACE in keys) and (keys[p.B3G_SPACE] & p.KEY_WAS_TRIGGERED):
                jaw_paused = not jaw_paused
                print("[KEY] Space ->", "PAUSE gripper vel" if jaw_paused else "RESUME gripper vel")

            # ---- r：重置目标点 ----
            if ord('r') in keys and (keys[ord('r')] & p.KEY_WAS_TRIGGERED):
                tgt_tip = INITIAL_TIP_POS
                print("[KEY] r -> reset target point to (-2,0,0)")

            # =====================================================
            # 1) IK/FK：算出“期望关节位置 cmd_cached”
            # =====================================================
            if True:
                v_world = keys_to_target_velocity_world(keys, base_speed=KEY_SPEED, fast_mul=KEY_FAST_MUL)
                tgt_tip = tgt_tip + v_world * DT

                # 姿态滑杆（保留 UI，不进 IK）
                roll_deg  = p.readUserDebugParameter(tr)
                pitch_deg = p.readUserDebugParameter(tp_)
                yaw_deg   = p.readUserDebugParameter(ty_)
                _tgt_rpy = [yaw_deg * DEG2RAD, pitch_deg * DEG2RAD, roll_deg * DEG2RAD]
                _tgt_quat_W = p.getQuaternionFromEuler(_tgt_rpy)

                ik_counter += 1
                if (ik_counter % IK_DIVIDER == 0) or (cmd_cached is None):
                    q_dof = [p.getJointState(robot_id, j)[0] for j in movable_joint_idxs]
                    zero_dof = [0.0] * len(q_dof)
                    q_all = [p.getJointState(robot_id, j)[0] for j in range(p.getNumJoints(robot_id))]

                    tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
                    tip_pos = np.array(tip_state[4], dtype=float)
                    tip_quat_W = np.array(tip_state[5], dtype=float)

                    # 目标位姿：位置 tgt_tip + 姿态 _tgt_quat_W（来自 UI sliders）
                    T_act = pose_to_T(tip_pos, tip_quat_W)
                    T_des = pose_to_T(np.array(tgt_tip, dtype=float), np.array(_tgt_quat_W, dtype=float))

                    # 6D pose error in WORLD: e = log6(T_des * inv(T_act))
                    T_err = T_des @ np.linalg.inv(T_act)
                    e6 = se3_log(T_err).reshape(6, 1)

                    # full Jacobian: J = [Jv; Jw], each 3x6, for the 6 main joints
                    Jt_lin, Jt_ang = p.calculateJacobian(
                        robot_id, tip_idx, [0, 0, 0],
                        q_dof, zero_dof, zero_dof
                    )
                    Jv = np.array([[Jt_lin[r][c] for c in ik_pos_dof_cols] for r in range(3)], dtype=float)
                    Jw = np.array([[Jt_ang[r][c] for c in ik_pos_dof_cols] for r in range(3)], dtype=float)
                    J = np.vstack([Jv, Jw])  # 6x6

                    # DLS: dq = (J^T J + lam I)^-1 J^T e
                    dq6 = np.linalg.solve(J.T @ J + lam * np.eye(6), J.T @ e6).reshape(6)
                    dq6 = (alpha @ dq6)
                    dq6 = 0.5 * dq6  # step scale (keep your original feel)

                    cmd_cached = {}
                    for k, name in enumerate(IK_POS_JOINT_NAMES):
                        jidx = joint_name_to_idx[name]
                        cmd_cached[name] = float(q_all[jidx] + dq6[k])
            if cmd_cached is None:
                cmd_cached = {}

            # =====================================================
            # 3) 全部速度控制
            # =====================================================
            qdes = build_cmd_with_mimic(dict(cmd_cached), mimic_map)

            apply_all_velocity_tracking(
                robot_id,
                joint_name_to_idx,
                movable_joint_idxs,
                qdes_map=qdes,
                gripper_joint_names=gripper_joint_names,
                ins_name=INS_NAME,
                scale=S
            )

            slider_v = float(p.readUserDebugParameter(jaw_vel_sl))  # [-2,2]
            mag = abs(slider_v)
            if mag < 1e-6:
                mag = 0.25

            if jaw_paused:
                jaw_vel_cmd = 0.0
            else:
                jaw_vel_cmd = slider_v
                if ord('q') in keys and (keys[ord('q')] & p.KEY_IS_DOWN):
                    jaw_vel_cmd = +mag
                if ord('e') in keys and (keys[ord('e')] & p.KEY_IS_DOWN):
                    jaw_vel_cmd = -mag

            apply_gripper_velocity_control(
                robot_id,
                joint_name_to_idx,
                mimic_map,
                jaw_name=JAW_JOINT_NAME,
                jaw_vel_cmd=jaw_vel_cmd,
                jaw_force=JAW_FORCE,
                jaw_lo=jaw_lo,
                jaw_hi=jaw_hi,
                jaw_min_safe=JAW_MIN_SAFE
            )

            # =====================================================
            # 4) step + 更新 ee1/ee2 collision box 的线框
            # =====================================================
            t2 = time.perf_counter()
            p.stepSimulation()
            t3 = time.perf_counter()
            print(f"stepSimulation took {(t3 - t2)*1000:.3f} ms")

            if wire_cache:
                update_ee_boxes_wireframes(robot_id, wire_cache, color=(1, 0, 0), width=2.0)

            # 你的接触 debug
            if ee1 is not None:
                cp = p.getContactPoints(robot_id, objectId, ee1, -1)
                if cp:
                    print("dist ee1:", cp[0][8], "normalF:", cp[0][9])

    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
