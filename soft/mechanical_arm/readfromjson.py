import json
import os
import time
import tempfile
import xml.etree.ElementTree as ET

import pybullet as p
import pybullet_data
import numpy as np

# 目标姿态读取路径

TARGET_PERIOD_S = 0.016  # 16ms 读取一次目标
LOOP_ANIMATION = False
HOLD_LAST_TARGET = True

this_dir = os.path.dirname(os.path.abspath(__file__))
sdf_file = os.path.normpath(os.path.join(this_dir, "dvrk_model/urdf/Classic/PSM1_obj.urdf"))

POSE_SEQ_PATH = os.path.normpath(os.path.join(this_dir, "poses.json"))

print(f"[INFO] Using URDF: {sdf_file}")
URDF_PATH = sdf_file

# package:// 搜索根目录（把 dvrk_model 所在父目录填进来）
PACKAGE_ROOTS = [
    this_dir
]
USE_FIXED_BASE = True
DT = 1.0 / 240.0
DEG2RAD = np.pi / 180.0

# 主链关节（用它们做 IK）
MAIN_CHAIN_JOINT_NAMES = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]

# 末端 tip
TIP_LINK_NAME = "PSM1_tool_tip_link"

# 夹爪控制
JAW_JOINT_NAME = "jaw"
JAW_CLOSED = 0.0
JAW_OPEN = 1.2
# =========================


def resolve_package_uri(uri: str) -> str:
    """Resolve `package://...` URIs to absolute paths using PACKAGE_ROOTS."""
    if not uri.startswith("package://"):
        return uri
    rest = uri[len("package://"):]
    if not rest:
        return uri
    for root in PACKAGE_ROOTS:
        cand = os.path.join(root, rest)
        if os.path.exists(cand):
            return cand
    return uri


def patch_urdf_mesh_paths_to_abs(urdf_abs: str) -> str:
    """Write a temp URDF whose mesh filename= are absolute paths, for PyBullet loading."""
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
    """
    Parse <mimic> tags in URDF.
    Returns:
      mimic_map: child_joint_name -> (parent_joint_name, multiplier, offset)
    """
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


def load_plane_no_fail():
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
    except Exception:
        plane_shape = p.createCollisionShape(p.GEOM_PLANE)
        p.createMultiBody(0, plane_shape)


def set_debug_camera():
    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=35,
        cameraPitch=-25,
        cameraTargetPosition=[-0.25, 0.0, 0.2]
    )


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def get_name_maps(robot_id):
    """Return joint name->index, link name->index, and a list of movable joint indices."""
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
    """
    PyBullet Jacobian uses arrays over DOFs (movable joints) ordered as movable_joint_idxs.
    Build jointIndex -> dofIndex map.
    """
    return {j: k for k, j in enumerate(movable_joint_idxs)}


def _unitfy(v, eps=1e-12):
    n = np.linalg.norm(v)
    if n < eps:
        return None
    return (v / n)


def _get_link_world_pose(robot_id, link_index):
    st = p.getLinkState(robot_id, link_index, computeForwardKinematics=True)
    return (np.array(st[4], dtype=float), np.array(st[5], dtype=float))  # link pose in world


def _get_joint_world_pose(robot_id, joint_index):
    ji = p.getJointInfo(robot_id, joint_index)
    axis_local = np.array(ji[13], dtype=float)
    parent_frame_pos = np.array(ji[14], dtype=float)
    parent_frame_orn = np.array(ji[15], dtype=float)
    parent_index = int(ji[16])
    pP, qP = _get_link_world_pose(robot_id, parent_index)
    pJ, qJ = p.multiplyTransforms(pP.tolist(), qP.tolist(), parent_frame_pos.tolist(), parent_frame_orn.tolist())
    return (np.array(pJ, dtype=float), np.array(qJ, dtype=float), axis_local)


def _axis_local_to_world(robot_id, joint_index):
    pj, qj, axis_local = _get_joint_world_pose(robot_id, joint_index)
    aW = np.array(p.rotateVector(qj.tolist(), axis_local.tolist()), dtype=float)
    aW_u = _unitfy(aW)
    if aW_u is None:
        aW_u = np.array([0.0, 0.0, 1.0], dtype=float)
    return pj, aW_u


def rotmat_to_quat_xyzw(R):
    m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])

    tr = m00 + m11 + m22
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S

    q = np.array([x, y, z, w], dtype=float)
    q = q / (np.linalg.norm(q) + 1e-12)
    if q[3] < 0.0:
        q = -q
    return q


def _build_relative_frame(robot_id, yaw_joint_idx, ins_joint_idx, tip_pos_world, origin):
    """
    Build a relative frame F using:
      z: insertion axis (towards tip)
      x: z cross (-yaw_axis)
      y: z cross x
      origin: wrist link origin (world)
    Returns: (R_WF, q_WF, origin)
    """
    p_ins, a_ins_W = _axis_local_to_world(robot_id, ins_joint_idx)
    _, a_yaw_W = _axis_local_to_world(robot_id, yaw_joint_idx)

    if float(np.dot(a_ins_W, (tip_pos_world - p_ins))) < 0.0:
        a_ins_W = -a_ins_W
    z = _unitfy(a_ins_W)
    if z is None:
        z = np.array([0.0, 0.0, 1.0], dtype=float)

    x = np.cross(z, -a_yaw_W)
    x = _unitfy(x)
    if x is None:
        x = np.array([1.0, 0.0, 0.0], dtype=float)

    y = np.cross(z, x)
    y = _unitfy(y)
    if y is None:
        y = np.array([0.0, 1.0, 0.0], dtype=float)

    R_WF = np.stack([x, y, z], axis=1)
    q_WF = rotmat_to_quat_xyzw(R_WF)
    return R_WF, q_WF, origin


def draw_frame(origin_w, R_WF, axis_len=0.05, life=0.0, line_width=2):
    o = origin_w.tolist()
    x = (origin_w + axis_len * R_WF[:, 0]).tolist()
    y = (origin_w + axis_len * R_WF[:, 1]).tolist()
    z = (origin_w + axis_len * R_WF[:, 2]).tolist()
    p.addUserDebugLine(o, x, [1, 0, 0], lineWidth=line_width, lifeTime=life)
    p.addUserDebugLine(o, y, [0, 1, 0], lineWidth=line_width, lifeTime=life)
    p.addUserDebugLine(o, z, [0, 0, 1], lineWidth=line_width, lifeTime=life)


# =========================
# Lie algebra helpers: log6(SE3)
# =========================
def load_pose_sequence_json(path: str):
    """
    从 JSON 文件读取一段位姿序列。
    """
    # 以 UTF-8 打开 JSON 文件并解析成 Python 对象（通常是 list/dict 的嵌套结构）
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    poses = []
    # 遍历每一个目标位姿条目
    for i, item in enumerate(data):
        # 基本字段校验：必须同时包含位置与姿态四元数
        if "pos" not in item or "quat_xyzw" not in item:
            raise ValueError(f"Pose[{i}] must contain 'pos' and 'quat_xyzw'")

        # 将位置转换为 float 的 numpy 数组，并强制 reshape 成 (3,) 以保证维度正确
        pos = np.array(item["pos"], dtype=float).reshape(3)

        # 将四元数转换为 float 的 numpy 数组，并强制 reshape 成 (4,)
        # 注意：这里假定输入顺序为 (x, y, z, w)，与 PyBullet 的 quaternion 顺序一致
        q = np.array(item["quat_xyzw"], dtype=float).reshape(4)  # xyzw

        # 夹爪目标（可选）。若 JSON 中没有 jaw，则 jaw 为 None，表示不改变当前夹爪状态
        jaw = item.get("jaw", None)
        jaw = float(jaw) if jaw is not None else None

        # 将一帧位姿打包保存
        poses.append({"pos": pos, "quat": q, "jaw": jaw})

    # 防御式检查：避免空序列导致主循环索引错误
    if len(poses) == 0:
        raise ValueError("Pose sequence is empty.")

    print(f"[INFO] loaded {len(poses)} poses from {path}")
    return poses


def quat_normalize_xyzw(q):
    """
    对四元数进行归一化（单位化），并做一个可选的“符号统一”。
    """
    # 强制转换为 float 数组并保证形状为 (4,)
    q = np.array(q, dtype=float).reshape(4)

    # 计算范数（长度）
    n = np.linalg.norm(q)

    # 如果范数过小，说明输入几乎是零向量，无法归一化；返回单位四元数（无旋转）
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

    # 归一化：除以范数
    q = q / n

    # 可选：统一符号，强制 w >= 0
    # 因为 q 与 -q 表示同一姿态，但符号翻转会造成插值/控制的“跳一下”的观感
    if q[3] < 0.0:
        q = -q

    return q


def quat_make_continuous(q, q_prev):
    """
    让四元数序列在时间上“符号连续”（避免 q 与 -q 的等价切换造成跳变）。
    """
    # 如果没有上一帧参考，直接返回当前四元数
    if q_prev is None:
        return q

    # 若点积为负，表示两者方向相反；翻转符号让其更接近上一帧
    if float(np.dot(q, q_prev)) < 0.0:
        return -q

    # 否则保持不变
    return q

def quat_xyzw_to_R(q_xyzw):
    # pybullet returns row-major 9
    m = p.getMatrixFromQuaternion([float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])])
    R = np.array(m, dtype=float).reshape(3, 3)
    return R


def hat3(w):
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array([[0.0, -wz,  wy],
                     [wz,  0.0, -wx],
                     [-wy, wx,  0.0]], dtype=float)


def so3_log(R):
    """
    SO(3) log map: R -> rotation vector w (axis*angle), shape (3,)
    """
    tr = float(np.trace(R))
    cos_th = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    th = float(np.arccos(cos_th))

    if th < 1e-8:
        # small-angle: w ≈ vee( (R-R^T)/2 )
        W = 0.5 * (R - R.T)
        return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)

    # general
    W = (th / (2.0 * np.sin(th))) * (R - R.T)
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)


def se3_log(T):
    """
    SE(3) log map: T -> xi = [v; w] in R^6
    """
    R = T[0:3, 0:3]
    t = T[0:3, 3]

    w = so3_log(R)
    th = float(np.linalg.norm(w))

    if th < 1e-8:
        # V^{-1} ≈ I - 0.5[w]^ + 1/12[w]^2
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

    # solve v from V v = t
    v = np.linalg.solve(V, t)
    return np.concatenate([v, w], axis=0)


def pose_to_T(pos, quat_xyzw):
    R = quat_xyzw_to_R(quat_xyzw)
    T = np.eye(4, dtype=float)
    T[0:3, 0:3] = R
    T[0:3, 3] = np.array(pos, dtype=float).reshape(3)
    return T


def clamp_rotation_error_R(R_err, theta_max_rad):
    """
    Clamp rotation error R_err so that its angle <= theta_max_rad.
    Keep the same rotation axis.
    """
    # angle from trace
    tr = float(np.trace(R_err))
    cos_th = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    th = float(np.arccos(cos_th))

    if th < 1e-12 or th <= theta_max_rad:
        return R_err, th  # no need clamp

    # rotation axis from skew part
    # for general th (not near pi), axis is well-defined:
    skew = (R_err - R_err.T) / (2.0 * np.sin(th))
    u = np.array([skew[2,1], skew[0,2], skew[1,0]], dtype=float)
    u = u / (np.linalg.norm(u) + 1e-12)

    th_c = theta_max_rad

    # Rodrigues: R = I + sin(th) [u] + (1-cos(th)) [u]^2
    u_hat = hat3(u)
    R_c = np.eye(3) + np.sin(th_c) * u_hat + (1.0 - np.cos(th_c)) * (u_hat @ u_hat)
    return R_c, th_c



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

    p.setPhysicsEngineParameter(
        fixedTimeStep=DT,
        numSolverIterations=300,
        numSubSteps=8,
        erp=0.2,
        contactERP=0.2,
        frictionERP=0.2,
    )

    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

    load_plane_no_fail()

    flags = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_MAINTAIN_LINK_ORDER
    robot_id = p.loadURDF(patched_urdf, useFixedBase=USE_FIXED_BASE, flags=flags)

    set_debug_camera()

    joint_name_to_idx, link_name_to_idx, movable_joint_idxs = get_name_maps(robot_id)
    ik_index_map = build_ik_index_map(movable_joint_idxs)

    if TIP_LINK_NAME not in link_name_to_idx:
        raise RuntimeError(
            f"TIP_LINK_NAME='{TIP_LINK_NAME}' not found. Available link names include: "
            f"{list(link_name_to_idx.keys())[:30]} ..."
        )
    tip_idx = link_name_to_idx[TIP_LINK_NAME]
    print(f"[INFO] tip link = {TIP_LINK_NAME}, joint index = {tip_idx}")

    main_joint_idxs = []
    for n in MAIN_CHAIN_JOINT_NAMES:
        if n not in joint_name_to_idx:
            raise RuntimeError(
                f"Main joint '{n}' not found. Available joints include: "
                f"{list(joint_name_to_idx.keys())[:40]} ..."
            )
        main_joint_idxs.append(joint_name_to_idx[n])
    print("[INFO] MAIN CHAIN:", list(zip(MAIN_CHAIN_JOINT_NAMES, main_joint_idxs)))

    yaw_joint_idx = joint_name_to_idx["yaw"]
    ins_joint_idx = joint_name_to_idx["insertion"]
    wrist_link_idx = link_name_to_idx["PSM1_tool_wrist_link"]

    if JAW_JOINT_NAME not in joint_name_to_idx:
        raise RuntimeError(
            f"Jaw joint '{JAW_JOINT_NAME}' not found. Available joints include: "
            f"{list(joint_name_to_idx.keys())[:60]} ..."
        )
    jaw_idx = joint_name_to_idx[JAW_JOINT_NAME]
    jaw_info = p.getJointInfo(robot_id, jaw_idx)
    jaw_lo, jaw_hi = float(jaw_info[8]), float(jaw_info[9])
    print(f"[INFO] jaw joint index={jaw_idx}, limits=[{jaw_lo:.4f}, {jaw_hi:.4f}]")

    # disable default motors
    for j in range(p.getNumJoints(robot_id)):
        p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, force=0)

    # stabilize all movable joints
    for j in movable_joint_idxs:
        p.setJointMotorControl2(
            robot_id, j,
            p.POSITION_CONTROL,
            targetPosition=p.getJointState(robot_id, j)[0],
            positionGain=0.4,
            velocityGain=1.0,
            force=600,
            maxVelocity=10.0
        )

    poses = load_pose_sequence_json(POSE_SEQ_PATH)
    pose_idx = 0

    # 当前目标（保持到下一次 16ms 更新）
    tgt_tip = poses[0]["pos"].tolist()
    q_des_W = quat_normalize_xyzw(poses[0]["quat"]).tolist()

    prev_qW = np.array(q_des_W, dtype=float)

    # 下一次读取目标的墙钟时间点
    next_target_time = time.perf_counter() + TARGET_PERIOD_S

    print("✅ Running (log6 pose error + DLS IK). Drag sliders to move TIP pose (xyz + rpy@F). Press 'q' to toggle gripper.")

    IK_DIVIDER = 1  # 240Hz IK
    ik_counter = 0
    cmd_cached = None

    main_dof_cols = [ik_index_map[j] for j in main_joint_idxs]

    gripper_open = False
    jaw_target = clamp(JAW_CLOSED, jaw_lo, jaw_hi)

    # gains (like K_ee in the paper), and DLS damping，误差加权重
    K = np.diag([0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
    lam = 1e-2   # 阻尼，求解Jacobian逆的时候用到,避免奇异值,更稳
    # 关节加权重，优先动哪些关节
    alpha = np.diag([0.5, 0.5, 0.5, 1.0, 1.0, 1.0])

    try:
        while True:
            # keyboard (q toggle)
            keys = p.getKeyboardEvents()
            if ord('q') in keys and (keys[ord('q')] & p.KEY_WAS_TRIGGERED):
                gripper_open = not gripper_open
                jaw_target = JAW_OPEN if gripper_open else JAW_CLOSED
                jaw_target = clamp(jaw_target, jaw_lo, jaw_hi)
                print(f"[KEY] q -> gripper {'OPEN' if gripper_open else 'CLOSED'} (jaw={jaw_target:.4f})")


    # ===== 每 16ms 更新一次目标位姿（目标在两次更新间保持不变）=====
            now = time.perf_counter()
            if now >= next_target_time:
                # 如果程序卡顿，可能跨过多个 16ms，做 catch-up
                while now >= next_target_time:
                    pose_idx += 1
                    if pose_idx >= len(poses):
                        if LOOP_ANIMATION:
                            pose_idx = 0
                        else:
                            if HOLD_LAST_TARGET:
                                pose_idx = len(poses) - 1
                            else:
                                print("[INFO] target sequence finished.")
                                raise KeyboardInterrupt
                    next_target_time += TARGET_PERIOD_S

                cur = poses[pose_idx]
                tgt_tip = cur["pos"].tolist()

                qW = quat_normalize_xyzw(cur["quat"])
                qW = quat_make_continuous(qW, prev_qW)
                prev_qW = qW.copy()
                q_des_W = qW.tolist()

                # 可选：这一帧给了 jaw，就更新 jaw_target
                if cur["jaw"] is not None:
                    jaw_target = clamp(float(cur["jaw"]), jaw_lo, jaw_hi)
            #画目标十字
            x, y, z = tgt_tip
            p.addUserDebugLine([x - 0.02, y, z], [x + 0.02, y, z], [1, 0, 0], 2, 0.1)
            p.addUserDebugLine([x, y - 0.02, z], [x, y + 0.02, z], [1, 0, 0], 2, 0.1)
            p.addUserDebugLine([x, y, z - 0.02], [x, y, z + 0.02], [1, 0, 0], 2, 0.1)
            # IK solve
            ik_counter += 1
            if ik_counter % IK_DIVIDER == 0 or cmd_cached is None:
                q_dof = [p.getJointState(robot_id, j)[0] for j in movable_joint_idxs]
                zero_dof = [0.0] * len(q_dof)
                q_all = [p.getJointState(robot_id, j)[0] for j in range(p.getNumJoints(robot_id))]

                # current tip pose (world)
                tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
                tip_pos = np.array(tip_state[4], dtype=float)
                tip_quat_W = np.array(tip_state[5], dtype=float)


                # SE(3) error: e = log6(T_des * inv(T_act)) in WORLD frame
                T_act = pose_to_T(tip_pos, tip_quat_W)
                T_des = pose_to_T(np.array(tgt_tip, dtype=float), np.array(q_des_W, dtype=float))

                T_err = T_des @ np.linalg.inv(T_act)
                e = se3_log(T_err).reshape(6, 1)
                # e = (K @ e)  # gain/weight like K_ee


                # Jacobian at tip origin (world): [Jv; Jw]
                Jt_lin, Jt_ang = p.calculateJacobian(robot_id, tip_idx, [0, 0, 0], q_dof, zero_dof, zero_dof)
                Jv = np.array([[Jt_lin[r][c] for c in main_dof_cols] for r in range(3)], dtype=float)
                Jw = np.array([[Jt_ang[r][c] for c in main_dof_cols] for r in range(3)], dtype=float)
                J = np.vstack([Jv, Jw])  # 6x6

                # DLS step: dq = (J^T J + λI)^-1 J^T e
                dq = np.linalg.solve(J.T @ J + lam * np.eye(6), J.T @ e).reshape(6)
                dq = alpha @ dq

                # pybullet自带IK
                # dq = p.calculateInverseKinematics(
                #     robot_id,
                #     tip_idx,
                #     targetPosition=tgt_tip,
                #     targetOrientation=q_des_W,
                #     lowerLimits=lower_limits,
                #     upperLimits=upper_limits,
                #     jointRanges=joint_ranges,
                #     restPoses=rest_poses,
                #     jointDamping=joint_damping,
                #     maxNumIterations=50,
                #     residualThreshold=1e-4,
                # )

                cmd_cached = {}
                for k, name in enumerate(MAIN_CHAIN_JOINT_NAMES):
                    jidx = main_joint_idxs[k]
                    cmd_cached[name] = float(q_all[jidx] + dq[k])

            cmd = dict(cmd_cached)

            # jaw command
            cmd[JAW_JOINT_NAME] = float(jaw_target)

            # mimic joints: child = parent * mult + offset
            for child, (parent, mult, offs) in mimic_map.items():
                if parent in cmd:
                    cmd[child] = cmd[parent] * mult + offs

            # apply joint controls
            for jname, qdes in cmd.items():
                if jname not in joint_name_to_idx:
                    continue
                jidx = joint_name_to_idx[jname]
                info = p.getJointInfo(robot_id, jidx)
                jtype = info[2]
                lo, hi = float(info[8]), float(info[9])

                if lo <= hi and (jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC)):
                    qdes = clamp(qdes, lo, hi)

                if jtype == p.JOINT_PRISMATIC:
                    p.setJointMotorControl2(
                        robot_id, jidx,
                        p.POSITION_CONTROL,
                        targetPosition=qdes,
                        positionGain=0.2,
                        velocityGain=1.2,
                        force=600,
                        maxVelocity=0.5
                    )
                elif jtype == p.JOINT_REVOLUTE:
                    p.setJointMotorControl2(
                        robot_id, jidx,
                        p.POSITION_CONTROL,
                        targetPosition=qdes,
                        positionGain=0.25,
                        velocityGain=2.0,
                        force=600,
                        maxVelocity=2.0
                    )

            p.stepSimulation()

    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
