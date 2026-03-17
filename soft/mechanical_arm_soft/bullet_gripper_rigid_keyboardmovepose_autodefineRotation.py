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
URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_rigidbody.urdf"))
PACKAGE_ROOTS = [assets_dir]

USE_FIXED_BASE = True
URDF_FLAGS = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_MAINTAIN_LINK_ORDER

MAIN_CHAIN_JOINT_NAMES = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]
TIP_LINK_NAME = "PSM1_tool_tip_link"

JAW_JOINT_NAME = "jaw"

IK_POS_JOINT_NAMES = ["yaw", "pitch", "insertion"]
POSTURE_JOINTS = ["roll", "wrist_pitch", "wrist_yaw"]

KEY_SPEED = 0.005 * S
KEY_FAST_MUL = 3.0

# ====== 速度控制参数 ======
# 主链“位置误差 -> 目标速度”的比例增益（你可再调）
REV_VEL_KP = 6.0      # revolute: rad/s per rad
PRI_VEL_KP = 6.0      # prismatic: m/s per m

# 限制最大速度（避免发疯）
REV_MAX_VEL = 6.0     # rad/s
PRI_MAX_VEL = 1.0     # m/s

# 力/力矩上限
REV_FORCE = 2000
PRI_FORCE = 200

# 夹爪速度控制的力（夹紧能力）
JAW_FORCE = 80

# 夹爪最小安全开口（防止两侧交叉）
# 这个值需要你按模型调：从 0.0 开始逐步增大，比如 0.02, 0.05, 0.1 ...
JAW_MIN_SAFE = 0.05


PHYSICS_PARAM = dict(
    fixedTimeStep=DT,
    numSolverIterations=80,     # 约束求解器迭代的最大次数, 如果提前收敛则可以停止迭代
    numSubSteps=8,              # 每个时间步内的子步数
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
# 6) Debug: 红色十字
# =========================================================

def draw_target_cross(tgt_tip, scale=S, life=0.1):
    x, y, z = float(tgt_tip[0]), float(tgt_tip[1]), float(tgt_tip[2])
    L = 0.02 * scale
    p.addUserDebugLine([x - L, y, z], [x + L, y, z], [1, 0, 0], 2, life)
    p.addUserDebugLine([x, y - L, z], [x, y + L, z], [1, 0, 0], 2, life)
    p.addUserDebugLine([x, y, z - L], [x, y, z + L], [1, 0, 0], 2, life)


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
    """
    对所有“非 gripper”可控关节做：qdes -> v=Kp*(qdes-q) -> VELOCITY_CONTROL
    gripper 系列（jaw 及其 mimic）不在这里控制。
    """
    for jidx in movable_joint_idxs:
        info = p.getJointInfo(robot_id, jidx)
        jname = info[1].decode("utf-8")
        jtype = info[2]

        if jname in gripper_joint_names:
            continue

        # 没给目标就保持当前位置（=0速）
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

    # ---- 真实上下限（URDF）----
    if (jaw_now <= jaw_lo + 1e-6) and (jaw_vel_cmd < 0.0):
        jaw_vel_cmd = 0.0
    if (jaw_now >= jaw_hi - 1e-6) and (jaw_vel_cmd > 0.0):
        jaw_vel_cmd = 0.0

    # ---- 额外安全下限：防止两侧夹爪交叉 ----
    # “合拢”方向：jaw_vel_cmd < 0（你代码里 e 是 -mag）
    if (jaw_now <= jaw_min_safe + 1e-6) and (jaw_vel_cmd < 0.0):
        jaw_vel_cmd = 0.0

    # jaw
    p.setJointMotorControl2(
        robot_id, jaw_idx,
        p.VELOCITY_CONTROL,
        targetVelocity=float(jaw_vel_cmd),
        force=float(jaw_force)
    )

    # jaw 的 mimic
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
    p.connect(p.GUI)                                    # 连接物理引擎 GUI 
    p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)     # 使用软体物理引擎
    p.setGravity(0, 0, -9.81)                           # 设置重力加速度
    p.setTimeStep(DT)                                   # 设置 “stepSimulation” 时使用的物理引擎时间步长
    p.setPhysicsEngineParameter(**PHYSICS_PARAM)        # 设置物理引擎参数

    # ---- Camera ----
    set_camera_from_pose(
        cam_pos_world=[-0.2, 1.0, 0.0],
        cam_forward_world=[0.0, -1.0, 0.0],
        target_dist=1.0
    )

    # ---- Load assets ----  ---- 场景物体 ----
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from assets import getDataPath
    p.setAdditionalSearchPath(getDataPath())            # 设置额外的资源搜索路径

    planeId = p.loadURDF("plane.urdf", basePosition=[0.0, 0.0, 0.0])
    
    objectId = p.loadURDF("cube.urdf", basePosition=[-2.5, 0.0, 0.0], globalScaling=0.03)

    # objectId = p.loadSoftBody(
    # "torus/torus_textured.obj",
    # simFileName="torus.vtk",
    # basePosition=[-2.8, 0.0, 0.0],
    # mass=0.1,
    # scale=0.15,
    # useNeoHookean=1,
    # NeoHookeanMu=4000,        # 原来 400  -> 4000
    # NeoHookeanLambda=12000,   # 原来 600  -> 12000（更抗压扁）
    # NeoHookeanDamping=0.05,   # 原来 0.01 -> 0.05（更稳）
    # collisionMargin=0.003,    # 原来 0.006 -> 0.003（接触更“硬”）
    # useSelfCollision=0,
    # frictionCoeff=0.5,
    # repulsionStiffness=3000   # 原来 800 -> 3000（更抗穿透/挤压）
    # )   
    # objectId = p.loadSoftBody("torus/torus_textured.obj",
    #                             simFileName="torus.vtk",
    #                             basePosition=[-2.8, 0.0, 0.0],
    #                             mass=0.5,
    #                             useNeoHookean=1,
    #                             NeoHookeanMu=180,
    #                             NeoHookeanLambda=600,
    #                             NeoHookeanDamping=0.01,
    #                             collisionMargin=0.006,
    #                             useSelfCollision=0,          
    #                             frictionCoeff=0.5,
    #                             repulsionStiffness=800)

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

    
    ## --- 设置物体的摩擦系数 ---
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
                     angularDamping=0.4)

    p.changeDynamics(objectId, -1,
                 contactStiffness=1e4,
                 contactDamping=5e2)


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
        
    # ---- UI sliders ----
    tr = p.addUserDebugParameter("target_roll",  -130, 130, 0.0)
    tp_ = p.addUserDebugParameter("target_pitch", -90, 90, 0.0)
    ty_ = p.addUserDebugParameter("target_yaw",   -80, 80, 0.0)

    fk_roll_sl = p.addUserDebugParameter("fk_roll_deg", -90, 90, 0.0)
    fk_wp_sl   = p.addUserDebugParameter("fk_wrist_pitch_deg", -90, 90, 0.0)
    fk_wy_sl   = p.addUserDebugParameter("fk_wrist_yaw_deg", -90, 90, 0.0)

    # 夹爪开合速度滑条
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
    fk_mode = False
    INITIAL_TIP_POS = np.array([-2.5, 0.0, 2], dtype=float)
    tgt_tip = INITIAL_TIP_POS

    IK_DIVIDER = 1
    ik_counter = 0
    cmd_cached = None

    # IK：dof 列
    ik_pos_joint_idxs = [joint_name_to_idx[n] for n in IK_POS_JOINT_NAMES]
    ik_pos_dof_cols = [ik_index_map[j] for j in ik_pos_joint_idxs]

    posture_hold = {name: 0.0 for name in POSTURE_JOINTS}
    INS_NAME = "insertion"

    jaw_paused = False

    print("✅ Running.")
    print("  - Arrow/PgUp/PgDn move target point (IK mode)")
    print("  - f toggle IK/FK")
    print("  - Slider jaw_vel_cmd in [-2,2] controls gripper velocity")
    print("  - q/e (hold) overrides slider sign (open/close) with |slider| magnitude")
    print("  - Space pause/resume gripper velocity")
    print("  - r reset target point")

    # 可选：忽略某些 link 之间的碰撞
    p.setCollisionFilterPair(robot_id, robot_id, 9, 10, 0)

    try:
        while True:
            # t0 = time.perf_counter()
            keys = p.getKeyboardEvents()

            # ---- f：切换 IK/FK ----
            if (ord('f') in keys) and (keys[ord('f')] & p.KEY_WAS_TRIGGERED):
                fk_mode = not fk_mode
                if not fk_mode:
                    for name in POSTURE_JOINTS:
                        jidx = joint_name_to_idx[name]
                        posture_hold[name] = float(p.getJointState(robot_id, jidx)[0])
                    tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
                    tgt_tip = np.array(tip_state[4], dtype=float)
                    cmd_cached = None
                print("[KEY] f ->", "FK MODE" if fk_mode else "IK MODE")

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
            if not fk_mode:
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

                    e_pos = (np.array(tgt_tip, dtype=float) - tip_pos).reshape(3, 1)

                    Jt_lin, _Jt_ang = p.calculateJacobian(
                        robot_id, tip_idx, [0, 0, 0],
                        q_dof, zero_dof, zero_dof
                    )

                    Jv3 = np.array([[Jt_lin[r][c] for c in ik_pos_dof_cols] for r in range(3)], dtype=float)

                    lam_pos = 1e-2
                    dq3 = np.linalg.solve(Jv3.T @ Jv3 + lam_pos * np.eye(3), Jv3.T @ e_pos).reshape(3)
                    dq3 = 0.5 * dq3

                    cmd_cached = {}
                    for k, name in enumerate(IK_POS_JOINT_NAMES):
                        jidx = joint_name_to_idx[name]
                        cmd_cached[name] = float(q_all[jidx] + dq3[k])

                    for name in POSTURE_JOINTS:
                        cmd_cached[name] = float(posture_hold[name])

            else:
                fk_roll_deg = p.readUserDebugParameter(fk_roll_sl)
                fk_wp_deg = p.readUserDebugParameter(fk_wp_sl)
                fk_wy_deg = p.readUserDebugParameter(fk_wy_sl)

                q_save = {j: p.getJointState(robot_id, j)[0] for j in main_joint_idxs}

                p.resetJointState(robot_id, joint_name_to_idx["roll"], fk_roll_deg * DEG2RAD)
                p.resetJointState(robot_id, joint_name_to_idx["wrist_pitch"], fk_wp_deg * DEG2RAD)
                p.resetJointState(robot_id, joint_name_to_idx["wrist_yaw"], fk_wy_deg * DEG2RAD)

                tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
                tgt_tip = np.array(tip_state[4], dtype=float)

                for j, q in q_save.items():
                    p.resetJointState(robot_id, j, q)

                q_all = [p.getJointState(robot_id, j)[0] for j in range(p.getNumJoints(robot_id))]
                cmd_cached = {name: float(q_all[jidx]) for name, jidx in zip(MAIN_CHAIN_JOINT_NAMES, main_joint_idxs)}
                cmd_cached["roll"] = float(fk_roll_deg * DEG2RAD)
                cmd_cached["wrist_pitch"] = float(fk_wp_deg * DEG2RAD)
                cmd_cached["wrist_yaw"] = float(fk_wy_deg * DEG2RAD)

            if cmd_cached is None:
                cmd_cached = {}

            # =====================================================
            # 2) debug 十字
            # =====================================================
           # draw_target_cross(tgt_tip, scale=S, life=0.1)

            # =====================================================
            # 3) 全部速度控制
            #    - 非 gripper：速度跟踪期望位置（包含 mimic）
            #    - gripper：滑条直接速度
            # =====================================================
            # 3.1 非 gripper 的期望位置（加上 mimic）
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

            # 3.2 gripper：速度来自滑条
            slider_v = float(p.readUserDebugParameter(jaw_vel_sl))  # [-2,2]

            # q/e 覆盖符号（幅值取 |slider|；若 slider=0 则给个小默认幅值）
            mag = abs(slider_v)
            if mag < 1e-6:
                mag = 0.25  # 你也可以改成更小，比如 0.05

            if jaw_paused:
                jaw_vel_cmd = 0.0
            else:
                # 默认用滑条（带符号）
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
                jaw_hi=jaw_hi
            )
            # t1 = time.perf_counter()
            # print(f"mechanical_arm took {(t1 - t0)*1000:.3f} ms")
            # =====================================================
            # 4) step + contact debug
            # =====================================================
            
            t2 = time.perf_counter()
            p.stepSimulation()      # 软体仿真主要耗时
            t3 = time.perf_counter()
            print(f"stepSimulation took {(t3 - t2)*1000:.3f} ms")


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
