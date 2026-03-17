
import os
import sys
import time
import tempfile
import xml.etree.ElementTree as ET
import re

import numpy as np
import pybullet as p

# =========================================================
# Config (keep user's path style / variables)
# =========================================================
DT = 1.0 / 960.0            # smaller step to reduce tunneling (CCD motion threshold not available on some builds)
S = 10.0
DEG2RAD = np.pi / 180.0

this_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.normpath(os.path.join(this_dir, "../assets"))
# URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_box.urdf"))

URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_rigidbody.urdf"))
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

# keyboard speeds (keep similar feel)
KEY_SPEED_XY = 0.005 * S
KEY_SPEED_Z  = 0.05 * S
KEY_FAST_MUL = 3.0

# joint tracking
REV_VEL_KP = 4.0
PRI_VEL_KP = 4.0
REV_MAX_VEL = 2.0
PRI_MAX_VEL = 0.25
REV_FORCE = 1200
PRI_FORCE = 80

# gripper
JAW_FORCE_FREE = 18.0
JAW_FORCE_HOLD = 220.0     # stronger hold for friction
JAW_MIN_SAFE = 0.05

# close/open speeds (user asked faster close)
CLOSE_SPEED_FREE = -0.60
CLOSE_SPEED_NEAR = -0.25
OPEN_SPEED = +0.25

# contact-based grasping thresholds (PyBullet-only; no custom geometry)
# If either finger contacts object -> treat as "near"; if both -> "grasped/hold"
REQUIRE_BOTH_FINGERS_TO_HOLD = True
CONTACT_HOLD_MIN_FRAMES = 2        # debounce to avoid flicker
RELEASE_NO_CONTACT_FRAMES = 8
PRELOAD_DELTA = 0.002              # how much to continue closing after first "both contact"
ANTI_SLIP_ENABLE = False
SLIP_REL_VZ_THRESH = 0.01
SLIP_SQUEEZE_RATE = 0.015          # jaw units / second
SLIP_SQUEEZE_MAX  = 0.02

# Allow small penetration to build normal force (industry-style 'soft contact / contact offset')
PENETRATION_HOLD_ENABLE = False
PEN_TARGET_DEPTH = 0.0015   # meters, aim for contactDistance ~= -PEN_TARGET_DEPTH
PEN_MAX_DEPTH = 0.004       # meters safety cap
PEN_KP = 120.0              # jaw vel gain per meter
PEN_VEL_CLAMP = 0.30        # jaw vel clamp in hold


# friction / damping
BALL_LATERAL_FRICTION = 4.0
BALL_SPINNING_FRICTION = 0.2
BALL_ROLLING_FRICTION = 0.002
BALL_LINEAR_DAMPING = 0.04
BALL_ANGULAR_DAMPING = 0.04

FINGER_LATERAL_FRICTION = 8.0
FINGER_SPINNING_FRICTION = 0.8
FINGER_ROLLING_FRICTION = 0.0

# physics params
PHYSICS_PARAM = dict(
    fixedTimeStep=DT,
    numSolverIterations=300,
    numSubSteps=8,
    erp=0.1,
    contactERP=0.1,
    frictionERP=0.2,
    enableConeFriction=1,
    useSplitImpulse=1,
    splitImpulsePenetrationThreshold=-0.002,
)

# tunneling mitigation: proximity slowdown (keep; user said better)
PROXIMITY_SLOWDOWN = False
PROXIMITY_DIST = 0.015 * S
PROXIMITY_SCALE = 0.20

# IMPORTANT: Some pybullet builds do not support ccdMotionThreshold.
# We'll still set ccdSweptSphereRadius; and additionally reduce DT/substeps & clamp per-frame motion.
ENABLE_CCD_RADIUS = True
FINGER_CCD_RADIUS = 0.010 * S
BALL_CCD_RADIUS = 0.020

# Additional hard clamp on EE target displacement per step (TOI-like guardrail)
MAX_TIP_STEP = 0.0015 * S   # meters per simulation step

# Debug: draw finger collision wireframes (GEOM_BOX only)
DRAW_COLLISION_WIREFRAME = True
WIREFRAME_REFRESH_EVERY = 1  # update every N sim steps
WIREFRAME_COLOR = (1, 0, 0)
WIREFRAME_WIDTH = 1.5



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


# ---------- Collision wireframe helpers ----------
BOX_EDGE_IDXS = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

def box_corners_from_half_extents(hx, hy, hz):
    return np.array([
        [-hx, -hy, -hz],
        [ hx, -hy, -hz],
        [ hx,  hy, -hz],
        [-hx,  hy, -hz],
        [-hx, -hy,  hz],
        [ hx, -hy,  hz],
        [ hx,  hy,  hz],
        [-hx,  hy,  hz],
    ], dtype=np.float64)

def tf_apply(R, t, pts_local):
    # pts_local: (N,3)
    return (pts_local @ R.T) + t[None, :]

def get_link_world_tf(body_id, link_idx):
    if link_idx == -1:
        pos, orn = p.getBasePositionAndOrientation(body_id)
        return np.array(pos, dtype=np.float64), np.array(orn, dtype=np.float64)
    ls = p.getLinkState(body_id, link_idx, computeForwardKinematics=True)
    return np.array(ls[4], dtype=np.float64), np.array(ls[5], dtype=np.float64)

def extract_box_collisions_via_bullet(body_id, link_idx):
    """
    Returns a list of box collision specs on this link:
    (half_extents np.array(3), local_pos np.array(3), local_orn np.array(4))
    """
    out = []
    data = p.getCollisionShapeData(body_id, link_idx)
    if not data:
        return out
    for d in data:
        geom_type = d[2]
        dims = d[3]
        local_pos = d[5]
        local_orn = d[6]
        if geom_type == p.GEOM_BOX:
            # dims are HALF extents for GEOM_BOX in getCollisionShapeData
            out.append((np.array(dims, dtype=np.float64),
                        np.array(local_pos, dtype=np.float64),
                        np.array(local_orn, dtype=np.float64)))
    return out

def init_collision_wireframes(body_id, link_indices, color=(1,0,0), width=1.5):
    """
    Create debug lines for each box collision on given links.
    Returns cache list where each entry is:
      (link_idx, half_extents, local_pos, local_orn, [12 line ids])
    """
    cache = []
    for lk in link_indices:
        boxes = extract_box_collisions_via_bullet(body_id, lk)
        for half_ext, lpos, lorn in boxes:
            # create placeholder lines (all zeros) and store ids
            line_ids = []
            for _ in BOX_EDGE_IDXS:
                line_ids.append(p.addUserDebugLine([0,0,0], [0,0,0], color, width))
            cache.append([lk, half_ext, lpos, lorn, line_ids])
    return cache

def update_collision_wireframes(body_id, cache, color=(1,0,0), width=1.5):
    """
    Update cached debug lines to current pose.
    """
    for entry in cache:
        lk, half_ext, lpos, lorn, line_ids = entry
        link_pos, link_orn = get_link_world_tf(body_id, lk)

        # Compose link world transform with collision local frame
        wpos, worn = p.multiplyTransforms(link_pos.tolist(), link_orn.tolist(),
                                          lpos.tolist(), lorn.tolist())
        wpos = np.array(wpos, dtype=np.float64)
        worn = np.array(worn, dtype=np.float64)
        R = quat_to_mat(worn)

        corners = tf_apply(R, wpos, box_corners_from_half_extents(*half_ext))
        for (ei, (a, b)) in enumerate(BOX_EDGE_IDXS):
            p.addUserDebugLine(corners[a].tolist(), corners[b].tolist(),
                               color, width, replaceItemUniqueId=line_ids[ei])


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
    """ONLY patch package:// paths -> absolute paths. Do NOT alter collisions."""
    tree = ET.parse(urdf_abs)
    root = tree.getroot()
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

    out_dir = os.path.join(tempfile.gettempdir(), "dvrk_pybullet_patched_abs")
    os.makedirs(out_dir, exist_ok=True)
    patched = os.path.join(out_dir, os.path.basename(urdf_abs).replace(".urdf", "_abs.urdf"))
    tree.write(patched)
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
    return mimic_map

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

def try_change_dynamics(body_id, link_idx, **kwargs):
    """Drop only the offending kwarg; keep others (esp. CCD radius) if supported."""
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
            m = re.search(r"'([^']+)' is an invalid keyword argument", msg)
            if m:
                drop_key(m.group(1))
                continue
            for k in ["contactStiffness", "contactDamping", "frictionAnchor",
                      "contactProcessingThreshold", "collisionMargin",
                      "ccdSweptSphereRadius"]:
                if k in pending:
                    drop_key(k)
                    break
            else:
                raise
    p.changeDynamics(body_id, link_idx, **pending)

def keys_to_target_velocity_world(keys, base_xy=0.03, base_z=0.1, fast_mul=3.0):
    def down(k):
        return (k in keys) and (keys[k] & p.KEY_IS_DOWN)

    s_xy = base_xy
    s_z = base_z
    if down(p.B3G_SHIFT):
        s_xy *= fast_mul
        s_z *= fast_mul

    vx = vy = vz = 0.0
    if down(p.B3G_UP_ARROW):    vx += s_xy
    if down(p.B3G_DOWN_ARROW):  vx -= s_xy
    if down(p.B3G_RIGHT_ARROW): vy += s_xy
    if down(p.B3G_LEFT_ARROW):  vy -= s_xy

    if down(p.B3G_SPACE) or down(ord('w')): vz += s_z
    if down(p.B3G_ALT)   or down(ord('s')): vz -= s_z
    return np.array([vx, vy, vz], dtype=float)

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

def get_min_distance_to_object(robot_id, link_indices, object_id, threshold):
    dmin = np.inf
    for lk in link_indices:
        pts = p.getClosestPoints(robot_id, object_id, distance=threshold, linkIndexA=lk, linkIndexB=-1)
        for cp in pts:
            dmin = min(dmin, float(cp[8]))
    return dmin


def get_finger_penetration_depth(robot_id, object_id, finger_link_idx):
    """
    Return penetration depth (positive meters) based on Bullet contactDistance (<0 when penetrating).
    If no contacts, returns 0.
    """
    cps = p.getContactPoints(bodyA=robot_id, bodyB=object_id, linkIndexA=finger_link_idx, linkIndexB=-1)
    if not cps:
        return 0.0
    min_cd = min(float(cp[8]) for cp in cps)  # cp[8] = contact distance
    return max(0.0, -min_cd)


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

    wire_cache = []
    if DRAW_COLLISION_WIREFRAME:
        wire_cache = init_collision_wireframes(robot_id, [ee1, ee2], color=WIREFRAME_COLOR, width=WIREFRAME_WIDTH)


    # dynamics
    try_change_dynamics(plane_id, -1,
                        lateralFriction=2.0, spinningFriction=0.05, rollingFriction=0.0,
                        restitution=0.0)
    for lk in (ee1, ee2):
        try_change_dynamics(robot_id, lk,
                            lateralFriction=FINGER_LATERAL_FRICTION,
                            spinningFriction=FINGER_SPINNING_FRICTION,
                            rollingFriction=FINGER_ROLLING_FRICTION,
                            restitution=0.0,
                            frictionAnchor=1,
                            contactProcessingThreshold=0.0,
                            ccdSweptSphereRadius=(FINGER_CCD_RADIUS if ENABLE_CCD_RADIUS else 0.0))

    # disable default motors
    for j in range(p.getNumJoints(robot_id)):
        p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, force=0)

    gripper_joint_names = {JAW_JOINT_NAME}
    for child_name in mimic_map.keys():
        if compute_mult_to_jaw(child_name, mimic_map, JAW_JOINT_NAME) is not None:
            gripper_joint_names.add(child_name)

    # settle
    for _ in range(30):
        p.stepSimulation()

        if DRAW_COLLISION_WIREFRAME and wire_cache :
            # refresh every N steps
            try:
                step_counter
            except NameError:
                step_counter = 0
            step_counter += 1
            if step_counter % WIREFRAME_REFRESH_EVERY == 0:
                update_collision_wireframes(robot_id, wire_cache, color=WIREFRAME_COLOR, width=WIREFRAME_WIDTH)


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
                        ccdSweptSphereRadius=(BALL_CCD_RADIUS if ENABLE_CCD_RADIUS else 0.0))

    # control state
    fk_mode = False
    tip_state = p.getLinkState(robot_id, tip_idx, computeForwardKinematics=True)
    tgt_tip = np.array(tip_state[4], dtype=float)
    posture_hold = {name: float(p.getJointState(robot_id, joint_name_to_idx[name])[0]) for name in POSTURE_JOINTS}
    cmd_cached = None

    # contact-based grasp state
    hold_mode = False
    hold_frames = 0
    no_contact_frames = 0
    jaw_hold_pos = float(p.getJointState(robot_id, jaw_idx)[0])
    slip_squeeze = 0.0
    jaw_pause = False

    print("PyBullet contact-only grasp test")
    print("Arrow: x/y, Space/W: z+, Alt/S: z-, e: close, q: open, p: pause jaw, f: IK/FK")
    print("Grasp/hold uses only Bullet contact points (no custom geometry).")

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

        # movement target (IK block kept)
        if not fk_mode:
            v_world = keys_to_target_velocity_world(keys, base_xy=KEY_SPEED_XY, base_z=KEY_SPEED_Z, fast_mul=KEY_FAST_MUL)

            if PROXIMITY_SLOWDOWN:
                dmin = get_min_distance_to_object(robot_id, proximity_links, object_id, PROXIMITY_DIST)
                if dmin < PROXIMITY_DIST:
                    v_world = v_world * PROXIMITY_SCALE

            step_vec = v_world * DT
            n = float(np.linalg.norm(step_vec))
            if n > MAX_TIP_STEP:
                step_vec = step_vec * (MAX_TIP_STEP / n)
            tgt_tip = tgt_tip + step_vec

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

        # Bullet contact points
        left_touch = len(p.getContactPoints(bodyA=robot_id, bodyB=object_id, linkIndexA=ee1)) > 0
        right_touch = len(p.getContactPoints(bodyA=robot_id, bodyB=object_id, linkIndexA=ee2)) > 0
        both_touch = left_touch and right_touch

        tip_ls = p.getLinkState(robot_id, tip_idx, computeLinkVelocity=True, computeForwardKinematics=True)
        tip_linvel = np.array(tip_ls[6], dtype=float)
        obj_linvel, _ = p.getBaseVelocity(object_id)
        obj_linvel = np.array(obj_linvel, dtype=float)
        rel_vz = float(obj_linvel[2] - tip_linvel[2])

        if open_pressed:
            hold_mode = False
            hold_frames = 0
            no_contact_frames = 0
            slip_squeeze = 0.0

        # Update hold_mode based on contacts (debounced)
        if hold_mode:
            ok = both_touch if REQUIRE_BOTH_FINGERS_TO_HOLD else (left_touch or right_touch)
            if ok:
                no_contact_frames = 0
            else:
                no_contact_frames += 1
                if no_contact_frames >= RELEASE_NO_CONTACT_FRAMES:
                    hold_mode = False
                    hold_frames = 0
                    no_contact_frames = 0
                    slip_squeeze = 0.0
        else:
            cand = both_touch if REQUIRE_BOTH_FINGERS_TO_HOLD else (left_touch or right_touch)
            if cand:
                hold_frames += 1
                if hold_frames >= CONTACT_HOLD_MIN_FRAMES:
                    hold_mode = True
                    jaw_hold_pos = float(p.getJointState(robot_id, jaw_idx)[0])
                    jaw_hold_pos = clamp(jaw_hold_pos - PRELOAD_DELTA, jaw_lo, jaw_hi)
                    hold_frames = CONTACT_HOLD_MIN_FRAMES
            else:
                hold_frames = 0

        # Gripper control (Bullet-only contact logic)
        if jaw_pause:
            apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                           JAW_JOINT_NAME, 0.0, JAW_FORCE_FREE,
                                           jaw_lo, jaw_hi, JAW_MIN_SAFE)
        elif open_pressed:
            apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                           JAW_JOINT_NAME, OPEN_SPEED, JAW_FORCE_FREE,
                                           jaw_lo, jaw_hi, JAW_MIN_SAFE)
        elif close_pressed and (not hold_mode):
            vel = CLOSE_SPEED_FREE
            apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                           JAW_JOINT_NAME, vel, JAW_FORCE_FREE,
                                           jaw_lo, jaw_hi, JAW_MIN_SAFE)
        elif hold_mode:
            # Hold: keep slight preload; on slip increase squeeze.
            if ANTI_SLIP_ENABLE and rel_vz < -SLIP_REL_VZ_THRESH:
                slip_squeeze = min(SLIP_SQUEEZE_MAX, slip_squeeze + SLIP_SQUEEZE_RATE * DT)
            else:
                slip_squeeze = max(0.0, slip_squeeze - 0.5 * SLIP_SQUEEZE_RATE * DT)

            # Penetration regulation: keep a tiny target penetration to build normal force / friction.
            v_pen = 0.0
            if PENETRATION_HOLD_ENABLE:
                pen_l = get_finger_penetration_depth(robot_id, object_id, ee1)
                pen_r = get_finger_penetration_depth(robot_id, object_id, ee2)
                pen = min(pen_l, pen_r)
                pen = min(pen, PEN_MAX_DEPTH)
                err_pen = (PEN_TARGET_DEPTH - pen)  # positive => need more penetration => close
                v_pen = clamp(PEN_KP * err_pen, -PEN_VEL_CLAMP, PEN_VEL_CLAMP)

            # Base jaw target: preload + slip squeeze
            jaw_des = clamp(jaw_hold_pos - slip_squeeze, jaw_lo, jaw_hi)

            # Position-tracking term around jaw_des
            jaw_now = float(p.getJointState(robot_id, jaw_idx)[0])
            err = jaw_des - jaw_now
            v_pos = clamp(40.0 * err, -0.20, 0.20)

            # Combine with penetration correction
            vcmd = clamp(v_pos + v_pen, -PEN_VEL_CLAMP, PEN_VEL_CLAMP)

            apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                           JAW_JOINT_NAME, vcmd, JAW_FORCE_HOLD,
                                           jaw_lo, jaw_hi, JAW_MIN_SAFE)

        else:
            apply_gripper_velocity_control(robot_id, joint_name_to_idx, mimic_map,
                                           JAW_JOINT_NAME, 0.0, JAW_FORCE_FREE,
                                           jaw_lo, jaw_hi, JAW_MIN_SAFE)

        p.stepSimulation()

        if DRAW_COLLISION_WIREFRAME and wire_cache :
            # refresh every N steps
            try:
                step_counter
            except NameError:
                step_counter = 0
            step_counter += 1
            if step_counter % WIREFRAME_REFRESH_EVERY == 0:
                update_collision_wireframes(robot_id, wire_cache, color=WIREFRAME_COLOR, width=WIREFRAME_WIDTH)


if __name__ == "__main__":
    main()
