import pybullet as p
import math
import xml.etree.ElementTree as ET


import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath

def disable_all_joint_motors(body_id: int):
    """把所有关节 motor 关掉 (等价 C++ 里把 maxTorque=0)"""
    num = p.getNumJoints(body_id)
    for j in range(num):
        p.setJointMotorControl2(body_id, j, p.VELOCITY_CONTROL, force=0)


def print_joints(body_id: int, title=""):
    if title:
        print("\n====", title, "====")

    body_name_b, base_link_name_b = p.getBodyInfo(body_id)
    base_link_name = base_link_name_b.decode("utf-8")

    num = p.getNumJoints(body_id)
    print(f"body {body_id}  numJoints = {num}  baseLinkName = {base_link_name}")

    for j in range(num):
        info = p.getJointInfo(body_id, j)
        joint_name = info[1].decode("utf-8")
        joint_type = info[2]
        child_link_name = info[12].decode("utf-8")
        parent_link_index = info[16]

        if parent_link_index == -1:
            parent_link_name = base_link_name
        else:
            parent_link_name = p.getJointInfo(body_id, parent_link_index)[12].decode("utf-8")

        print(
            f"joint[{j:2d}] | name={joint_name} | type={joint_type} | "
            f"parent={parent_link_name} | child={child_link_name}"
        )


def add_one_motor_closed_loop_constraints(gripper_id: int):
    c1 = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=2,      # left_hinge
        childBodyUniqueId=gripper_id,
        childLinkIndex=4,       # gripper_left
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[-0.055, 0, 0.02],
        childFramePosition=[0, 0, 0],
    )

    c2 = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=3,      # right_hinge
        childBodyUniqueId=gripper_id,
        childLinkIndex=6,       # gripper_right
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[+0.055, 0, 0.02],
        childFramePosition=[0, 0, 0],
    )

    p.changeConstraint(c1, maxForce=3e4, erp=0.3)
    p.changeConstraint(c2, maxForce=3e4, erp=0.3)
    return c1, c2


def find_link_index_by_child_link_name(body_id: int, child_link_name: str) -> int:
    """PyBullet 里：link index == 作为某个 joint 的 child 时的 joint index"""
    for j in range(p.getNumJoints(body_id)):
        info = p.getJointInfo(body_id, j)
        if info[12].decode("utf-8") == child_link_name:
            return j
    return -1


# ---------- NEW: 从 SDF 自动读取 collision box 的 size/pose ----------
def _parse_pose6(pose_text: str):
    """
    pose: "x y z roll pitch yaw"
    允许多空格/换行
    """
    if pose_text is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)

    parts = [float(x) for x in pose_text.strip().split()]
    if len(parts) == 3:
        x, y, z = parts
        r, pch, yw = 0.0, 0.0, 0.0
    elif len(parts) >= 6:
        x, y, z, r, pch, yw = parts[:6]
    else:
        raise ValueError(f"Invalid <pose> format: {pose_text!r}")

    pos = (x, y, z)
    orn = p.getQuaternionFromEuler((r, pch, yw))
    return pos, orn


def _parse_size3(size_text: str):
    if size_text is None:
        raise ValueError("Missing <size> for <box> in collision.")
    parts = [float(x) for x in size_text.strip().split()]
    if len(parts) != 3:
        raise ValueError(f"Invalid <size> format: {size_text!r}")
    return tuple(parts)


def read_collision_box_from_sdf(sdf_path: str, link_name: str, collision_name: str = None):
    """
    从 SDF 文件读取指定 link 的某个 collision(box) 的 pose/size
    - 如果 collision_name=None：取该 link 下第一个 <collision> 且 geometry 是 <box> 的
    返回: (local_pos_xyz, local_orn_quat, size_xyz)
    """
    tree = ET.parse(sdf_path)
    root = tree.getroot()

    # 兼容：有的文件结构是 sdf/world/model/link，有的可能有多 model
    # 这里我们在整棵树里找 link name 匹配的节点
    link_elems = root.findall(".//link")
    target_link = None
    for le in link_elems:
        if le.get("name") == link_name:
            target_link = le
            break
    if target_link is None:
        raise ValueError(f"Cannot find <link name='{link_name}'> in SDF: {sdf_path}")

    collisions = target_link.findall("./collision")
    if not collisions:
        raise ValueError(f"Link '{link_name}' has no <collision> elements.")

    # 挑 collision
    chosen = None
    if collision_name is not None:
        for c in collisions:
            if c.get("name") == collision_name:
                chosen = c
                break
        if chosen is None:
            raise ValueError(f"Link '{link_name}' has no <collision name='{collision_name}'>.")
    else:
        # 默认找第一个 geometry=box 的 collision
        for c in collisions:
            geom = c.find("./geometry")
            if geom is None:
                continue
            if geom.find("./box") is not None:
                chosen = c
                break
        if chosen is None:
            raise ValueError(f"Link '{link_name}' has collisions, but none has <geometry><box>...")

    # 读取 pose（如果没有则默认 0）
    pose_elem = chosen.find("./pose")
    local_pos, local_orn = _parse_pose6(pose_elem.text if pose_elem is not None else None)

    # 读取 box size
    size_elem = chosen.find("./geometry/box/size")
    size_xyz = _parse_size3(size_elem.text if size_elem is not None else None)

    return local_pos, local_orn, size_xyz


class WireframeBox:
    """用 12 条 debug line 画 box 的棱，并且每帧 replace 更新，不残留历史线条"""
    def __init__(self, color=(1, 0, 0), lineWidth=2):
        self.color = color
        self.lineWidth = lineWidth
        self.line_ids = [-1] * 12
        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

    def update(self, body_id, link_idx, local_pos, local_orn, size_xyz):
        ls = p.getLinkState(body_id, link_idx, computeForwardKinematics=True)
        link_pos = ls[4]
        link_orn = ls[5]

        col_pos_w, col_orn_w = p.multiplyTransforms(link_pos, link_orn, local_pos, local_orn)

        sx, sy, sz = size_xyz
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0

        corners_local = [
            (-hx, -hy, -hz), (+hx, -hy, -hz), (+hx, +hy, -hz), (-hx, +hy, -hz),
            (-hx, -hy, +hz), (+hx, -hy, +hz), (+hx, +hy, +hz), (-hx, +hy, +hz),
        ]

        corners_world = []
        for c in corners_local:
            pw, _ = p.multiplyTransforms(col_pos_w, col_orn_w, c, (0, 0, 0, 1))
            corners_world.append(pw)

        for k, (i, j) in enumerate(self.edges):
            a = corners_world[i]
            b = corners_world[j]
            if self.line_ids[k] < 0:
                self.line_ids[k] = p.addUserDebugLine(a, b, self.color, self.lineWidth)
            else:
                self.line_ids[k] = p.addUserDebugLine(
                    a, b, self.color, self.lineWidth,
                    replaceItemUniqueId=self.line_ids[k]
                )


def main():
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
    boxId = p.loadURDF("cube.urdf", [0, 0, -2], useMaximalCoordinates=True, globalScaling=0.05)

    # 加载夹子
    this_dir = os.path.dirname(os.path.abspath(__file__))
    sdf_file = os.path.normpath(os.path.join(
        this_dir, "..", "assets", "mygripper", "wsg50_one_motor_gripper_new.sdf"
    ))

    # 关键：保证 meshes/xxx.stl 能找到
    p.setAdditionalSearchPath(os.path.dirname(sdf_file))

    bodies = p.loadSDF(sdf_file)
    if not bodies:
        raise RuntimeError("loadSDF failed, returned empty list.")
    gripper_id = bodies[0]

    # 修改夹子初始姿态
    gripper_pos = [0.0, 0.0, -1.0]
    gripper_orn = p.getQuaternionFromEuler([math.pi, 0, 0])
    p.resetBasePositionAndOrientation(gripper_id, gripper_pos, gripper_orn)

    print_joints(gripper_id, "Loaded gripper joints")

    disable_all_joint_motors(gripper_id)
    add_one_motor_closed_loop_constraints(gripper_id)

    # GUI sliders
    s_v = p.addUserDebugParameter("Vertical velocity", -2, 2, 0.0)
    s_c = p.addUserDebugParameter("Closing velocity", -1, 1, 0.0)

    vertical_joint = 0
    closing_joint = 1

    maxF_v = 30.0
    maxF_c = 80.0

    # friction
    p.changeDynamics(planeId, -1, lateralFriction=1.5, spinningFriction=0.1, rollingFriction=0.0)
    for link in range(-1, p.getNumJoints(gripper_id)):
        p.changeDynamics(gripper_id, link, lateralFriction=2.0, spinningFriction=0.2, rollingFriction=0.01)

    # 找 finger link index
    finger_right_idx = find_link_index_by_child_link_name(gripper_id, "finger_right")
    finger_left_idx = find_link_index_by_child_link_name(gripper_id, "finger_left")
    print(f"[Wireframe] finger_right link index = {finger_right_idx}")
    print(f"[Wireframe] finger_left  link index = {finger_left_idx}")

    if finger_right_idx < 0 or finger_left_idx < 0:
        print("[Wireframe] WARNING: cannot find finger link indices. Check print_joints output.")

    # ---------- 自动从 SDF 读取 collision box pose/size ----------
    # 如果你想指定 collision name，也可以传第二个参数，比如 "finger_right_collision"
    r_local_pos, r_local_orn, r_size = read_collision_box_from_sdf(sdf_file, "finger_right", collision_name="finger_right_collision")
    l_local_pos, l_local_orn, l_size = read_collision_box_from_sdf(sdf_file, "finger_left",  collision_name="finger_left_collision")

    print(f"[SDF] finger_right collision local_pos={r_local_pos}, size={r_size}")
    print(f"[SDF] finger_left  collision local_pos={l_local_pos}, size={l_size}")

    wf_right = WireframeBox(color=(1, 0, 0), lineWidth=2)
    wf_left = WireframeBox(color=(1, 0, 0), lineWidth=2)

    while p.isConnected():
        v_vertical = p.readUserDebugParameter(s_v)
        v_close = p.readUserDebugParameter(s_c)

        p.setJointMotorControl2(
            gripper_id, vertical_joint, p.VELOCITY_CONTROL,
            targetVelocity=v_vertical, force=maxF_v
        )

        p.setJointMotorControl2(
            gripper_id, closing_joint, p.VELOCITY_CONTROL,
            targetVelocity=v_close, force=maxF_c
        )

        # 每帧 replace 更新（不残留旧位置）
        if finger_right_idx >= 0:
            wf_right.update(gripper_id, finger_right_idx, r_local_pos, r_local_orn, r_size)
        if finger_left_idx >= 0:
            wf_left.update(gripper_id, finger_left_idx, l_local_pos, l_local_orn, l_size)

        p.stepSimulation()

    p.disconnect()


if __name__ == "__main__":
    main()
