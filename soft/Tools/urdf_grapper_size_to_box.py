import os, tempfile, xml.etree.ElementTree as ET
import numpy as np
import pybullet as p
import pybullet_data

S = 10.0  # 你现在机器人 globalScaling

# 1) 先把 package:// 路径改成绝对路径（跟你主程序一样）
def resolve_package_uri(uri, roots):
    if not uri.startswith("package://"):
        return uri
    rest = uri[len("package://"):]
    for r in roots:
        cand = os.path.join(r, rest)
        if os.path.exists(cand):
            return cand
    return uri

def patch_urdf_mesh_paths_to_abs(urdf_abs, PACKAGE_ROOTS):
    tree = ET.parse(urdf_abs)
    root = tree.getroot()
    for mesh_tag in root.iter("mesh"):
        fn = mesh_tag.get("filename")
        if not fn:
            continue
        fn2 = resolve_package_uri(fn, PACKAGE_ROOTS)
        if not os.path.isabs(fn2):
            fn2 = os.path.join(os.path.dirname(urdf_abs), fn2)
        mesh_tag.set("filename", os.path.abspath(fn2))
    out_dir = os.path.join(tempfile.gettempdir(), "tmp_patch")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(urdf_abs).replace(".urdf","_abs.urdf"))
    tree.write(out)
    return out

# ====== 你按你自己路径填 ======
this_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.normpath(os.path.join(this_dir, "../assets"))
URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision.urdf"))
PACKAGE_ROOTS = [assets_dir]

EE_LINK_NAME_1 = "PSM1_tool_wrist_sca_ee_link_1"
EE_LINK_NAME_2 = "PSM1_tool_wrist_sca_ee_link_2"

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetSimulation()

patched = patch_urdf_mesh_paths_to_abs(os.path.abspath(URDF_PATH), PACKAGE_ROOTS)

robot = p.loadURDF(patched, useFixedBase=True, globalScaling=S)

# 2) 找 ee link index
link_name_to_idx = {}
for j in range(p.getNumJoints(robot)):
    info = p.getJointInfo(robot, j)
    lname = info[12].decode("utf-8")
    link_name_to_idx[lname] = j

for ee_name in [EE_LINK_NAME_1, EE_LINK_NAME_2]:
    ee = link_name_to_idx.get(ee_name, None)
    if ee is None:
        print("not found:", ee_name)
        continue

    # 3) AABB 是“当前碰撞体在世界的轴对齐包围盒”
    #    在 p.DIRECT 下机器人刚加载，姿态是初始姿态；足够用来取尺寸
    aabb_min, aabb_max = p.getAABB(robot, ee)
    aabb_min = np.array(aabb_min, dtype=float)
    aabb_max = np.array(aabb_max, dtype=float)

    # 4) 把“已经被 globalScaling 放大后的尺寸”除以 S，得到 URDF 原尺度参数
    size_world = (aabb_max - aabb_min)
    center_world = (aabb_max + aabb_min) * 0.5

    size_urdf = size_world / S
    center_urdf = center_world / S

    # 5) 建议稍微缩小一点，避免 box 比视觉大导致“提前碰撞”
    shrink = 0.90
    size_urdf = size_urdf * shrink

    print("\n=== Suggested collision box for", ee_name, "===")
    print('  <origin xyz="{:.6f} {:.6f} {:.6f}" rpy="0 0 0"/>'.format(*center_urdf.tolist()))
    print('  <geometry><box size="{:.6f} {:.6f} {:.6f}"/></geometry>'.format(*size_urdf.tolist()))

    link_state = p.getLinkState(robot, ee, computeForwardKinematics=True)
    link_pos = np.array(link_state[4], dtype=float)
    link_orn = link_state[5]
    R = np.array(p.getMatrixFromQuaternion(link_orn)).reshape(3,3)

    center_link = R.T @ (center_world - link_pos)

    # 如果你 loadURDF 时用了 globalScaling=S，这里要除以 S 再写回 URDF
    center_link_urdf = center_link / S
    print("center_link_urdf =", center_link_urdf)


p.disconnect()
