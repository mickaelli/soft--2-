import os
import time
import numpy as np
import pybullet as p
import pybullet_data


# =========================
# 小工具：位姿/变换
# =========================
def quat_to_mat(q):
    """四元数 -> 3x3 旋转矩阵"""
    return np.array(p.getMatrixFromQuaternion(q), dtype=np.float64).reshape(3, 3)

def tf_mul(pos_a, orn_a, pos_b, orn_b):
    """
    组合两个刚体变换：T = Ta * Tb
    输入/输出都是 (pos, orn) 形式
    """
    pa = np.array(pos_a, dtype=np.float64)
    pb = np.array(pos_b, dtype=np.float64)
    Ra = quat_to_mat(orn_a)
    # pos = pa + Ra * pb
    p_out = pa + Ra @ pb
    orn_out = p.multiplyTransforms([0, 0, 0], orn_a, [0, 0, 0], orn_b)[1]
    return p_out.tolist(), orn_out

def tf_apply(pos, orn, pts_local):
    """把局部点 pts_local (N,3) 通过 (pos,orn) 变换到世界坐标"""
    R = quat_to_mat(orn)
    pos = np.array(pos, dtype=np.float64)
    return (pts_local @ R.T) + pos  # (N,3)


# =========================
# 画 box 的 12 条棱
# =========================
BOX_EDGE_IDXS = [
    (0, 1), (1, 3), (3, 2), (2, 0),  # bottom
    (4, 5), (5, 7), (7, 6), (6, 4),  # top
    (0, 4), (1, 5), (2, 6), (3, 7)   # vertical
]

def box_corners_from_half_extents(half_extents):
    """
    half_extents = (hx, hy, hz)
    返回 8 个角点（局部坐标），顺序固定，配合 BOX_EDGE_IDXS 用
    """
    hx, hy, hz = half_extents
    return np.array([
        [-hx, -hy, -hz],  # 0
        [ hx, -hy, -hz],  # 1
        [-hx,  hy, -hz],  # 2
        [ hx,  hy, -hz],  # 3
        [-hx, -hy,  hz],  # 4
        [ hx, -hy,  hz],  # 5
        [-hx,  hy,  hz],  # 6
        [ hx,  hy,  hz],  # 7
    ], dtype=np.float64)


# =========================
# link 名称 -> link index
# =========================
def build_link_name_to_index(body_id):
    name_to_idx = {}
    num_joints = p.getNumJoints(body_id)
    for ji in range(num_joints):
        info = p.getJointInfo(body_id, ji)
        # jointInfo[12] 是 child link name
        link_name = info[12].decode("utf-8")
        name_to_idx[link_name] = ji
    # base link 特殊：用 -1
    name_to_idx["__base__"] = -1
    return name_to_idx


# =========================
# 主逻辑：提取指定 link 的 collision box，并画棱
# =========================
def get_link_world_tf(body_id, link_idx):
    """
    返回 link 坐标系在 world 下的 (pos, orn)
    - link_idx = -1 表示 base
    """
    if link_idx == -1:
        pos, orn = p.getBasePositionAndOrientation(body_id)
        return pos, orn
    else:
        # linkState[4]=worldLinkFramePosition, [5]=worldLinkFrameOrientation
        ls = p.getLinkState(body_id, link_idx, computeForwardKinematics=True)
        return ls[4], ls[5]

def extract_box_collisions(body_id, link_idx):
    """
    从指定 link 的 collision shape data 中筛选出 BOX
    返回 list，每个元素包含：
      - half_extents
      - localFramePos, localFrameOrn  (collision 相对于 link frame 的位姿)
    """
    out = []
    shape_data = p.getCollisionShapeData(body_id, link_idx)
    for sd in shape_data:
        # sd: (bodyUniqueId, linkIndex, geomType, dimensions, filename, localFramePos, localFrameOrn)
        geom_type = sd[2]
        dims = sd[3]
        local_pos = sd[5]
        local_orn = sd[6]

        if geom_type == p.GEOM_BOX:
            # dims 对 BOX 是 half extents (hx,hy,hz)
            half_extents = dims
            out.append({
                "half_extents": half_extents,
                "local_pos": local_pos,
                "local_orn": local_orn,
            })
    return out

def draw_boxes_wireframe(body_id, target_link_indices, life_time=0, line_width=2.0, color=(1, 0, 0)):
    """
    对 target_link_indices 中每个 link 的 collision BOX 画棱
    返回一个 line_id 缓存结构，方便后续 update（替换同一批线）
    """
    cache = []  # 每个 box 对应 12 条线的 id 列表

    for link_idx in target_link_indices:
        boxes = extract_box_collisions(body_id, link_idx)
        for b in boxes:
            half_extents = b["half_extents"]
            corners_local_box = box_corners_from_half_extents(half_extents)

            # 1) world_T_link
            w_pos_link, w_orn_link = get_link_world_tf(body_id, link_idx)

            # 2) link_T_collision (collision local frame)
            l_pos_col, l_orn_col = b["local_pos"], b["local_orn"]

            # 3) world_T_collision = world_T_link * link_T_collision
            w_pos_col, w_orn_col = tf_mul(w_pos_link, w_orn_link, l_pos_col, l_orn_col)

            # 4) corners in world
            corners_world = tf_apply(w_pos_col, w_orn_col, corners_local_box)

            # 5) draw 12 edges
            line_ids = []
            for i, j in BOX_EDGE_IDXS:
                a = corners_world[i].tolist()
                c = corners_world[j].tolist()
                lid = p.addUserDebugLine(
                    a, c,
                    lineColorRGB=color,
                    lineWidth=line_width,
                    lifeTime=life_time
                )
                line_ids.append(lid)

            cache.append({
                "link_idx": link_idx,
                "box": b,
                "line_ids": line_ids,
            })

    return cache

def update_wireframes(body_id, cache, life_time=0, line_width=2.0, color=(1, 0, 0)):
    """
    用 replaceItemUniqueId 更新已有线段，避免每帧无限 addUserDebugLine
    """
    for item in cache:
        link_idx = item["link_idx"]
        b = item["box"]
        line_ids = item["line_ids"]

        half_extents = b["half_extents"]
        corners_local_box = box_corners_from_half_extents(half_extents)

        w_pos_link, w_orn_link = get_link_world_tf(body_id, link_idx)
        w_pos_col, w_orn_col = tf_mul(w_pos_link, w_orn_link, b["local_pos"], b["local_orn"])
        corners_world = tf_apply(w_pos_col, w_orn_col, corners_local_box)

        for k, (i, j) in enumerate(BOX_EDGE_IDXS):
            a = corners_world[i].tolist()
            c = corners_world[j].tolist()
            p.addUserDebugLine(
                a, c,
                lineColorRGB=color,
                lineWidth=line_width,
                lifeTime=life_time,
                replaceItemUniqueId=line_ids[k]
            )


# =========================
# Demo 主程序
# =========================
def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # ====== 你改这里：URDF 路径 & 资源路径 ======
    this_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.normpath(os.path.join(this_dir, "../assets"))
    URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision_box.urdf"))

    urdf_path = URDF_PATH  # 改成你的 urdf
    # 如果你的 URDF 用到了 package:// 或相对 mesh 路径，建议：
    # p.setAdditionalSearchPath("你的assets根目录")  # 或者在 loadURDF 前做绝对路径 patch

    flags = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_MAINTAIN_LINK_ORDER
    robot_id = p.loadURDF(urdf_path, useFixedBase=True, flags=flags)

    # ====== 你改这里：指定要看的 link 名称 ======
    target_link_names = [
        "PSM1_tool_wrist_sca_ee_link_1",
        "PSM1_tool_wrist_sca_ee_link_2",
        # "__base__",   # 想看 base collision 就写这个
    ]

    name_to_idx = build_link_name_to_index(robot_id)

    # 把名称转为 index（不存在就跳过并提示）
    target_link_indices = []
    for nm in target_link_names:
        if nm not in name_to_idx:
            print(f"[WARN] link name not found in loaded URDF: {nm}")
            continue
        target_link_indices.append(name_to_idx[nm])

    if not target_link_indices:
        print("[WARN] No valid target links. Please set target_link_names correctly.")
        # 仍然跑起来方便你看关节名字
        print("Available link names:")
        for k in sorted(name_to_idx.keys()):
            if k != "__base__":
                print("  ", k)

    # 第一次画线（lifeTime=0 表示永久；我们用 replace 更新）
    cache = draw_boxes_wireframe(
        robot_id,
        target_link_indices,
        life_time=0,
        line_width=2.0,
        color=(1, 0, 0)
    )

    # 主循环：仿真 + 更新线框
    dt = 1.0 / 240.0
    while True:
        p.stepSimulation()
        update_wireframes(
            robot_id,
            cache,
            life_time=0,
            line_width=2.0,
            color=(1, 0, 0)
        )
        time.sleep(dt)


if __name__ == "__main__":
    main()
