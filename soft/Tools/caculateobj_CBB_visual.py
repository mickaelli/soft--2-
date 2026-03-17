import time
import numpy as np
import pybullet as p
import pybullet_data


# -----------------------------
# 1) OBJ 顶点读取（只读 v 行）
# -----------------------------
def load_obj_vertices(obj_path: str) -> np.ndarray:
    verts = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    x, y, z = map(float, parts[1:4])
                    verts.append([x, y, z])
    if not verts:
        raise ValueError(f"No vertices found in OBJ: {obj_path}")
    return np.asarray(verts, dtype=np.float64)


# ---------------------------------------
# 2) 计算 CBB（局部坐标系下包围盒）
# ---------------------------------------
def compute_local_cbb_from_obj(obj_path: str, mesh_scale=(1.0, 1.0, 1.0)):
    V = load_obj_vertices(obj_path)
    vmin = V.min(axis=0)
    vmax = V.max(axis=0)

    s = np.asarray(mesh_scale, dtype=np.float64)
    vmin_s = vmin * s
    vmax_s = vmax * s

    size = vmax_s - vmin_s  # [Lx, Ly, Lz] in OBJ local coordinates
    return vmin_s, vmax_s, size


# ---------------------------------------
# 3) CBB 8 角点（局部坐标系）
# ---------------------------------------
def corners_from_minmax(vmin, vmax):
    xmin, ymin, zmin = vmin
    xmax, ymax, zmax = vmax
    return np.array([
        [xmin, ymin, zmin],  # 0
        [xmax, ymin, zmin],  # 1
        [xmin, ymax, zmin],  # 2
        [xmax, ymax, zmin],  # 3
        [xmin, ymin, zmax],  # 4
        [xmax, ymin, zmax],  # 5
        [xmin, ymax, zmax],  # 6
        [xmax, ymax, zmax],  # 7
    ], dtype=np.float64)


BOX_EDGE_IDXS = [
    (0, 1), (1, 3), (3, 2), (2, 0),  # bottom
    (4, 5), (5, 7), (7, 6), (6, 4),  # top
    (0, 4), (1, 5), (2, 6), (3, 7)   # vertical
]


# ---------------------------------------
# 4) 变换：local pts -> world pts
# ---------------------------------------
def quat_to_mat(q):
    return np.array(p.getMatrixFromQuaternion(q), dtype=np.float64).reshape(3, 3)

def transform_points(pos, orn, pts_local: np.ndarray) -> np.ndarray:
    R = quat_to_mat(orn)
    t = np.asarray(pos, dtype=np.float64)
    return pts_local @ R.T + t


# ---------------------------------------
# 5) 画 / 更新线框（12条棱）
# ---------------------------------------
def draw_wireframe_box(corners_world: np.ndarray, color=(1, 0, 0), width=2.0, life_time=0, replace_ids=None):
    """
    corners_world: (8,3)
    replace_ids: 若提供长度=12的 line id，则用 replace 更新；否则新建
    """
    line_ids = []
    for k, (i, j) in enumerate(BOX_EDGE_IDXS):
        a = corners_world[i].tolist()
        b = corners_world[j].tolist()
        if replace_ids is None:
            lid = p.addUserDebugLine(a, b, lineColorRGB=color, lineWidth=width, lifeTime=life_time)
        else:
            lid = p.addUserDebugLine(a, b, lineColorRGB=color, lineWidth=width, lifeTime=life_time,
                                     replaceItemUniqueId=replace_ids[k])
        line_ids.append(lid)
    return line_ids


# ---------------------------------------
# 6) 画 / 更新坐标系（3根轴线）
# ---------------------------------------
def draw_frame_axes(origin, orn, axis_len=0.05, width=3.0, life_time=0, replace_ids=None):
    """
    在 origin + orn 表示的坐标系下画 XYZ 三根轴（RGB）
    replace_ids: 若提供长度=3的 line id，则用 replace 更新；否则新建
    返回 line_ids (len=3): [x_line, y_line, z_line]
    """
    R = quat_to_mat(orn)
    o = np.asarray(origin, dtype=np.float64)

    # 局部坐标系三根轴在世界下的方向（单位向量）
    ex = R @ np.array([1.0, 0.0, 0.0])
    ey = R @ np.array([0.0, 1.0, 0.0])
    ez = R @ np.array([0.0, 0.0, 1.0])

    x_end = (o + axis_len * ex).tolist()
    y_end = (o + axis_len * ey).tolist()
    z_end = (o + axis_len * ez).tolist()
    o_list = o.tolist()

    colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]  # X红 Y绿 Z蓝
    ends = [x_end, y_end, z_end]

    ids = []
    for k in range(3):
        if replace_ids is None:
            lid = p.addUserDebugLine(o_list, ends[k], lineColorRGB=colors[k], lineWidth=width, lifeTime=life_time)
        else:
            lid = p.addUserDebugLine(o_list, ends[k], lineColorRGB=colors[k], lineWidth=width, lifeTime=life_time,
                                     replaceItemUniqueId=replace_ids[k])
        ids.append(lid)
    return ids


def main():
    # ============================
    # 你只需要改这里：
    # ============================
    OBJ_PATH = r"C:\Users\18075\Desktop\soft\assets\dvrk_model\meshes_obj\Classic\PSM\tool_wrist_sca_link_2.obj"
                # 改成你的 obj 路径
    MESH_SCALE = (1.0, 1.0, 1.0)          # mesh 缩放（等比/非等比均可）
    BASE_POS = (0.0, 0.0, 0.2)
    BASE_ORN = p.getQuaternionFromEuler((0.3, 0.6, 0.2))
    MASS = 0.0                            # 0 = 静态；>0 可掉落
    AXIS_LEN_LOCAL = 0.10                 # 局部坐标系轴长度（按你的模型尺度调）
    AXIS_LEN_WORLD = 0.20                 # 世界坐标系轴长度

    SHOW_WORLD_AABB = True                # 打印世界AABB尺寸（会随旋转变化）

    # ============================
    # PyBullet 初始化
    # ============================
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # ============================
    # 载入 OBJ（visual + collision）
    # ============================
    col_id = p.createCollisionShape(p.GEOM_MESH, fileName=OBJ_PATH, meshScale=MESH_SCALE)
    vis_id = p.createVisualShape(p.GEOM_MESH, fileName=OBJ_PATH, meshScale=MESH_SCALE)

    body_id = p.createMultiBody(
        baseMass=MASS,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=BASE_POS,
        baseOrientation=BASE_ORN
    )

    # ============================
    # 计算 local CBB（模型坐标系）
    # ============================
    vmin_s, vmax_s, size = compute_local_cbb_from_obj(OBJ_PATH, mesh_scale=MESH_SCALE)
    
    # 修正，只保留夹子部分
    vmax_s[0] = 0.0
    vmin_s[0] /= 2
    size = vmax_s - vmin_s
    Lx, Ly, Lz = size.tolist()
    print("\n=== Local CBB (in OBJ local frame) ===")
    print(f"min = {vmin_s}, max = {vmax_s}")
    print(f"CBB size (L, W, H) = ({Lx:.6g}, {Ly:.6g}, {Lz:.6g})")
    print("注意：单位取决于你的 OBJ（m/mm）。\n")

    if SHOW_WORLD_AABB:
        aabb_min, aabb_max = p.getAABB(body_id, -1)
        wx = aabb_max[0] - aabb_min[0]
        wy = aabb_max[1] - aabb_min[1]
        wz = aabb_max[2] - aabb_min[2]
        print("=== World AABB (axis-aligned in world) ===")
        print(f"World AABB size = ({wx:.6g}, {wy:.6g}, {wz:.6g})\n")

    # ============================
    # 准备画线：CBB 棱线 + 坐标系
    # ============================
    corners_local = corners_from_minmax(vmin_s, vmax_s)
    cbb_line_ids = None
    local_axis_ids = None
    world_axis_ids = None

    dt = 1.0 / 240.0

    while True:
        p.stepSimulation()

        # 当前物体位姿
        pos, orn = p.getBasePositionAndOrientation(body_id)

        # --- 1) CBB wireframe（跟随物体姿态） ---
        corners_world = transform_points(pos, orn, corners_local)
        cbb_line_ids = draw_wireframe_box(
            corners_world,
            color=(1, 0, 0),
            width=2.0,
            life_time=0,
            replace_ids=cbb_line_ids
        )

        # --- 2) 物体局部坐标系（RGB） ---
        local_axis_ids = draw_frame_axes(
            origin=pos,
            orn=orn,
            axis_len=AXIS_LEN_LOCAL,
            width=3.0,
            life_time=0,
            replace_ids=local_axis_ids
        )

        # --- 3) 世界坐标系（画在原点，单位四元数） ---
        world_axis_ids = draw_frame_axes(
            origin=(0, 0, 0),
            orn=(0, 0, 0, 1),
            axis_len=AXIS_LEN_WORLD,
            width=2.0,
            life_time=0,
            replace_ids=world_axis_ids
        )

        time.sleep(dt)


if __name__ == "__main__":
    main()
