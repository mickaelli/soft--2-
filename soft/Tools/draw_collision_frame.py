import pybullet as p
import os
import tempfile
import xml.etree.ElementTree as ET

def build_link_name_to_index(body_id: int):
    name2idx = {}
    for j in range(p.getNumJoints(body_id)):
        info = p.getJointInfo(body_id, j)
        link_name = info[12].decode("utf-8")  # child link name
        name2idx[link_name] = j              # ✅ 在 PyBullet 里 linkIndex == jointIndex(对非base link)
    name2idx["__base__"] = -1               # base link 用 -1
    return name2idx

def patch_urdf_mesh_paths_to_abs(urdf_abs: str) -> str:
    """
    把 URDF 内 mesh filename 全部改为绝对路径，避免 Bullet 找不到模型资源。
    """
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

def resolve_package_uri(uri: str) -> str:
    """把 package://xxx 转成 PACKAGE_ROOTS 下的真实文件路径（若找不到就原样返回）。"""
    if not uri.startswith("package://"):
        return uri
    rest = uri[len("package://"):]
    for root in PACKAGE_ROOTS:
        cand = os.path.join(root, rest)
        if os.path.exists(cand):
            return cand
    return uri

def get_name_maps(robot_id):
    """
    返回：
      joint_name_to_idx: 关节名 -> jointIndex
      link_name_to_idx : link名  -> jointIndex（注意 Bullet 用“关节索引”标识 link）
      movable_joint_idxs: 所有可控（revolute/prismatic）关节索引列表
    """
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

DT = 1.0/240.0
PHYSICS_PARAM = dict(
    fixedTimeStep=DT,
    numSolverIterations=300,
    numSubSteps=8,

    # 下面这些在 Quickstart 里有说明：contactSlop/allowedCcdPenetration 等可以改善接触稳定性
    # contactSlop：小于该阈值的接触位置修正不会被强行“纠正”，通常更稳定
    contactSlop=0.001,
    allowedCcdPenetration=0.001,
    contactBreakingThreshold=0.02,

    # ERP（误差修正率）：太大容易“硬顶/弹”，太小又会软塌
    erp=0.2,
    contactERP=0.2,
    frictionERP=0.2,

    # warmStarting：用上一帧的冲量初始化求解（更稳）
    warmStartingFactor=0.8,
)

this_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.normpath(os.path.join(this_dir, "../assets"))
URDF_PATH = os.path.normpath(os.path.join(assets_dir, "dvrk_model/urdf/Classic/PSM1_obj_collision.urdf"))

# package:// 搜索根目录（必须包含 dvrk_model 所在父目录）
PACKAGE_ROOTS = [assets_dir]

urdf_abs = os.path.abspath(URDF_PATH)
if not os.path.exists(urdf_abs):
    raise FileNotFoundError(f"URDF not found: {urdf_abs}")

patched_urdf = patch_urdf_mesh_paths_to_abs(urdf_abs)


p.connect(p.GUI)
p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)
p.setGravity(0, 0, -9.81)
p.setTimeStep(DT)
p.setPhysicsEngineParameter(**PHYSICS_PARAM)

robot_id = p.loadURDF(
        patched_urdf,
        useFixedBase=True
    )

# -------------------------
# C) 打印关节和 link 信息
# -------------------------
print("=============================================================")
print("Robot joints and links:")
for j in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, j)
    joint_name = info[1].decode("utf-8")
    link_name  = info[12].decode("utf-8")  # child link name
    print(f"j={j:2d}  joint={joint_name:30s}  link={link_name}")
print("=============================================================")
# -------------------------
# D) Name maps / indices
# -------------------------
joint_name_to_idx, link_name_to_idx, movable_joint_idxs = get_name_maps(robot_id)

# 末端“夹持面”材质（可能有的 link 才设置）
ee1 = link_name_to_idx.get("PSM1_tool_wrist_sca_ee_link_1", None)
ee2 = link_name_to_idx.get("PSM1_tool_wrist_sca_ee_link_2", None)

ee0 = 8
ee1 = 9
ee2 = 10

p.setCollisionFilterPair(robot_id, robot_id, 9, 10, 0)

print("ee1 collision:", p.getCollisionShapeData(robot_id, ee1))
print("ee2 collision:", p.getCollisionShapeData(robot_id, ee2))

print("AABB ee1:", p.getAABB(robot_id, 9))
print("AABB ee2:", p.getAABB(robot_id, 10))

print("ee1 link pos", p.getLinkState(robot_id, 9, computeForwardKinematics=True)[4])
print("ee2 link pos", p.getLinkState(robot_id, 10, computeForwardKinematics=True)[4])
