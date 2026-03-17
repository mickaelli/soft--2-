import os
import numpy as np

def obj_bbox_size(obj_path: str):
    vs = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # OBJ 顶点行：v x y z
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    x, y, z = map(float, parts[1:4])
                    vs.append([x, y, z])

    if not vs:
        raise RuntimeError(f"No vertices found in OBJ: {obj_path}")

    v = np.array(vs, dtype=np.float64)
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    size = vmax - vmin
    center = 0.5 * (vmin + vmax)
    return vmin, vmax, size, center

if __name__ == "__main__":
    this_dir = os.path.dirname(os.path.abspath(__file__))
    # 你需要把 package://dvrk_model 映射到你本机的实际路径
    DVRK_MODEL_DIR = r"E:\IT-Furnace\OpenGl\mindray\Bullet\bullet3\examples\pybullet\Myexamples\softsimulation\mechanical_arm\dvrk_model\meshes_obj\Classic\PSM\tool_wrist_sca_link_2.obj"  # TODO: 改成你的真实路径

    obj_path = os.path.join(DVRK_MODEL_DIR)

    vmin, vmax, size, center = obj_bbox_size(obj_path)
    print("OBJ:", obj_path)
    print("vmin:", vmin)
    print("vmax:", vmax)
    print("size(dx,dy,dz):", size)
    print("center:", center)

    # 如果你想直接生成 URDF box size 字符串：
    print(f'URDF <box size="{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}"/>')
