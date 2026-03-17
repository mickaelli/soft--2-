import numpy as np

def load_obj_vertices(obj_path: str):
    verts = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # 顶点行：v x y z
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    x, y, z = map(float, parts[1:4])
                    verts.append([x, y, z])
    if not verts:
        raise ValueError(f"No vertices found in {obj_path}")
    return np.asarray(verts, dtype=np.float64)

def compute_local_cbb_size(obj_path: str, mesh_scale=(1.0, 1.0, 1.0)):
    V = load_obj_vertices(obj_path)

    vmin = V.min(axis=0)
    vmax = V.max(axis=0)

    size_local = (vmax - vmin) * np.asarray(mesh_scale, dtype=np.float64)
    # size_local = [Lx, Ly, Lz] in the OBJ local coordinates
    return size_local, vmin, vmax

if __name__ == "__main__":
    obj_path = r"C:\Users\18075\Desktop\soft\assets\dvrk_model\meshes_obj\Classic\PSM\tool_wrist_sca_link_2.obj"
    mesh_scale = (1.0, 1.0, 1.0)  # 如果你在 bullet 里用了 meshScale，就填同样的

    size, vmin, vmax = compute_local_cbb_size(obj_path, mesh_scale)
    print("Local CBB size (L,W,H) =", size[0], size[1], size[2])
    print("Local bounds min =", vmin, "max =", vmax)
