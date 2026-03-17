import pybullet as p
import pybullet_data
import numpy as np

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 例子：加载一个 obj 作为 mesh 碰撞体（也可以 loadURDF 之后用 getAABB(body, link)）
obj_path = r"C:\Users\18075\Desktop\soft\assets\dvrk_model\meshes_obj\Classic\PSM\tool_wrist_sca_link_2.obj"
col = p.createCollisionShape(p.GEOM_MESH, fileName=obj_path, meshScale=[1,1,1])
vis = p.createVisualShape(p.GEOM_MESH, fileName=obj_path, meshScale=[1,1,1])
bid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                        basePosition=[0,0,0], baseOrientation=[0,0,0,1])

aabb_min, aabb_max = p.getAABB(bid, -1)
size = np.array(aabb_max) - np.array(aabb_min)
print("AABB L,W,H =", size[0], size[1], size[2])
