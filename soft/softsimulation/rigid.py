import time
import pybullet as p

#   把项目根目录塞进 sys.path（最省事）
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath

def create_static_cylinder(radius, height, base_pos, rgba=(0.7, 0.7, 0.7, 1.0)):
    col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
    vis_id = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=list(rgba))
    body_id = p.createMultiBody(
        baseMass=0.0,  # 关键：0 => 静态刚体（等价“焊死”）
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=base_pos,
        baseOrientation=(0, 0, 0, 1),
    )
    return body_id

def main():
    p.connect(p.GUI)
    
    p.setAdditionalSearchPath(getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    # 地面（静态刚体）
    p.loadURDF("plane.urdf")

    # 三个柱子：并排（沿 x 轴排开，你也可以改成沿 y 轴）
    radius = 0.02
    height = 0.30
    z0 = height / 2.0  # 让柱子“站”在地面上

    gap = 1.15  # 柱子中心间距（要 > 2*radius 才不会互相重叠）
    x_center = 0.0
    y_line = 0.0

    xs = [x_center - gap, x_center, x_center + gap]
    pillar_ids = []
    for x in xs:
        pillar_ids.append(create_static_cylinder(radius, height, base_pos=(x, y_line, z0)))

    # 摩擦（静态也可以设，影响接触行为）
    for bid in pillar_ids:
        p.changeDynamics(bid, -1, lateralFriction=1.0)

    p.resetDebugVisualizerCamera(
        cameraDistance=1.0,
        cameraYaw=35,
        cameraPitch=-25,
        cameraTargetPosition=[0, 0, 0.1],
    )

    while p.isConnected():
        p.stepSimulation()
        time.sleep(1.0 / 240.0)

if __name__ == "__main__":
    main()
