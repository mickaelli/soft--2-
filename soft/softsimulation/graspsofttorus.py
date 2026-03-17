import pybullet as p
import math

import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath

def disable_all_joint_motors(body_id: int):
    """把所有关节 motor 关掉（等价 C++ 里把 maxTorque=0）"""
    num = p.getNumJoints(body_id)
    for j in range(num):
        p.setJointMotorControl2(body_id, j, p.VELOCITY_CONTROL, force=0)


def print_joints(body_id: int, title=""):
    
    if title:
        print("\n====", title, "====")
    num = p.getNumJoints(body_id)
    print("body", body_id, "numJoints =", num)
    for j in range(num):
        info = p.getJointInfo(body_id, j)
        joint_name = info[1].decode("utf-8")
        link_name = info[12].decode("utf-8")
        joint_type = info[2]
        print(f"  joint[{j}] name={joint_name:30s} link={link_name:30s} type={joint_type}")


def add_one_motor_closed_loop_constraints(gripper_id: int):
    c1 = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=2,
        childBodyUniqueId=gripper_id,
        childLinkIndex=4,
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[-0.055, 0, 0.02],
        childFramePosition=[0, 0, 0],
    )

    c2 = p.createConstraint(
        parentBodyUniqueId=gripper_id,
        parentLinkIndex=3,
        childBodyUniqueId=gripper_id,
        childLinkIndex=6,
        jointType=p.JOINT_POINT2POINT,
        jointAxis=[0, 0, 0],
        parentFramePosition=[+0.055, 0, 0.02],
        childFramePosition=[0, 0, 0],
    )
    p.changeConstraint(c1, maxForce=3e4, erp=0.3)
    p.changeConstraint(c2, maxForce=3e4, erp=0.3)


    return c1, c2


p.connect(p.GUI)

p.setAdditionalSearchPath(getDataPath())


p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)
p.setGravity(0, 0, -10)
p.setTimeStep(1.0/240.0)
p.setPhysicsEngineParameter(
    fixedTimeStep=1.0/240.0,
    numSubSteps=8,
    numSolverIterations=200,
    sparseSdfVoxelSize=0.25,
)

planeId = p.loadURDF("plane.urdf", basePosition = [0,0,-2], baseOrientation = [0,0,0,1])

yaw = math.pi/3
pitch = math.pi/4
roll = math.pi/4

orn = p.getQuaternionFromEuler([roll, pitch, yaw])  
# torusId = p.loadURDF("torus_deform.urdf", [0,1,0.5], 
#                     flags=p.URDF_USE_SELF_COLLISION,     # 启用自碰撞
#                     globalScaling=0.5  # 调整urdf建模出来的大小 整体缩放 0.5 倍, scale too big will cause instability，soft body is not stable，建议不要太大，也不能太小，和urdf文件中设置的mass有关
#                     )

# torusId = p.loadSoftBody("ball.obj", 
#                         simFileName = "ball.vtk", 
#                         basePosition = [0,0,-1.5], 
#                         scale = 0.1, 
#                         mass = 0.1, 
#                         useNeoHookean = 1, 
#                         NeoHookeanMu = 400, 
#                         NeoHookeanLambda = 600, 
#                         NeoHookeanDamping = 0.01, 
#                         useSelfCollision = 1, 
#                         frictionCoeff = .5, 
#                         collisionMargin = 0.001)

torusId = p.loadSoftBody("torus/torus_textured.obj",
                    simFileName = "torus.vtk", 
                    basePosition = [0.01,0.01,-2], 
                    baseOrientation=orn,
                    mass = 0.1, 
                    scale = 0.1, 
                    useNeoHookean = 1, 
                    NeoHookeanMu = 400, 
                    NeoHookeanLambda = 600, 
                    NeoHookeanDamping = 0.01, 
                    collisionMargin = 0.006, 
                    useSelfCollision = 0,    
                    frictionCoeff = 0.5, 
                    repulsionStiffness = 800)


# 加载夹子
this_dir = os.path.dirname(os.path.abspath(__file__))
sdf_file = os.path.normpath(os.path.join(this_dir, "..", "assets", "mygripper", "wsg50_one_motor_gripper_new.sdf"))
bodies = p.loadSDF(sdf_file)
if not bodies:
    raise RuntimeError("loadSDF failed, returned empty list.")
gripper_id = bodies[0]

# 修改夹子初始姿态
gripper_pos = [0.0, 0.0, -1.0]   # 想放哪
gripper_orn = p.getQuaternionFromEuler([3.14159265, 0, 0])  # 想要的姿态

p.resetBasePositionAndOrientation(
    gripper_id,
    gripper_pos,
    gripper_orn
)

print_joints(gripper_id, "Loaded gripper joints")

disable_all_joint_motors(gripper_id)
add_one_motor_closed_loop_constraints(gripper_id)

# 调整夹子位置，GUI界面可视化
s_v = p.addUserDebugParameter("Vertical velocity", -2, 2, 0.0)
s_c = p.addUserDebugParameter("Closing velocity", -1, 1, 0.0)

vertical_joint = 0
closing_joint = 1

    # =========================
    # 减小夹爪注入能量（不改你的控制方式，只改力矩上限）
    # 800 对软体夹取太暴力，容易把系统推到数值不稳定区间
    # =========================
maxF_v = 30.0     # ✅ 改：原来 800
maxF_c = 80.0     # ✅ 改：原来 800（closing 最容易顶爆软体）


#####################################################################################
# 修改摩擦系数 friction
p.changeDynamics(planeId, -1, lateralFriction=1.5, spinningFriction=0.1, rollingFriction=0.0)

for link in range(-1, p.getNumJoints(gripper_id)):
    p.changeDynamics(gripper_id, link, lateralFriction=2.0, spinningFriction=0.2, rollingFriction=0.01)

# --- friction: torus (soft body) ---
# 主要靠 loadSoftBody 的 frictionCoeff（你已经设了）
# 可选补充（可能不支持）
try:
    p.changeDynamics(torusId, -1, lateralFriction=1.0, spinningFriction=0.05, rollingFriction=0.0)
except Exception as e:
    print("soft changeDynamics not supported:", e)
#####################################################################################

while p.isConnected():
    v_vertical = p.readUserDebugParameter(s_v)
    v_close = p.readUserDebugParameter(s_c)

    p.setJointMotorControl2(
            gripper_id,
            vertical_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=v_vertical,
            force=maxF_v
        )
    p.setJointMotorControl2(
            gripper_id,
            closing_joint,
            p.VELOCITY_CONTROL,
            targetVelocity=v_close,
            force=maxF_c
        )
    

    p.stepSimulation()

p.disconnect()