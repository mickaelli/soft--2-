import pybullet as p
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../soft
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from assets import getDataPath

"""
    关联屏幕和物理引擎
    关联文件加载路径
"""
p.connect(p.GUI)
p.setAdditionalSearchPath(getDataPath())

"""
    设置软体物理仿真世界参数
"""
p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)
p.setGravity(0, 0, -10)
p.setTimeStep(1.0/240.0)
p.setPhysicsEngineParameter(
    fixedTimeStep=1.0/240.0,   # 或保持你 0.001 也行，但建议统一 setTimeStep
    numSubSteps=4,            # 抗瞬移：越大越不容易炸（但会更慢）
    numSolverIterations=200,   # 关键：迭代次数，提高约束/接触收敛
    sparseSdfVoxelSize=0.25,   # 适当更细一点，碰撞更稳（会慢一点）
)

"""
    加载物体
"""
# 1、加载地面(刚体)
p.loadURDF("plane.urdf", basePosition = [0,0,-2], baseOrientation = [0,0,0,1])

# 2、加载软体球体
# for i in range(1):
#     ballId = p.loadSoftBody("ball.obj",
#                         simFileName = "ball.vtk", 
#                         basePosition = [0,0,-1 + i * 1.0], 
#                         scale = 0.5, 
#                         mass = 4, 
#                         useNeoHookean = 1, 
#                         NeoHookeanMu = 400, 
#                         NeoHookeanLambda = 600, 
#                         NeoHookeanDamping = 0.01, 
#                         useSelfCollision = 0, 
#                         frictionCoeff = .5, 
#                         collisionMargin = 0.001)

# 3、加载带贴图的软体甜甜圈
# -------------------- 纹理贴图（texture） --------------------
# 加载纹理图片，返回一个 textureUniqueId（整数 ID）
tex = p.loadTexture("uvmap.png")

# -------------------- 方式 1：直接加载“软体 torus 网格” --------------------
# loadSoftBody：把一个网格 obj 作为软体（可变形体）加载
# "torus/torus_textured.obj" 既可以有几何也可以有 UV（用来贴纹理）
# simFileName="torus.vtk"：仿真/导出用的文件名（示例里常见）
#
# 物理参数：
# mass=3：软体总质量
# useNeoHookean=1：Neo-Hookean 超弹性材料模型
# Mu/Lambda：材料参数（越大越硬，越容易反弹；过大也更可能不稳定）
# Damping：阻尼（抑制抖动/爆炸）
# collisionMargin：碰撞裕度（太小容易穿，太大像隔空接触）
# useSelfCollision：软体自碰撞（防止自己穿自己，但更耗计算、极端拉扯更易“爆”）
# frictionCoeff：摩擦系数（与地面/刚体接触时）
# repulsionStiffness：排斥刚度（接触时“顶开”对方的力度，太大也容易弹飞）
torusId = p.loadSoftBody("torus/torus_textured.obj", 
                         simFileName="torus.vtk", 
                         mass = 3, 
                         useNeoHookean = 1, 
                         NeoHookeanMu = 600, 
                         NeoHookeanLambda = 12000, 
                         NeoHookeanDamping = 0.01, 
                         collisionMargin = 0.006, 
                         useSelfCollision = 0, 
                         frictionCoeff = 0.5, 
                         repulsionStiffness = 3000)
# 给这个软体的“视觉形状”贴纹理
# changeVisualShape：只影响渲染外观，不影响物理
# linkIndex=-1 表示 base（这个 soft body 通常只有一个可视对象）
# rgbaColor=[1,1,1,1]：保持白色，避免把纹理染色变暗
# textureUniqueId=tex：把 tex 贴到这个物体上
# flags=0：这里是 visual shape 的 flags（这个 demo 没启用额外视觉标志）
p.changeVisualShape(torusId, -1, rgbaColor=[1,1,1,1], textureUniqueId=tex, flags=0)

# -------------------- 方式 2：加载一个“URDF 定义的可变形 torus” --------------------
# 这里不是 loadSoftBody，而是 loadURDF("torus_deform.urdf")
# 说明这个 URDF 文件里定义了某种“deformable/soft”对象（Bullet 示例里有这种 demo）
#   
# flags=p.URDF_USE_SELF_COLLISION：这是 URDF 加载的 flags（按位开关）
# 意味着：启用这个 URDF 物体内部的自碰撞（比如不同 link 或内部碰撞体之间）
torusId2 = p.loadURDF("torus_deform.urdf", [0,1,0.5], 
                    flags=p.URDF_USE_SELF_COLLISION     # 启用自碰撞
                    )

# 同样给 bunny2 的 base 贴纹理
p.changeVisualShape(torusId2, -1, rgbaColor=[1,1,1,1], textureUniqueId=tex, flags=0)

"""
    运行仿真
"""
while p.isConnected():
    p.stepSimulation()

p.disconnect()