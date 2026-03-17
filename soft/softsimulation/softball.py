import pybullet as p
import os
from pybullet_data import getDataPath

# 连接到 PyBullet：GUI 表示打开可视化窗口
physicsClient = p.connect(p.GUI)

# 设置“额外搜索路径”，这样可以直接 loadURDF("plane.urdf") 之类
p.setAdditionalSearchPath(getDataPath())
print("PyBullet 额外搜索路径：", getDataPath())

# 重置仿真，并且启用“可变形体/软体世界”
# 关键点：如果不加 RESET_USE_DEFORMABLE_WORLD，loadSoftBody 要么失败，要么软体碰撞/行为不对
p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)

# 设置重力（世界坐标系 z 轴向下）
p.setGravity(0, 0, -10)

# 地面的朝向（四元数 x,y,z,w）
# 这里是单位四元数，表示无旋转
# 也可以用 p.getQuaternionFromEuler([roll,pitch,yaw]) 得到四元数
planeOrn = [0,0,0,1]#p.getQuaternionFromEuler([0.3,0,0]) 

# 加载地面：plane.urdf
# 位置 [0,0,-2] 表示地面整体下移 2 米
planeId = p.loadURDF("plane.urdf", [0,0,-2],planeOrn)

# 加载一个刚体立方体（URDF 里定义了碰撞形状/质量等）
# 初始位置 [0,3,2]
# useMaximalCoordinates=True：用“最大坐标”方式表示刚体（更直接，但对关节系统不适用）
boxId = p.loadURDF("cube.urdf", [0,3,2],useMaximalCoordinates = True)

# 加载软体：ball.obj 是三角网格（visual/mesh），PyBullet 会把它作为可变形体
# simFileName="ball.vtk"：用于内部仿真数据（例如保存/调试用），有些示例会写
# basePosition：软体整体初始位置
# scale：网格缩放
# mass：总质量（会分配到节点/粒子）
# useNeoHookean=1：使用 Neo-Hookean 超弹性材料模型（更像真实橡胶/软组织）
# NeoHookeanMu/Lambda：材料参数（越大越“硬”）
# NeoHookeanDamping：材料阻尼（越大越不容易抖）
# useSelfCollision=1：启用“软体自碰撞”（防止自己穿自己）
# frictionCoeff：摩擦系数（软体与接触物体的摩擦）
# collisionMargin：碰撞裕度（越小越贴近网格，但太小可能更不稳定/更容易穿）

ballId = p.loadSoftBody("ball.obj", 
                        simFileName = "ball.vtk", 
                        basePosition = [0,0,-1], 
                        scale = 0.5, 
                        mass = 4, 
                        useNeoHookean = 1, 
                        NeoHookeanMu = 400, 
                        NeoHookeanLambda = 600, 
                        NeoHookeanDamping = 0.01, 
                        useSelfCollision = 1, 
                        frictionCoeff = .5, 
                        collisionMargin = 0.001)

# 1. 定义要查找的文件名
target_filename = "ball.obj"  # 替换成你要找的文件名

# 2. 获取当前目录下的所有文件/文件夹名称
current_dir_items = getDataPath()  # "." 代表当前工作目录

# 3. 遍历并查找目标文件（排除文件夹）
found_file_path = None
for item in current_dir_items:
    # 先判断是否是文件（避免把文件夹当成文件）
    if os.path.isfile(item):
        # 匹配文件名
        if item == target_filename:
            # 获取文件的绝对路径（更直观）
            found_file_path = os.path.abspath(item)
            break

# 4. 输出结果
if found_file_path:
    print(f"✅ 找到文件：{found_file_path}")
else:
    print(f"❌ 未找到文件：{target_filename}")

# ballId = p.loadSoftBody("ball.obj", 
#                         simFileName = "ball.vtk", 
#                         basePosition = [0,0,1], 
#                         scale = 0.5, 
#                         mass = 4, 
#                         useNeoHookean = 1, 
#                         NeoHookeanMu = 400, 
#                         NeoHookeanLambda = 600, 
#                         NeoHookeanDamping = 0.01, 
#                         useSelfCollision = 1, 
#                         frictionCoeff = .5, 
#                         collisionMargin = 0.001)

# 设置仿真步长：1ms（1000Hz）
# 步长越小越稳定，但越慢
p.setTimeStep(1.0/240.0)

# 设置物理引擎参数：
# sparseSdfVoxelSize：用于“稀疏 SDF”体素尺寸（主要影响软体相关碰撞/距离场）
# 一般：体素更大 -> 更快更粗糙；更小 -> 更精细但更慢
p.setPhysicsEngineParameter(
    fixedTimeStep=1.0/240.0,   # 或保持你 0.001 也行，但建议统一 setTimeStep
    numSubSteps=8,            # 抗瞬移：越大越不容易炸（但会更慢）
    numSolverIterations=200,   # 关键：迭代次数，提高约束/接触收敛
    sparseSdfVoxelSize=0.15,   # 适当更细一点，碰撞更稳（会慢一点）
)

# 可选：开启性能日志（profiling），输出到 perf.json
#logId = p.startStateLogging(p.STATE_LOGGING_PROFILE_TIMINGS, "perf.json")

# 主循环：只要还连接着 GUI，就持续推进仿真
while p.isConnected():

  # 推进一步仿真（相当于模拟一个 timeStep）
  p.stepSimulation()  
  # 注意：可视化窗口有时会出现“顶点闪烁/撕裂”的伪影
    # 原因：渲染线程在读软体顶点的同时，物理线程在更新顶点
    # 解决：单步渲染（更稳但更慢）
  # p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)

  # 这里每帧又 setGravity 一次，其实没必要（除非你想动态改重力）
  p.setGravity(0,0,-10)

  # 如果你想限制到类似 240Hz 实时播放，可以 sleep
  #sleep(1./240.)
  
#p.resetSimulation()

# 可选：停止日志
#p.stopStateLogging(logId)
