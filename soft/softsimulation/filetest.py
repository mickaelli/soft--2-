import pybullet as p

physicsClient = p.connect(p.GUI)
p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)

p.setGravity(0, 0, -10)
planeOrn = [0,0,0,1]

planeId = p.loadURDF("plane.urdf", [0,0,-2],planeOrn)
boxId = p.loadURDF("cube.urdf", [0,3,2],useMaximalCoordinates = True)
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

p.setTimeStep(1.0/240.0)
p.setPhysicsEngineParameter(
    fixedTimeStep=1.0/240.0,   # 或保持你 0.001 也行，但建议统一 setTimeStep
    numSubSteps=8,            # 抗瞬移：越大越不容易炸（但会更慢）
    numSolverIterations=200,   # 关键：迭代次数，提高约束/接触收敛
    sparseSdfVoxelSize=0.15,   # 适当更细一点，碰撞更稳（会慢一点）
)

while p.isConnected():

  # 推进一步仿真（相当于模拟一个 timeStep）
  p.stepSimulation()  
  p.setGravity(0,0,-10)

