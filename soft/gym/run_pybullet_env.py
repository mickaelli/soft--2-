import time
import numpy as np
import pybullet_envs  # noqa: F401
from pybullet_envs.bullet.kukaGymEnv import KukaGymEnv

# 如果你是 numpy2.x 才需要这个；numpy1.24 会有 deprecation warning，但不影响
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

env = KukaGymEnv(renders=True, isDiscrete=False)
obs = env.reset()
print("obs shape:", getattr(obs, "shape", None))

for _ in range(2000):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)  # 老 API：4 个返回值
    if done:
        obs = env.reset()
    time.sleep(1.0 / 240.0)

env.close()
