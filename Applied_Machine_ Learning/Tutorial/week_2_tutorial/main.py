# import pybullet as p
# import time
# import pybullet_data

# physicsClient = p.connect(p.GUI)

# p.setAdditionalSearchPath(pybullet_data.getDataPath())
# p.setGravity(0,0,-10)

# planeId = p.loadURDF("plane.urdf")

# startPos = [0,0,1]
# startOrientation = p.getQuaternionFromEuler([0,0,0])

# boxId = p.loadURDF("r2d2.urdf", startPos, startOrientation)

# p.resetBasePositionAndOrientation(boxId, startPos, startOrientation)

# for i in range(10000):
#     p.stepSimulation()
#     time.sleep(1./240.)

# cubePos, cubeOrn = p.getBasePositionAndOrientation(boxId)
# print(cubePos, cubeOrn)

# p.disconnect()



import pybullet as p
import time
import pybullet_data
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

physicsClient = p.connect(p.GUI)
p.setGravity(0, 0, -10)
planeId = p.loadURDF(os.path.join(pybullet_data.getDataPath(), "plane.urdf"))

urdf_path = "cube.urdf"
print("Attempting to load:", os.path.abspath(urdf_path))
startPos = [0, 0, 5]
startOrientation = p.getQuaternionFromEuler([0, 0, 0])
cubeId = p.loadURDF(urdf_path, startPos, startOrientation)

for i in range(10000):
    p.stepSimulation()
    time.sleep(1./240.)

cubePos, cubeOrn = p.getBasePositionAndOrientation(cubeId)
print("Final position:", cubePos)
print("Final orientation:", cubeOrn)
p.disconnect()