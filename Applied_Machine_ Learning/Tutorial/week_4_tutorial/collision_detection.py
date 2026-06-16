import time
import numpy as np
import pybullet as pyb
import pybullet_data
import pyb_utils

# Time resolution of step
TIMESTEP = 1.0 / 60

# Memory buffer for stabilising observation input under sensor noise or GUI failure
LAST_VALID_Q = None

# Function to define our environment 
def load_environment(client_id):

    pyb.setTimeStep(TIMESTEP, physicsClientId=client_id)

    pyb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)

    # Base plane geometry
    ground_id = pyb.loadURDF(
        "plane.urdf",
        [0, 0, 0],
        useFixedBase=True,
        physicsClientId=client_id,
    )

    # Loading the robotic arm rigig body, which is our "agent"
    kuka_id = pyb.loadURDF(
        "kuka_iiwa/model.urdf",
        [0, 0, 0],
        useFixedBase=True,
        physicsClientId=client_id,
    )

    robot = pyb_utils.Robot(kuka_id, client_id=client_id)

    # Defining our obstacles, which can be used for collision detection
    cube1_id = pyb.loadURDF("cube.urdf", [1, 1, 0.5], useFixedBase=True, physicsClientId=client_id)
    cube2_id = pyb.loadURDF("cube.urdf", [-1, -1, 0.5], useFixedBase=True, physicsClientId=client_id)
    cube3_id = pyb.loadURDF("cube.urdf", [1, -1, 0.5], useFixedBase=True, physicsClientId=client_id)

    obstacles = {
        "ground": ground_id,
        "cube1": cube1_id,
        "cube2": cube2_id,
        "cube3": cube3_id,
    }

    return robot, obstacles

# Defining GUI sliders for joint configuration, "action space"
def create_robot_params_gui(robot):

    params = {}

    # Iterate over joints
    for name in robot.moveable_joint_names:

        # Define range of movement and start values
        param_id = pyb.addUserDebugParameter(
            paramName=name,
            rangeMin=-2 * np.pi,
            rangeMax=2 * np.pi,
            startValue=0,
            physicsClientId=robot.client_id,
        )

        params[name] = param_id

    return params

# Define parameter and slider for collison threshold
def create_collision_margin_slider(client_id):

    return pyb.addUserDebugParameter(
        paramName="collision_margin",
        rangeMin=0,
        rangeMax=0.2,
        startValue=0.01,
        physicsClientId=client_id,
    )

# Reading the current actions
def read_robot_params_gui(robot_params_gui, client_id):

    global LAST_VALID_Q

    values = []

    for i, (name, param_id) in enumerate(robot_params_gui.items()):

        try:
            value = pyb.readUserDebugParameter(param_id, physicsClientId=client_id)

        except Exception:
            # Sensor robustness: handling missing or unstable observations
            if LAST_VALID_Q is not None:
                value = LAST_VALID_Q[i]
            else:
                value = 0.0

        values.append(value)

    values = np.array(values)
    LAST_VALID_Q = values.copy()

    return values

# Defining the main simulation loop
def main():

    # Visualisation client
    gui_id = pyb.connect(pyb.GUI)

    time.sleep(1.0)

    pyb.configureDebugVisualizer(pyb.COV_ENABLE_GUI, 1, physicsClientId=gui_id)

    # Headless physics client, using direct mode for efficient computation of collisions and distances
    col_id = pyb.connect(pyb.DIRECT)

    # Instantiate environments
    robot, _ = load_environment(gui_id)
    col_robot, col_obstacles = load_environment(col_id)

    # Actions and safety sliders
    collision_margin_param_gui = create_collision_margin_slider(gui_id)
    robot_params_gui = create_robot_params_gui(robot)

    # Define collision detection system
    link7 = (col_robot.uid, "lbr_iiwa_link_7")

    col_detector = pyb_utils.CollisionDetector(
        col_id,
        [
            (link7, col_obstacles["ground"]),
            (link7, col_obstacles["cube1"]),
            (link7, col_obstacles["cube2"]),
            (link7, col_obstacles["cube3"]),
        ],
    )

    last_dists = None

    # Defining RL interaction loop
    while True:

        # Action selection
        q = read_robot_params_gui(robot_params_gui, client_id=gui_id)

        # State transition
        col_robot.reset_joint_configuration(q)

        # Perception - binary collision sensor
        try:
            collision_margin = pyb.readUserDebugParameter(collision_margin_param_gui, physicsClientId=gui_id)
        except Exception:
            collision_margin = 0.01

        in_collision = col_detector.in_collision(margin=collision_margin)
        # This acts as a termination / penalty condition in RL

        # Action filtering when collsion detected 
        if not in_collision:
            robot.reset_joint_configuration(q)
        else:
            pyb.addUserDebugText(
                text="Avoiding collision",
                textPosition=[0, 0, 1.5],
                textColorRGB=[1, 0, 0],
                textSize=2,
                lifeTime=0.2,
                physicsClientId=gui_id,
            )

        # Continuos distance vector
        dists = col_detector.compute_distances()

        if last_dists is None or not np.allclose(last_dists, dists):
            print(f"Distance to obstacles = {dists}")
            last_dists = dists.copy()
            # Logging state-dependent environmental feedback

        time.sleep(TIMESTEP)


if __name__ == "__main__":
    main()