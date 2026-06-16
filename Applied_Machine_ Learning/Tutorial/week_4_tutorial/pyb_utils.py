import pybullet as pyb


class Robot:
    def __init__(self, uid, client_id=0):
        self.uid = uid
        self.client_id = client_id

        self.moveable_joint_names = []
        self.moveable_joint_indices = []
        self.link_name_to_index = {}

        num_joints = pyb.getNumJoints(self.uid, physicsClientId=self.client_id)

        for i in range(num_joints):
            info = pyb.getJointInfo(self.uid, i, physicsClientId=self.client_id)

            joint_name = info[1].decode("utf-8")
            joint_type = info[2]
            link_name = info[12].decode("utf-8")

            self.link_name_to_index[link_name] = i

            if joint_type in [pyb.JOINT_REVOLUTE, pyb.JOINT_PRISMATIC]:
                self.moveable_joint_names.append(joint_name)
                self.moveable_joint_indices.append(i)

    def reset_joint_configuration(self, q):
        for joint_index, value in zip(self.moveable_joint_indices, q):
            pyb.resetJointState(
                self.uid,
                joint_index,
                targetValue=float(value),
                physicsClientId=self.client_id,
            )


class CollisionDetector:
    def __init__(self, client_id, collision_pairs):
        self.client_id = client_id
        self.collision_pairs = collision_pairs

    def _resolve_body_link(self, item):
        if isinstance(item, tuple):
            body_id, link_name = item

            num_joints = pyb.getNumJoints(body_id, physicsClientId=self.client_id)

            for i in range(num_joints):
                info = pyb.getJointInfo(body_id, i, physicsClientId=self.client_id)
                current_link_name = info[12].decode("utf-8")

                if current_link_name == link_name:
                    return body_id, i

            raise ValueError(f"Link name not found: {link_name}")

        return item, -1

    def in_collision(self, margin=0.0):
        for a, b in self.collision_pairs:
            body_a, link_a = self._resolve_body_link(a)
            body_b, link_b = self._resolve_body_link(b)

            points = pyb.getClosestPoints(
                bodyA=body_a,
                bodyB=body_b,
                distance=margin,
                linkIndexA=link_a,
                linkIndexB=link_b,
                physicsClientId=self.client_id,
            )

            if len(points) > 0:
                return True

        return False

    def compute_distances(self):
        distances = []

        for a, b in self.collision_pairs:
            body_a, link_a = self._resolve_body_link(a)
            body_b, link_b = self._resolve_body_link(b)

            points = pyb.getClosestPoints(
                bodyA=body_a,
                bodyB=body_b,
                distance=10.0,
                linkIndexA=link_a,
                linkIndexB=link_b,
                physicsClientId=self.client_id,
            )

            if points:
                min_dist = min(point[8] for point in points)
            else:
                min_dist = 10.0

            distances.append(min_dist)

        return distances