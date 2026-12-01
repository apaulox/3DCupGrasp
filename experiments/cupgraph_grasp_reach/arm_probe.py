"""Probe the fixed Panda arm against an empty table, using a TRAIN base prior."""

import math

import numpy as np


class ArmProbe:
    def __init__(self, base):
        import pybullet as p
        import pybullet_data

        self.p = p
        self.cid = p.connect(p.DIRECT)
        kw = {"physicsClientId": self.cid}
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), **kw)
        p.setTimeStep(1 / 240, **kw)
        p.setGravity(0, 0, -9.81, **kw)
        p.setPhysicsEngineParameter(numSolverIterations=150, deterministicOverlappingPairs=1, **kw)
        self.robot = p.loadURDF("franka_panda/panda.urdf", basePosition=base, useFixedBase=True, **kw)
        table = p.createCollisionShape(p.GEOM_BOX, halfExtents=[.54, .47, .025], **kw)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=table, basePosition=[.48, 0, -.025], **kw)
        self.initial = [0., -.45, 0., -2.10, 0., 1.75, .75]
        for joint, angle in enumerate(self.initial):
            p.resetJointState(self.robot, joint, angle, **kw)
        for joint in (9, 10):
            p.resetJointState(self.robot, joint, .04, **kw)
            p.changeDynamics(self.robot, joint, lateralFriction=2., spinningFriction=.02, **kw)
        limits = [p.getJointInfo(self.robot, i, **kw)[8:10] for i in range(7)]
        self.low, self.high = np.asarray(limits).T
        self._motors(self.initial)
        self._width(.08)
        self._steps(120)
        self.state = p.saveState(**kw)

    def _motors(self, goals):
        self.p.setJointMotorControlArray(
            self.robot, list(range(7)), self.p.POSITION_CONTROL, targetPositions=goals,
            forces=[220.] * 7, positionGains=[.08] * 7, physicsClientId=self.cid)

    def _width(self, width):
        self.p.setJointMotorControlArray(
            self.robot, [9, 10], self.p.POSITION_CONTROL, targetPositions=[width / 2] * 2,
            forces=[25.] * 2, physicsClientId=self.cid)

    def _steps(self, count):
        for _ in range(count):
            self.p.stepSimulation(physicsClientId=self.cid)

    def _state_at_tcp(self):
        p = self.p
        lk = p.getLinkState(self.robot, 11, computeForwardKinematics=True, physicsClientId=self.cid)
        z = np.asarray(p.getMatrixFromQuaternion(lk[5])).reshape(3, 3)
        return np.asarray(lk[4]), z, np.asarray(lk[5])

    def _target(self, position, q, width):
        joints = np.asarray(self.p.calculateInverseKinematics(
            self.robot, 11, targetPosition=position, targetOrientation=q, maxNumIterations=250,
            residualThreshold=1e-5, physicsClientId=self.cid)[:7])
        overflow = np.maximum(0., np.maximum(self.low-joints, joints-self.high))
        self._motors(joints)
        self._width(width)
        return overflow

    def probe(self, command):
        """Match the public controller through descent and empty closure."""
        self.p.restoreState(self.state, physicsClientId=self.cid)
        q = np.asarray(command["quaternion_xyzw"], dtype=float)
        q /= np.linalg.norm(q)
        goal = np.asarray(command["position_world"], dtype=float)
        angle = np.asarray(self.p.getMatrixFromQuaternion(q)).reshape(3, 3)
        width = command["opening_m"]
        pre = goal - angle[:, 2] * command["approach_distance_m"]
        plan = ([goal[0], goal[1], .45], pre, goal)
        overflow = []
        for waypoint in plan[:2]:
            overflow.append(self._target(waypoint, q, width))
            self._steps(110)
        overflow.append(self._target(plan[2], q, width))
        swept = []
        for _ in range(5):
            self._steps(34)
            swept.append(self._state_at_tcp())
        self._width(.004)
        self._steps(240)
        closed = self._state_at_tcp()
        before = swept[-1]
        errors = []
        for tcp, _, rotation in (before, closed):
            errors.extend([float(np.linalg.norm(goal-tcp)), float(tcp[2]-goal[2]),
                           float(2*math.acos(np.clip(abs(float(q @ rotation)), 0., 1.)))])
        excess = [v for p in overflow for v in (float(p.max()), int((p > .002).sum()))]
        joint = [self.p.getJointState(self.robot, i, physicsClientId=self.cid)[0] for i in range(7)]
        return swept, closed, [*errors, *excess, *joint]

    def close(self):
        if self.cid is not None:
            self.p.disconnect(self.cid)
            self.cid = None
