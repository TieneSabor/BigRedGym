"""Mesh-free Go2 kinematics for Unitree lowstate, without ROS/model packages."""

from pathlib import Path

import numpy as np
import pinocchio as pin


ROOT = Path(__file__).resolve().parents[5]
URDF = ROOT / "resources/robots/go2/urdf/go2.urdf"
LEGS = ("FL", "FR", "RL", "RR")
MOTOR_ORDER = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
FORCE_ORDER = np.array([1, 0, 3, 2])


class Go2Model:
    def __init__(self, urdf=URDF):
        self.model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        expected = [
            f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")
        ]
        if list(self.model.names)[2:] != expected:
            raise ValueError("Unexpected URDF motor ordering")
        self.feet = [self.model.getFrameId(f"{leg}_foot") for leg in LEGS]
        self.imu = self.model.getFrameId("imu")
        self.base = self.model.getFrameId("base")
        if max(self.feet + [self.imu, self.base]) >= self.model.nframes:
            raise ValueError("Missing required URDF frame")
        self.kinematics(np.zeros(12), np.zeros(12))
        self.imuMbase = self.data.oMf[self.imu].actInv(self.data.oMf[self.base])

    def kinematics(self, motor_q, motor_dq):
        q = pin.neutral(self.model)
        q[7:] = np.asarray(motor_q)[MOTOR_ORDER]
        v = np.r_[np.zeros(6), np.asarray(motor_dq)[MOTOR_ORDER]]
        pin.forwardKinematics(self.model, self.data, q, v)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        imu = self.data.oMf[self.imu]
        positions, covariances, base_positions = [], [], []
        for frame in self.feet:
            foot = self.data.oMf[frame]
            positions.append(imu.actInv(foot).translation.copy())
            # Express the translational Jacobian in IMU axes, not foot axes.
            jac = pin.getFrameJacobian(self.model, self.data, frame, pin.LOCAL)
            jac = imu.rotation.T @ foot.rotation @ jac[:3, 6:]
            covariances.append(jac @ jac.T)
            base_positions.append(
                self.data.oMf[self.base].actInv(foot).translation.copy()
            )
        return np.array(positions), np.array(covariances), np.array(base_positions)

    def initial_pose(self, quaternion_wxyz, foot_positions, foot_radius=0.022):
        quat = np.asarray(quaternion_wxyz, dtype=float)
        quat = quat / np.linalg.norm(quat)
        rotation = pin.Quaternion(*quat).toRotationMatrix()
        # Keep sensor yaw; set only the unobservable global translation gauge.
        base_z = foot_radius - np.mean((rotation @ foot_positions.T)[2])
        imu_position = np.array([0.0, 0.0, base_z])
        imu_position -= rotation @ self.imuMbase.translation
        return rotation, imu_position

    def stance_velocity(self, rotation, gyro, imu_feet):
        """Fit IMU world velocity under four stationary-foot constraints."""
        imu_rotation = self.data.oMf[self.imu].rotation
        joint_velocity = np.array(
            [
                imu_rotation.T
                @ pin.getFrameVelocity(
                    self.model, self.data, foot, pin.LOCAL_WORLD_ALIGNED
                ).linear
                for foot in self.feet
            ]
        )
        return -rotation @ np.mean(np.cross(gyro, imu_feet) + joint_velocity, axis=0)
