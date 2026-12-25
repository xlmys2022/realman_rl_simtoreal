"""随机起点的连续五目标 Reach。目标切换不重置物理状态。"""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import settings
from .control import IKResult, Kinematics, rotation_vector
from .simulation import (
    ControlCycleError,
    advance_control_cycle,
    check_motion,
    initialize,
    load_model,
    validate_target,
)


def encode_reach(actual, reference, target, origin_offset=0.0):
    """目标和当前位置以米表示。只对两个相对误差做 1 mm 尺度的 asinh 变换。"""
    error = np.concatenate([target - reference, reference - actual])
    obs = dict(
        observation=np.arcsinh(error / 0.001).astype(np.float32),
        achieved_goal=actual + origin_offset,
        desired_goal=target + origin_offset,
    )
    if not all(np.isfinite(x).all() for x in obs.values()):
        raise ValueError("Non-finite reach observation")
    return obs


class ReachEnv(gym.Env):
    def __init__(self, config=None):
        c = settings("reach")['environment'] if config is None else config
        self.model, self.joint_ids, self.actuator_ids = load_model(gravity_compensation=c['gravity_compensation'])
        self.data = initialize(self.model)
        self.kinematics = Kinematics(self.model)
        self.max_target_attempts = 64
        self.action_scale = c['action_scale']
        self.control_period = c['control_period']
        self.max_episode_steps = c['max_episode_steps']
        self.success_threshold = c['success_threshold']
        self.target_radius = c['target_radius']
        self.target_min_radius = c['target_min_radius']
        self.workspace_radius = c['workspace_radius']
        self.max_home_joint_delta = c['max_home_joint_delta']
        self.max_orientation_error = c['max_orientation_error']
        self.reward_progress_parameters = c['reward_progress_parameters']
        self.goals_per_episode = c['goals_per_episode']
        self.min_goal_distance = c['min_goal_distance']
        self.control_ik_iterations = c['control_ik_iterations']
        self.control_ik_damping = c['control_ik_damping']
        self.control_ik_seed_weight = c['control_ik_seed_weight']

        dt = self.model.opt.timestep
        self.physics_steps = round(self.control_period / dt)
        if not (
            self.physics_steps > 0
            and abs(self.physics_steps * dt - self.control_period) < 1e-12
            and 0 < self.action_scale <= 0.01
            and 0 < self.success_threshold < 0.005
            and self.goals_per_episode >= 1
            and self.max_episode_steps > 0
            and self.success_threshold < self.min_goal_distance < 2 * self.target_radius
            and 0 <= self.target_min_radius < self.target_radius <= self.workspace_radius
        ):
            raise ValueError('Invalid Reach configuration')
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Dict(
            {
                'observation': spaces.Box(-np.inf, np.inf, (6,), np.float32),
                'achieved_goal': spaces.Box(-np.inf, np.inf, (3,), np.float64),
                'desired_goal': spaces.Box(-np.inf, np.inf, (3,), np.float64),
            }
        )
        self._episode_done = True

    def _observation(self):
        actual = self.data.site_xpos[self.kinematics.site_id]
        return encode_reach(actual, self._command_position, self._goal)

    def _validate_joint_target(self, target):
        return validate_target(
            self.model, self.joint_ids, self.kinematics.home_q, target, max_home_delta=self.max_home_joint_delta
        )

    def _check_motion(self, result, target):
        return check_motion(
            self.model,
            self.data,
            self.joint_ids,
            self.actuator_ids,
            self.kinematics,
            result,
            target,
            max_translation=self.workspace_radius,
            max_home_delta=self.max_home_joint_delta,
        )

    def _solve_control_ik(self, target):
        result, waypoint = self._solve_rate_limited_ik(target)
        if result.success:
            return result, waypoint
        # A Cartesian increment can cross a local IK boundary even when a
        # shorter, rate-limited step remains valid. Backtrack in private IK
        # data; each accepted pose still passes the original motion checks.
        origin = self.kinematics.fk(self._joint_reference)[0]
        for fraction in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            candidate, point = self._solve_rate_limited_ik(origin + fraction * (target - origin))
            if candidate.success:
                return candidate, point
        return result, waypoint

    def _solve_rate_limited_ik(self, target):
        kin = self.kinematics
        seed = self._joint_reference
        parameters = dict(
            max_iterations=self.control_ik_iterations,
            damping=self.control_ik_damping,
            seed_weight=self.control_ik_seed_weight,
        )
        result = kin.solve_ik(target, seed, kin.home_rotation, **parameters)
        if not result.success:
            return result, target
        try:
            self._validate_joint_target(result.q)
        except ValueError:
            return result, target
        maximum = np.deg2rad(10) * self.control_period
        fraction = min(1.0, maximum / max(float(np.max(np.abs(result.q - seed))), 1e-30))
        if fraction == 1.0:
            return result, target
        origin = kin.fk(seed)[0]
        # Solve each issued pose on the Cartesian path. Limiting a distant
        # joint solution directly can distort the tool orientation between poses.
        for _ in range(16):
            waypoint = origin + fraction * (target - origin)
            candidate = kin.solve_ik(waypoint, seed, kin.home_rotation, position_tolerance=1e-6, **parameters)
            if candidate.success and np.max(np.abs(candidate.q - seed)) <= maximum + 1e-12:
                return candidate, waypoint
            fraction *= 0.5
        failure = IKResult(
            False,
            None,
            result.iterations,
            result.position_error,
            result.orientation_error,
            'No Cartesian IK step satisfies the joint command rate',
        )
        return failure, target

    def _sample_pose(self, data, seed_q):
        source_position = self.kinematics.fk(seed_q)[0]
        for _ in range(1, self.max_target_attempts + 1):
            direction = self.np_random.normal(size=3)
            length = float(np.linalg.norm(direction))
            if length == 0 or not np.isfinite(length):
                continue
            radius = np.cbrt(self.np_random.uniform(self.target_min_radius**3, self.target_radius**3))
            target = self.kinematics.home_position + direction * (radius / length)
            if np.linalg.norm(target - source_position) < self.min_goal_distance:
                continue
            result = self.kinematics.solve_ik(target, seed_q, self.kinematics.home_rotation)
            if not result.success or result.q is None:
                continue
            try:
                self._validate_joint_target(result.q)
            except ValueError:
                continue
            try:
                check_motion(
                    self.model,
                    data,
                    self.joint_ids,
                    self.actuator_ids,
                    self.kinematics,
                    result,
                    target,
                    max_translation=self.workspace_radius,
                    max_home_delta=self.max_home_joint_delta,
                )
            except ValueError as exc:
                continue
            return target, result.q.copy()
        raise RuntimeError('Cannot find a collision-free reach pose')

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._episode_done = True
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key('home').id)
        mujoco.mj_forward(self.model, self.data)
        # 独立规划整条序列，策略动作不会改变以后目标的随机采样。
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.data.qpos
        _, start = self._sample_pose(probe, self.kinematics.home_q.copy())
        q = start
        self.goal_plan = []
        for _ in range(self.goals_per_episode):
            probe.qpos[self.kinematics.qadr] = q
            mujoco.mj_forward(self.model, probe)
            goal, q = self._sample_pose(probe, q)
            self.goal_plan.append(goal)
        self.data.qpos[self.kinematics.qadr] = start
        self.data.ctrl[self.actuator_ids] = start
        mujoco.mj_forward(self.model, self.data)
        self._goal = self.goal_plan[0]
        self._command_position = self.data.site_xpos[self.kinematics.site_id].copy()
        self._joint_reference = start.copy()
        self._episode_done = False
        self._elapsed_steps = self.goals_completed = 0
        self._last_observation = self._observation()
        return self._last_observation, dict(goal_plan_m=np.array(self.goal_plan))

    def _reward(self, previous, current, success, failure):
        p = self.reward_progress_parameters
        before = np.linalg.norm(previous - self._goal, axis=-1)
        return float(
            p['w_progress'] * (before - current) / p['progress_scale']
            - p['w_distance'] * current / p['distance_scale']
            - p['step_cost']
            + p['success_bonus'] * success
            - p['safety_penalty'] * failure
        )

    def step(self, action):
        if self._episode_done:
            raise gym.error.ResetNeeded("Call reset() before step() or after an episode ends")
        action = np.asarray(action, dtype=float)
        if action.shape != (3,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Action must be three finite normalized values in [-1, 1]")
        self._elapsed_steps += 1
        previous_achieved = self._last_observation['achieved_goal'].copy()
        target = self._command_position + action * self.action_scale
        reason, detail, cycle = None, None, None

        def advance(reference, command=None):
            nonlocal reason, detail, cycle
            try:
                cycle = advance_control_cycle(
                    self.model,
                    self.data,
                    self.joint_ids,
                    self.actuator_ids,
                    reference,
                    physics_steps=self.physics_steps,
                    max_joint_delta=np.deg2rad(10) * self.control_period,
                )
                if command is not None:
                    self._command_position = command.copy()
                self._joint_reference = self.data.ctrl[self.actuator_ids].copy()
                actual_r = self.data.site_xmat[self.kinematics.site_id].reshape(3, 3)
                if (
                    np.linalg.norm(rotation_vector(self.kinematics.home_rotation, actual_r))
                    > self.max_orientation_error
                ):
                    reason, detail = (
                        "orientation_limit",
                        f"Actual orientation exceeded the {np.rad2deg(self.max_orientation_error):g} degree envelope",
                    )
            except ControlCycleError as exc:
                reason, detail, cycle = exc.reason, str(exc), exc.summary

        actual_q = self.data.qpos[self.kinematics.qadr]
        # The local experiment envelope is NOT a characterization of workspace.
        if not np.isfinite(actual_q).all() or not np.isfinite(self.data.qvel).all():
            reason, detail = "numerical_failure", "Non-finite actual joint state"
        elif np.any(actual_q < self.kinematics.limits[:, 0] - 1e-4) or np.any(
            actual_q > self.kinematics.limits[:, 1] + 1e-4
        ):
            reason, detail = "joint_limit", "Actual joint position exceeded the model limit tolerance"
        elif np.linalg.norm(target - self.kinematics.home_position) > self.workspace_radius + 1e-12:
            detail = f"Outside the {1000 * self.workspace_radius:g} mm experimental command envelope"
            reason = 'workspace_limit'
        elif np.linalg.norm(target) > self.kinematics.reach_bound:
            reason, detail = "unreachable_target", "Outside the conservative geometric reach bound"
        else:
            try:
                self._validate_joint_target(self._joint_reference)
            except ValueError as exc:
                reason, detail = "joint_limit", str(exc)
            if reason is None:
                result, control_target = self._solve_control_ik(target)
                if not result.success or result.q is None:
                    reason = (
                        "unreachable_target"
                        if result.reason == "Target exceeds conservative reach bound"
                        else "ik_failure"
                    )
                    detail = result.reason
                else:
                    try:
                        self._validate_joint_target(result.q)
                    except ValueError as exc:
                        reason, detail = "joint_limit", str(exc)
                    if reason is None:
                        try:
                            self._check_motion(result, control_target)
                        except ValueError as exc:
                            reason = "collision" if "collision" in str(exc).lower() else "ik_failure"
                            detail = str(exc)
                    if reason is None:
                        advance(result.q, control_target)

        try:
            obs = self._observation()
        except ValueError as exc:
            obs = self._last_observation
            reason, detail = 'numerical_failure', str(exc)
        # 本步奖励始终使用切换前的目标。目标切换后只更新下一步观测。
        distance = float(np.linalg.norm(obs['achieved_goal'] - self._goal, axis=-1))
        failure = reason is not None
        reached = not failure and distance <= self.success_threshold
        reward = self._reward(previous_achieved, distance, reached, failure)
        if reached:
            self.goals_completed += 1
            if self.goals_completed == self.goals_per_episode:
                reason = 'success'
            else:
                self._goal = self.goal_plan[self.goals_completed]
                self._elapsed_steps = 0
                obs = self._observation()
        terminated = reason is not None
        truncated = not terminated and self._elapsed_steps >= self.max_episode_steps
        if truncated:
            reason = 'time_limit'
        self._episode_done = terminated or truncated
        self._last_observation = obs
        info = dict(
            is_success=reason == 'success',
            termination_reason=reason,
            detail=detail,
            goals_completed=self.goals_completed,
            goals_planned=self.goals_per_episode,
            is_goal_success=reached,
            goal_changed=reached and not terminated,
            distance_m=distance,
            is_safety_failure=failure,
            physics_steps=0 if cycle is None else cycle['physics_steps'],
        )
        return obs, reward, terminated, truncated, info
