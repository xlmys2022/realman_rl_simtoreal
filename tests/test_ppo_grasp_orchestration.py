"""纯 PPO 回合仅传递策略输出，并保持人工确认、现场限界和故障止停。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from realman_rl_simtoreal.deployment.ppo_grasp import execute_ppo_grasp
from realman_rl_simtoreal.hardware.safety import MotionLimits, MotionSafetyError
from realman_rl_simtoreal.tasks.grasp.tabletop_policy_io import VisualPolicyProprioception


class PPOGraspOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.limits = MotionLimits((0., -.1, -.1), (.5, .1, .2), np.eye(4), 1, .005, .01, 5.)
        tcp = np.array([.3, 0., .04])
        self.sample = VisualPolicyProprioception(2., tcp, np.zeros(3), .06, 0., .06, tcp, 1.)
        self.transport = Mock()
        self.transport.check_ready.return_value = dict(collision_stage=4, workspace_calibrated=True)
        self.transport.capture_confirmed_start.return_value = ('paired frame', self.sample, np.eye(3))
        self.transport.advance_policy_cycle.return_value = self.sample
        self.policy = Mock(checkpoint_sha256='test')
        self.policy.config = SimpleNamespace(control_period=.05, max_steps=1600)
        self.policy.calibration = SimpleNamespace(T_flange_tcp=np.eye(4))
        self.policy.start.return_value = dict(status='policy_request', cycle=0, scheduled_s=2.,
            action=[.25, 0., 0., -.1], sim_envelope_ik_candidate_base_m=[.3002, 0., .04], jaw_target_m=.05985)
        self.policy.step.return_value = dict(status='hold_estimated_requires_independent_confirmation', physical_success=None)

    def test_human_cancellation_precedes_capture_and_transmission(self):
        with self.assertRaisesRegex(MotionSafetyError, '未获人工确认'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, lambda *_: False)
        self.transport.capture_confirmed_start.assert_not_called()
        self.transport.advance_policy_cycle.assert_not_called()

    def test_only_policy_requests_are_dispatched(self):
        confirm = Mock(return_value=True)
        result = execute_ppo_grasp(self.policy, self.transport, self.limits, confirm)
        self.assertEqual(confirm.call_args.args[0], 'ppo_grasp')
        self.assertEqual(confirm.call_args.args[1]['control_period_s'], .05)
        self.transport.advance_policy_cycle.assert_called_once_with(cycle=0, scheduled_s=2.,
            normalized_action=[.25, 0., 0., -.1], tcp_candidate_base_m=[.3002, 0., .04], jaw_target_m=.05985)
        self.transport.stop_and_hold.assert_called_once_with(result['status'])
        self.assertIsNone(result['physical_success'])

    def test_workspace_rejection_sends_no_request(self):
        self.policy.start.return_value['sim_envelope_ik_candidate_base_m'] = [.7, 0., .04]
        with self.assertRaisesRegex(MotionSafetyError, '工作空间'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, lambda *_: True)
        self.transport.advance_policy_cycle.assert_not_called()

    def test_ambiguous_transmission_failure_stops(self):
        self.transport.advance_policy_cycle.side_effect = TimeoutError('late receiver')
        with self.assertRaisesRegex(TimeoutError, 'late receiver'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, lambda *_: True)
        self.transport.stop_and_hold.assert_called_once_with('ppo_fault')
        self.policy.step.assert_not_called()


if __name__ == '__main__':
    unittest.main()
