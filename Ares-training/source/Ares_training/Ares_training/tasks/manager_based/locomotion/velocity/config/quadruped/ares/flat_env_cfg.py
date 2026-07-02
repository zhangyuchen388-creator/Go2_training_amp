# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

from isaaclab.utils import configclass

from Ares_training.tasks.manager_based.locomotion.velocity import mdp

from .rough_env_cfg import AresRoughEnvCfg


@configclass
class AresFlatEnvCfg(AresRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.base_height_l2.params["sensor_cfg"] = None
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.curriculum.terrain_levels = None
        self.events.randomize_reset_base.params = self._zero_reset_base_ranges()
        self.rewards.action_rate_l2.func = mdp.action_rate_l2_ungated
        self.rewards.action_rate_l2.weight = -0.03

        if self.__class__.__name__ == "AresFlatEnvCfg":
            self.disable_zero_weight_rewards()
