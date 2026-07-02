# AMP_for_hardware 结构说明与 Ares-training 对照

本文档说明 `AMP_for_hardware` 的目录结构、每个主要文件的职责，并标出 `Ares-training` 中是否已有相似实现。

注意：

- 仓库里的实际目录名是 `AMP_for_hardware`，不是全小写的 `amp_for_hardware`。
- `AMP_for_hardware` 是 Isaac Gym + legged_gym + 仓库内置 rsl_rl 的 AMP 训练工程。
- `Ares-training` 是 Isaac Lab extension + manager-based MDP + 外部 `rsl-rl-lib` 的训练工程。
- `AMP_for_hardware` 的 AMP 核心包括 mocap 数据加载、AMP discriminator、AMPPPO、AMP runner 和 reference state initialization；`Ares-training` 当前没有仓库内 AMP 判别器/动作数据加载器/AMPPPO 的等价实现。

## 总体结构

```text
AMP_for_hardware/
├── README.md                         # 项目说明、安装、训练/回放命令
├── setup.py                          # legged_gym Python 包安装脚本
├── datasets/                         # AMP 专家动作数据
├── legged_gym/                       # Isaac Gym 机器人环境、任务注册、脚本、工具
├── rsl_rl/                           # 仓库内置 RSL-RL 和 AMP PPO 实现
├── resources/robots/a1/              # Unitree A1 URDF/mesh 资产
├── logs/                             # 示例 checkpoint 和导出的 policy，运行产物
└── licenses/                         # 第三方资产/依赖 license
```

`Ares-training` 对应的主要结构是：

```text
Ares-training/
├── source/Ares_training/                         # Isaac Lab extension 包
│   └── Ares_training/
│       ├── assets/                               # Deep Robotics 机器人资产配置
│       └── tasks/manager_based/locomotion/velocity/
│           ├── velocity_env_cfg.py               # 通用速度跟踪 MDP 配置
│           ├── mdp/                              # command/reward/event/observation 函数
│           └── config/quadruped/ares/            # Ares flat/rough 任务与 PPO 配置
├── scripts/reinforcement_learning/rsl_rl/        # Isaac Lab RSL-RL train/play/cli
├── scripts/tools/                                # 检查、对比、导出工具
└── deep_robotics_model/                          # Ares/Lite3/M20/X30 机器人模型资源
```

## 关键架构差异

| 方面 | AMP_for_hardware | Ares-training |
| --- | --- | --- |
| 仿真框架 | Isaac Gym Preview 3 | Isaac Lab / Isaac Sim |
| 环境风格 | `LeggedRobot(BaseTask)` 手写 VecEnv | `ManagerBasedRLEnv` + manager-based 配置 |
| 任务注册 | `task_registry.register("a1_amp", ...)` | `gym.register("Flat-Ares-v0"/"Rough-Ares-v0", ...)` |
| 强化学习库 | 仓库内置 `AMP_for_hardware/rsl_rl` | 外部 `rsl-rl-lib` + `isaaclab_rl.rsl_rl` |
| PPO 配置 | Python nested class: `LeggedRobotCfgPPO` | Isaac Lab `@configclass`: `RslRlOnPolicyRunnerCfg` |
| AMP 支持 | 有：`AMPLoader`、`AMPDiscriminator`、`AMPPPO`、`AMPOnPolicyRunner` | 当前无仓库内对应实现 |
| 机器人资产 | A1 URDF/DAE | Ares/Lite3/M20/X30 URDF/USD/MJCF/STL |
| 奖励方式 | task reward 可与 discriminator reward 混合 | 主要是手工 reward shaping 和 gait/phase reward |

## 顶层文件

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `README.md` | AMP 论文工程说明、安装 Isaac Gym、安装 `rsl_rl` 和 `legged_gym`、训练/回放/录制命令、添加新环境说明。 | `Ares-training/README.md`，说明 Isaac Lab extension、Ares 任务、训练/回放/导出命令。 |
| `setup.py` | 安装 `legged_gym` 包，依赖 `isaacgym`、`rsl-rl`、`matplotlib`。 | `Ares-training/source/Ares_training/setup.py` 是 extension 包安装脚本；`Ares-training/pyproject.toml` 和 `source/Ares_training/pyproject.toml` 提供格式/项目元数据。 |
| `LICENSE` | AMP_for_hardware 项目许可证。 | `Ares-training/deep_robotics_model/LICENSE.txt` 和各源文件 SPDX；没有完全同名职责的顶层 license 文件。 |
| `.gitignore`, `.gitattributes`, `.github/ISSUE_TEMPLATE/bug_report.md` | Git 配置和 issue 模板。 | `Ares-training/.gitignore`, `.gitattributes`, `.pre-commit-config.yaml` 等项目维护文件。 |

## datasets

| AMP_for_hardware 文件/目录 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `datasets/mocap_motions/*.txt` | AMP 专家动作片段。文件内容是 JSON 风格 motion，包含 `Frames`、`FrameDuration`、`MotionWeight`，被 `AMPLoader` 加载用于判别器专家样本和 reference state initialization。包括 `leftturn0.txt`、`rightturn0.txt`、`trot0.txt`、`trot1.txt`、`pace0.txt`、`pace1.txt`。 | 无。`Ares-training` 当前没有 mocap/AMP expert dataset 目录，也没有读取这些 motion frame 的 loader。 |
| `datasets/hopturn/hopturn.txt` | 另一组动作数据，格式同样用于 AMP 风格 motion 数据。当前 `A1AMPCfg` 默认 glob 是 `datasets/mocap_motions/*`，不会自动包含该目录。 | 无。 |

## legged_gym 包

### 包入口和任务注册

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `legged_gym/__init__.py` | 定义 `LEGGED_GYM_ROOT_DIR` 和 `LEGGED_GYM_ENVS_DIR`，供配置里的资产路径、日志路径使用。 | `source/Ares_training/Ares_training/assets/__init__.py` 定义 `ISAACLAB_ASSETS_EXT_DIR`、`ISAACLAB_ASSETS_DATA_DIR`；`Ares_training/__init__.py` 是扩展包入口。 |
| `legged_gym/envs/__init__.py` | 导入 A1 配置，注册两个任务：`a1` 和 `a1_amp`。二者都使用 `LeggedRobot` 环境类，区别在 env/train cfg。 | `source/Ares_training/Ares_training/tasks/__init__.py` 自动 import 子包触发注册；`.../config/quadruped/ares/__init__.py` 用 `gym.register` 注册 `Flat-Ares-v0` 和 `Rough-Ares-v0`。 |
| `legged_gym/utils/task_registry.py` | 自定义任务注册器。负责保存 env cfg/train cfg，创建 Isaac Gym 环境，构造 `OnPolicyRunner` 或 `AMPOnPolicyRunner`，处理日志路径和 resume checkpoint。 | Isaac Lab 的 `gym.register` + `hydra_task_config` + `load_cfg_from_registry` 承担类似职责。直接对应文件主要是 `.../config/quadruped/ares/__init__.py`、`scripts/reinforcement_learning/rsl_rl/train.py`、`scripts/reinforcement_learning/rsl_rl/cli_args.py`。 |

### 环境基类和配置

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `legged_gym/envs/base/base_config.py` | 简单配置基类，提供递归初始化 nested config class 的能力。 | Isaac Lab 使用 `@configclass`，没有同名文件；类似职责分散在 Isaac Lab 外部库和 `velocity_env_cfg.py` 的配置类中。 |
| `legged_gym/envs/base/base_task.py` | Isaac Gym RL task 基类。创建 gym/sim/viewer，分配 obs/reward/reset/episode buffers，定义 `reset`、`step`、`render` 抽象接口。 | Ares 直接使用外部 `isaaclab.envs:ManagerBasedRLEnv`，仓库内没有等价环境基类。`velocity_env_cfg.py` 只配置 manager-based 环境，不实现 step loop。 |
| `legged_gym/envs/base/legged_robot_config.py` | 通用腿式机器人配置。包含 env、terrain、commands、init_state、control、asset、domain_rand、rewards、normalization、noise、viewer、sim，以及 PPO 的 policy/algorithm/runner 配置。 | `source/Ares_training/.../velocity_env_cfg.py` 是最接近的通用环境配置；`.../config/quadruped/ares/agents/rsl_rl_ppo_cfg.py` 对应 PPO 配置。 |
| `legged_gym/envs/base/legged_robot.py` | AMP_for_hardware 最核心环境实现。负责创建 terrain/env、读取 Isaac Gym tensors、PD 控制、仿真 step、观测、reward、termination、reset、terrain curriculum、command curriculum、domain randomization、push、AMP reference reset、AMP observation。 | Ares 没有单文件等价实现。类似能力由 Isaac Lab manager 系统加 `velocity_env_cfg.py`、`mdp/events.py`、`mdp/rewards.py`、`mdp/observations.py`、`mdp/curriculums.py`、`mdp/commands.py` 共同承担。 |
| `legged_gym/envs/base/observation_buffer.py` | 保存多步历史观测，用于把历史帧拼接成 policy obs。`A1AMPCfg` 当前 `include_history_steps=None`，默认不启用。 | Ares 当前配置没有同名历史观测 buffer；可通过 Isaac Lab observation terms 或 wrappers 实现类似功能。 |

### A1 任务配置

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `legged_gym/envs/a1/a1_config.py` | A1 rough baseline 配置。设置 A1 初始姿态、PD 参数、URDF 路径、contact body、reward scale、PPO experiment name。任务名 `a1`。 | `source/Ares_training/.../config/quadruped/ares/rough_env_cfg.py` 是 Ares rough 机器人任务配置；如果对照四足 velocity task，则也可参考 `.../config/quadruped/deeprobotics_lite3/rough_env_cfg.py`。 |
| `legged_gym/envs/a1/a1_amp_config.py` | A1 AMP 任务配置。设置平地、42 维 policy obs、48 维 critic obs、reference state initialization、mocap motion files、domain randomization、AMP runner、AMPPPO、AMP reward coefficient、preload transitions、discriminator hidden dims、最小 std。任务名 `a1_amp`。 | Ares 没有 AMP 等价配置。环境部分可对照 `.../config/quadruped/ares/flat_env_cfg.py` 或 `rough_env_cfg.py`；PPO 部分可对照 `.../config/quadruped/ares/agents/rsl_rl_ppo_cfg.py`。AMP 专属字段没有现成对应。 |

### 脚本

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `legged_gym/scripts/train.py` | 训练入口。解析 Isaac Gym/RL 参数，按 task name 创建 env 和 runner，执行 `learn(max_iterations)`。 | `scripts/reinforcement_learning/rsl_rl/train.py`。Ares 版本负责启动 Isaac Sim App、Hydra 载入 env/agent cfg、构造 `RslRlVecEnvWrapper` 和外部 `OnPolicyRunner`、保存 yaml 配置。 |
| `legged_gym/scripts/play.py` | 回放入口。降低 env 数量、关闭噪声/随机化/push、加载 checkpoint、导出 TorchScript policy、记录状态曲线。 | `scripts/reinforcement_learning/rsl_rl/play.py`。Ares 版本支持 checkpoint 回放、键盘控制、JIT/ONNX 导出、视频录制。 |
| `legged_gym/scripts/record_policy.py` | 单环境录制策略表现，围绕机器人旋转相机，可写帧并生成视频。 | `scripts/reinforcement_learning/rsl_rl/play.py --video` 覆盖主要录制能力；Ares 没有单独 `record_policy.py`。 |
| `legged_gym/tests/test_env.py` | 简单环境测试/调试脚本，创建任务、step、可导出 policy、记录 reward/state。 | `scripts/tools/check_ares_standing.py` 可做 Ares 初始站立和诊断；`scripts/tools/list_envs.py` 可验证任务注册。 |

### 工具

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `legged_gym/utils/helpers.py` | 配置 class/dict 转换、CLI 参数解析、随机种子、Isaac Gym sim params、checkpoint 路径、CLI 覆盖 cfg、TorchScript policy 导出。 | `scripts/reinforcement_learning/rsl_rl/cli_args.py` 负责 RSL-RL CLI 覆盖；`train.py`/`play.py` 处理 checkpoint 和导出；Isaac Lab 外部工具处理 sim cfg。 |
| `legged_gym/utils/logger.py` | 回放时记录状态和 reward，用 matplotlib 画速度、关节、接触力、力矩曲线。 | Ares 没有同名 logger；训练日志由外部 RSL-RL logger/TensorBoard/W&B/Neptune 处理，诊断可参考 `scripts/tools/check_ares_standing.py`。 |
| `legged_gym/utils/math.py` | 四元数 yaw 旋转、角度 wrap、平方根分布随机数等小工具。 | Ares 多数数学函数来自 `isaaclab.utils.math`；仓库内 `scripts/reinforcement_learning/rl_utils.py` 只含 reindex 和 camera follow。 |
| `legged_gym/utils/terrain.py` | Isaac Gym heightfield/trimesh terrain 生成器。支持 curriculum、随机地形、指定地形、斜坡、楼梯、离散障碍、gap、pit。 | `velocity_env_cfg.py` 使用 Isaac Lab `TerrainImporterCfg` 和 `ROUGH_TERRAINS_CFG`；`mdp/curriculums.py` 实现 terrain curriculum 更新。 |
| `legged_gym/utils/__init__.py` | 汇总导出 `task_registry`、`Logger`、`helpers`、`math`、`Terrain`。 | Ares 没有同名汇总；功能按 Isaac Lab extension 和 scripts 分散。 |

## rsl_rl 包

`AMP_for_hardware/rsl_rl` 是内置的训练库。Ares 不把 RSL-RL 源码放在仓库内，而是在脚本里导入外部包：

- `from rsl_rl.runners import OnPolicyRunner`
- `from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper`
- 要求 `rsl-rl-lib >= 3.0.1`

### rsl_rl 顶层

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/setup.py` | 安装内置 `rsl_rl` 包，依赖 torch/torchvision/numpy。 | 无仓库内源码；由外部 `rsl-rl-lib` 和 Isaac Lab 的 `isaaclab_rl.rsl_rl` 提供。 |
| `rsl_rl/rsl_rl/__init__.py` | 包入口。 | 无。 |

### algorithms

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/rsl_rl/algorithms/ppo.py` | 标准 PPO 实现：采样 transition、GAE returns、mini-batch update、clip surrogate、value loss、entropy、adaptive KL learning rate。 | Ares 使用外部 `rsl_rl.runners.OnPolicyRunner` 和外部 PPO algorithm；仓库内没有源码。配置在 `.../ares/agents/rsl_rl_ppo_cfg.py`。 |
| `rsl_rl/rsl_rl/algorithms/amp_ppo.py` | AMP PPO 实现。除 PPO loss 外，维护 AMP replay buffer，采样 expert/policy transition，训练 discriminator，加入 gradient penalty，并用 discriminator reward 替换/混合 task reward。 | 无。Ares 当前没有 AMPPPO、本地 replay buffer 或 discriminator reward 更新流程。 |
| `rsl_rl/rsl_rl/algorithms/amp_discriminator.py` | AMP 判别器网络。输入 `(state, next_state)` 拼接，输出 expert/policy 判别分数；提供 gradient penalty 和 `predict_amp_reward()`。 | 无。Ares reward 在 `mdp/rewards.py` 中由手写项计算，没有 adversarial discriminator。 |
| `rsl_rl/rsl_rl/algorithms/__init__.py` | 导出 `PPO`、`AMPPPO`。 | 无。 |

### runners

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/rsl_rl/runners/on_policy_runner.py` | 标准 on-policy runner。创建 ActorCritic/PPO，rollout，计算 returns，更新模型，写 TensorBoard，保存/加载 checkpoint。 | 外部 `rsl_rl.runners.OnPolicyRunner`；Ares 使用方式在 `scripts/reinforcement_learning/rsl_rl/train.py` 和 `play.py`。 |
| `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` | AMP runner。创建 policy、`AMPLoader`、`AMPDiscriminator`、`AMPPPO`；rollout 时取 AMP obs，用 discriminator 预测 AMP reward，处理 terminal AMP state，记录 AMP loss/pred。 | 无仓库内对应实现。Ares 的 `train.py` 只构造外部 `OnPolicyRunner`，没有 AMP 数据/判别器/AMP reward 注入。 |
| `rsl_rl/rsl_rl/runners/__init__.py` | 导出 `OnPolicyRunner`、`AMPOnPolicyRunner`。 | 无。 |

### modules

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/rsl_rl/modules/actor_critic.py` | MLP Actor-Critic。维护高斯策略分布、actor/critic 网络、动作采样、log prob、entropy、activation factory。 | 外部 `rsl-rl-lib` 提供；Ares policy 网络结构由 `RslRlPpoActorCriticCfg` 配置。 |
| `rsl_rl/rsl_rl/modules/actor_critic_recurrent.py` | recurrent Actor-Critic，给 actor/critic 加 GRU/LSTM memory。 | 外部 `rsl-rl-lib` 提供；Ares 仓库内无源码。 |
| `rsl_rl/rsl_rl/modules/__init__.py` | 导出 actor critic 模块。 | 无。 |

### storage

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/rsl_rl/storage/rollout_storage.py` | PPO rollout buffer。保存 obs/action/value/log_prob/reward/done，计算 returns，生成 feed-forward/recurrent mini-batches。 | 外部 `rsl-rl-lib` 提供；Ares 仓库内无源码。 |
| `rsl_rl/rsl_rl/storage/replay_buffer.py` | AMP policy transition replay buffer，保存 `state` 和 `next_state`，供 discriminator 训练。 | 无。Ares 当前无 AMP replay buffer。 |
| `rsl_rl/rsl_rl/storage/__init__.py` | 导出 storage。 | 无。 |

### datasets

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/rsl_rl/datasets/motion_loader.py` | AMP 专家 motion loader。读取 `datasets/mocap_motions/*.txt`，解析 `Frames`，重排 PyBullet 到 Isaac Gym 的腿顺序，标准化 quaternion，按时间插值采样，生成 expert transition，提供 root/joint/foot/velocity 切片工具。 | 无。Ares 没有 motion loader；如果迁移 AMP，这是最需要新增/改写的模块之一。 |
| `rsl_rl/rsl_rl/datasets/motion_util.py` | quaternion 标准化、heading 角和 heading rotation 计算。 | 部分功能可用 `isaaclab.utils.math` 替代；Ares 仓库内无同名文件。 |
| `rsl_rl/rsl_rl/datasets/pose3d.py` | 3D 向量/四元数工具：随机向量、归一化、axis-angle 转换、旋转点等。 | 多数功能可由 Isaac Lab/torch quaternion 工具替代；Ares 仓库内无同名文件。 |
| `rsl_rl/rsl_rl/datasets/__init__.py` | datasets 包入口。 | 无。 |

### env 和 utils

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `rsl_rl/rsl_rl/env/vec_env.py` | RSL-RL 期望的 VecEnv 抽象接口，定义 num_envs/obs/action、step/reset/get_observations 等。`LeggedRobot` 行为上匹配这个接口。 | `isaaclab_rl.rsl_rl.RslRlVecEnvWrapper` 把 Isaac Lab env 包装成外部 RSL-RL 可训练接口；Ares 使用它而不是本地 VecEnv。 |
| `rsl_rl/rsl_rl/env/__init__.py` | 导出 `VecEnv`。 | 无。 |
| `rsl_rl/rsl_rl/utils/utils.py` | trajectory padding/unpadding、RunningMeanStd、Normalizer、Normalize module、quaternion slerp。AMP normalizer 和 recurrent batch 会用到。 | 外部库/Isaac Lab 提供类似能力；Ares 仓库内无同名实现。 |
| `rsl_rl/rsl_rl/utils/__init__.py` | utils 包入口。 | 无。 |

## resources 和资产

| AMP_for_hardware 文件/目录 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `resources/robots/a1/urdf/a1.urdf` | Unitree A1 机器人 URDF。`A1RoughCfg` 和 `A1AMPCfg` 的 `asset.file` 指向这里。 | Ares 机器人是 `deep_robotics_model/Ares/urdf/Ares.urdf` 和 `deep_robotics_model/Ares/Ares_usd/Ares.usd`；Isaac Lab 配置入口是 `source/Ares_training/Ares_training/assets/deeprobotics.py` 的 `DEEPROBOTICS_ARES_CFG`。 |
| `resources/robots/a1/meshes/*.dae` | A1 视觉/碰撞 mesh：`trunk.dae`、`hip.dae`、`thigh.dae`、`thigh_mirror.dae`、`calf.dae`。 | `Ares-training/deep_robotics_model/Ares/meshes/*.STL` 和 `Ares_model2/meshes/*.STL`。 |
| `resources/robots/a1/meshes/trunk_A1.png` | A1 mesh 贴图资源。 | Ares 当前主要是 STL/USD 资产，没有直接同名贴图文件。 |
| `resources/robots/a1/a1_license.txt` | A1 资产 license。 | `deep_robotics_model/LICENSE.txt` 以及各模型目录的 package/README。 |

## logs

| AMP_for_hardware 文件/目录 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `logs/a1_amp_example/Apr25_18-17-33_/model_36450.pt` | 已训练 AMP policy checkpoint 示例。包含 actor critic、optimizer、discriminator、AMP normalizer 等状态。 | Ares 训练后默认生成在 `logs/rsl_rl/<experiment_name>/<timestamp>/model_*.pt`。仓库当前不应把这个视为源码。 |
| `logs/a1_amp_example/exported/policies/policy_1.pt` | 从 checkpoint 导出的 TorchScript policy 示例。 | Ares `play.py` 会导出 `exported/policy.pt` 和 `exported/policy.onnx`。 |

## licenses

| AMP_for_hardware 文件 | 作用 | Ares-training 中相似实现 |
| --- | --- | --- |
| `licenses/assets/a1_license.txt` | A1 资产授权说明备份。 | `deep_robotics_model/LICENSE.txt`。 |
| `licenses/dependencies/matplotlib_license.txt` | matplotlib license。 | Ares 无同名文件；依赖 license 通常由环境/包管理处理。 |

## Ares-training 中最重要的对照文件

如果目标是把 `AMP_for_hardware` 的能力迁移或理解到 Ares，这些 Ares 文件最值得优先看：

| Ares-training 文件 | 对照 AMP_for_hardware |
| --- | --- |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py` | 对照 `legged_gym/envs/base/legged_robot_config.py` 和部分 `legged_robot.py`。它定义 scene、terrain、commands、actions、observations、events、rewards、terminations、curriculum、sim 参数。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py` | 对照 `LeggedRobot` 内部 `_reward_*` 系列 reward 函数。Ares 把 reward term 拆到独立函数。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/events.py` | 对照 `LeggedRobot` 的 domain randomization、reset、push、mass/friction/gain randomization。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/commands.py` | 对照 `LeggedRobot._resample_commands()` 和 `LeggedRobotCfg.commands`。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/observations.py` | 对照 `LeggedRobot.compute_observations()` 中非 Isaac Lab 内置的观测项。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/curriculums.py` | 对照 `LeggedRobot._update_terrain_curriculum()` 和 `update_command_curriculum()`。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/rough_env_cfg.py` | 对照 `legged_gym/envs/a1/a1_config.py` 和 `a1_amp_config.py` 的机器人专用配置。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/flat_env_cfg.py` | 对照 `A1AMPCfg` 的平地设置：`mesh_type='plane'`、关闭 height scan/curriculum 等。 |
| `source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/agents/rsl_rl_ppo_cfg.py` | 对照 `LeggedRobotCfgPPO` 和 `A1AMPCfgPPO` 中非 AMP 的 policy/algorithm/runner PPO 参数。 |
| `source/Ares_training/Ares_training/assets/deeprobotics.py` | 对照 `A1AMPCfg.asset`、`A1AMPCfg.init_state`、`A1AMPCfg.control` 和 A1 URDF 资产。 |
| `scripts/reinforcement_learning/rsl_rl/train.py` | 对照 `legged_gym/scripts/train.py`、`task_registry.make_env()`、`task_registry.make_alg_runner()`。 |
| `scripts/reinforcement_learning/rsl_rl/play.py` | 对照 `legged_gym/scripts/play.py` 和 `record_policy.py`。 |
| `scripts/reinforcement_learning/rsl_rl/cli_args.py` | 对照 `legged_gym/utils/helpers.py` 的 CLI 覆盖逻辑。 |

## AMP 专属能力在 Ares 中的缺口

下面这些 `AMP_for_hardware` 文件在 `Ares-training` 里没有直接对应实现：

| AMP 专属文件 | 缺口说明 |
| --- | --- |
| `datasets/mocap_motions/*.txt` | Ares 没有 expert motion 数据。 |
| `rsl_rl/rsl_rl/datasets/motion_loader.py` | Ares 没有读取、插值、采样 expert motion transition 的 loader。 |
| `rsl_rl/rsl_rl/algorithms/amp_discriminator.py` | Ares 没有 adversarial discriminator。 |
| `rsl_rl/rsl_rl/algorithms/amp_ppo.py` | Ares 没有把 PPO loss 和 discriminator loss 组合训练的算法。 |
| `rsl_rl/rsl_rl/storage/replay_buffer.py` | Ares 没有 AMP policy transition replay buffer。 |
| `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` | Ares 没有在 rollout 中计算 AMP obs、替换/混合 reward、训练 discriminator 的 runner。 |
| `LeggedRobot.get_amp_observations()` | Ares 没有定义 AMP observation group。需要在 Isaac Lab 中新增 observation term/group 或在 runner wrapper 里取 robot state。 |
| `LeggedRobot._reset_dofs_amp()` / `_reset_root_states_amp()` | Ares 没有 reference state initialization。可通过 Isaac Lab reset event 新增从 expert frames 初始化 root/joint state 的逻辑。 |

## 文件级迁移提示

1. 如果只是把 A1 普通 PPO locomotion 思路对照到 Ares，优先看：
   - `legged_gym/envs/base/legged_robot_config.py`
   - `legged_gym/envs/base/legged_robot.py`
   - `legged_gym/envs/a1/a1_config.py`
   - Ares 对应 `velocity_env_cfg.py`、`ares/rough_env_cfg.py`、`ares/agents/rsl_rl_ppo_cfg.py`

2. 如果要把 AMP 迁到 Ares，不能只改配置，需要新增算法/runner 或深度定制外部 RSL-RL 训练流程。最小需要补：
   - expert motion 数据格式和 Ares 关节/足端顺序定义；
   - Isaac Lab 版 `AMPLoader`；
   - Ares robot state 到 AMP observation 的转换；
   - discriminator 和 AMP reward；
   - runner 中 policy/expert transition 采样、discriminator update、reward 注入；
   - reference state initialization reset event。

3. 如果只想借鉴 AMP 的“少 reward shaping”思想，Ares 当前已有丰富手工 reward。可以先在 `mdp/rewards.py` 和 `ares/rough_env_cfg.py` 中逐步减少/替换 reward，但这不等同于 AMP。

## AMP_for_hardware 完整文件清单

这一节逐个列出 `AMP_for_hardware` 下除 `.git/` 内部文件以外的文件。源码文件的详细职责见前文；这里用于确认没有遗漏。

| 文件 | 作用 | Ares-training 中类似文件 |
| --- | --- | --- |
| `.gitattributes` | Git 属性配置。 | `Ares-training/.gitattributes`。 |
| `.gitignore` | Git 忽略规则。 | `Ares-training/.gitignore`。 |
| `.github/ISSUE_TEMPLATE/bug_report.md` | GitHub bug report 模板。 | Ares 没有同名模板；项目维护类文件可参考 `.pre-commit-config.yaml`、`.vscode/`。 |
| `LICENSE` | 项目许可证。 | `deep_robotics_model/LICENSE.txt` 和源码 SPDX。 |
| `README.md` | 项目说明、安装和使用文档。 | `Ares-training/README.md`。 |
| `setup.py` | `legged_gym` 包安装脚本。 | `source/Ares_training/setup.py`。 |
| `datasets/hopturn/hopturn.txt` | hop-turn 专家动作数据。 | 无。 |
| `datasets/mocap_motions/leftturn0.txt` | 左转专家动作数据。 | 无。 |
| `datasets/mocap_motions/pace0.txt` | pace 步态专家动作数据。 | 无。 |
| `datasets/mocap_motions/pace1.txt` | pace 步态专家动作数据。 | 无。 |
| `datasets/mocap_motions/rightturn0.txt` | 右转专家动作数据。 | 无。 |
| `datasets/mocap_motions/trot0.txt` | trot 步态专家动作数据。 | 无。 |
| `datasets/mocap_motions/trot1.txt` | trot 步态专家动作数据。 | 无。 |
| `legged_gym/__init__.py` | 定义 legged_gym 根路径常量。 | `source/Ares_training/Ares_training/assets/__init__.py` 定义资产根路径。 |
| `legged_gym/envs/__init__.py` | 注册 `a1`、`a1_amp` 任务。 | `source/Ares_training/Ares_training/tasks/__init__.py` 和 `.../config/quadruped/ares/__init__.py`。 |
| `legged_gym/envs/a1/a1_config.py` | A1 rough PPO 任务配置。 | `.../config/quadruped/ares/rough_env_cfg.py`。 |
| `legged_gym/envs/a1/a1_amp_config.py` | A1 AMP 任务和 AMP PPO 配置。 | 只有环境/PPO 部分可对照 `ares/flat_env_cfg.py`、`ares/rough_env_cfg.py`、`ares/agents/rsl_rl_ppo_cfg.py`；AMP 部分无。 |
| `legged_gym/envs/base/base_config.py` | nested class 配置基类。 | Isaac Lab `@configclass`，仓库内无同名文件。 |
| `legged_gym/envs/base/base_task.py` | Isaac Gym task 基类。 | 外部 `ManagerBasedRLEnv`；仓库内无同名实现。 |
| `legged_gym/envs/base/legged_robot.py` | 腿式机器人环境主体和 AMP observation/reset。 | `velocity_env_cfg.py` + `mdp/*.py` + 外部 `ManagerBasedRLEnv`。 |
| `legged_gym/envs/base/legged_robot_config.py` | 通用环境和 PPO 配置。 | `velocity_env_cfg.py` + `ares/agents/rsl_rl_ppo_cfg.py`。 |
| `legged_gym/envs/base/observation_buffer.py` | 历史观测缓存。 | 无直接对应。 |
| `legged_gym/scripts/play.py` | checkpoint 回放、导出 TorchScript、状态记录。 | `scripts/reinforcement_learning/rsl_rl/play.py`。 |
| `legged_gym/scripts/record_policy.py` | 单环境策略录制脚本。 | `play.py --video`。 |
| `legged_gym/scripts/train.py` | 训练入口。 | `scripts/reinforcement_learning/rsl_rl/train.py`。 |
| `legged_gym/tests/test_env.py` | 环境测试/调试脚本。 | `scripts/tools/check_ares_standing.py`、`scripts/tools/list_envs.py`。 |
| `legged_gym/utils/__init__.py` | 汇总导出工具函数/类。 | 无直接对应。 |
| `legged_gym/utils/helpers.py` | CLI、配置转换、seed、checkpoint、导出工具。 | `scripts/reinforcement_learning/rsl_rl/cli_args.py`、`train.py`、`play.py`。 |
| `legged_gym/utils/logger.py` | 回放状态/reward 记录和绘图。 | 无直接对应；训练日志由外部 runner 处理。 |
| `legged_gym/utils/math.py` | quaternion/yaw/随机数数学工具。 | Isaac Lab 数学工具；少量对应 `scripts/reinforcement_learning/rl_utils.py`。 |
| `legged_gym/utils/task_registry.py` | 自定义任务注册和 runner 创建。 | `gym.register`、`hydra_task_config`、`train.py`。 |
| `legged_gym/utils/terrain.py` | Isaac Gym 地形生成。 | `velocity_env_cfg.py` 的 `TerrainImporterCfg` 和 `mdp/curriculums.py`。 |
| `licenses/assets/a1_license.txt` | A1 资产许可证。 | `deep_robotics_model/LICENSE.txt`。 |
| `licenses/dependencies/matplotlib_license.txt` | matplotlib 许可证。 | 无同名文件。 |
| `logs/a1_amp_example/Apr25_18-17-33_/model_36450.pt` | 示例训练 checkpoint。 | Ares 运行后生成 `logs/rsl_rl/.../model_*.pt`。 |
| `logs/a1_amp_example/exported/policies/policy_1.pt` | 示例导出 TorchScript policy。 | Ares `play.py` 导出 `exported/policy.pt` 和 `policy.onnx`。 |
| `resources/robots/a1/a1_license.txt` | A1 资产许可证副本。 | `deep_robotics_model/LICENSE.txt`。 |
| `resources/robots/a1/meshes/calf.dae` | A1 小腿 mesh。 | `deep_robotics_model/Ares/meshes/*calf*.STL`。 |
| `resources/robots/a1/meshes/hip.dae` | A1 hip mesh。 | `deep_robotics_model/Ares/meshes/*hip*.STL`。 |
| `resources/robots/a1/meshes/thigh.dae` | A1 thigh mesh。 | `deep_robotics_model/Ares/meshes/*thigh*.STL`。 |
| `resources/robots/a1/meshes/thigh_mirror.dae` | A1 镜像 thigh mesh。 | Ares 资产按左右腿分别提供 STL，没有同名 mirror 文件。 |
| `resources/robots/a1/meshes/trunk.dae` | A1 trunk/base mesh。 | `deep_robotics_model/Ares/meshes/base_link.STL`。 |
| `resources/robots/a1/meshes/trunk_A1.png` | A1 trunk 贴图。 | 无直接对应。 |
| `resources/robots/a1/urdf/a1.urdf` | A1 URDF 机器人模型。 | `deep_robotics_model/Ares/urdf/Ares.urdf` 和 `Ares_usd/Ares.usd`。 |
| `rsl_rl/setup.py` | 内置 `rsl_rl` 包安装脚本。 | 外部 `rsl-rl-lib`；仓库内无源码。 |
| `rsl_rl/rsl_rl/__init__.py` | `rsl_rl` 包入口。 | 无。 |
| `rsl_rl/rsl_rl/algorithms/__init__.py` | 导出 PPO/AMPPPO。 | 外部库。 |
| `rsl_rl/rsl_rl/algorithms/amp_discriminator.py` | AMP 判别器和 AMP reward。 | 无。 |
| `rsl_rl/rsl_rl/algorithms/amp_ppo.py` | AMPPPO 算法。 | 无。 |
| `rsl_rl/rsl_rl/algorithms/ppo.py` | PPO 算法。 | 外部 `rsl-rl-lib`；配置见 `ares/agents/rsl_rl_ppo_cfg.py`。 |
| `rsl_rl/rsl_rl/datasets/__init__.py` | AMP dataset 包入口。 | 无。 |
| `rsl_rl/rsl_rl/datasets/motion_loader.py` | AMP motion loader。 | 无。 |
| `rsl_rl/rsl_rl/datasets/motion_util.py` | motion/quaternion heading 工具。 | Isaac Lab 数学工具可替代一部分。 |
| `rsl_rl/rsl_rl/datasets/pose3d.py` | 3D pose/quaternion 工具。 | Isaac Lab 数学工具可替代一部分。 |
| `rsl_rl/rsl_rl/env/__init__.py` | env 包入口。 | 无。 |
| `rsl_rl/rsl_rl/env/vec_env.py` | RSL-RL VecEnv 抽象接口。 | `isaaclab_rl.rsl_rl.RslRlVecEnvWrapper`。 |
| `rsl_rl/rsl_rl/modules/__init__.py` | module 包入口。 | 外部库。 |
| `rsl_rl/rsl_rl/modules/actor_critic.py` | MLP Actor-Critic。 | 外部 `rsl-rl-lib`；配置见 `RslRlPpoActorCriticCfg`。 |
| `rsl_rl/rsl_rl/modules/actor_critic_recurrent.py` | recurrent Actor-Critic。 | 外部 `rsl-rl-lib`。 |
| `rsl_rl/rsl_rl/runners/__init__.py` | runner 包入口。 | 外部库。 |
| `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` | AMP runner。 | 无。 |
| `rsl_rl/rsl_rl/runners/on_policy_runner.py` | PPO runner。 | 外部 `rsl_rl.runners.OnPolicyRunner`。 |
| `rsl_rl/rsl_rl/storage/__init__.py` | storage 包入口。 | 外部库。 |
| `rsl_rl/rsl_rl/storage/replay_buffer.py` | AMP replay buffer。 | 无。 |
| `rsl_rl/rsl_rl/storage/rollout_storage.py` | PPO rollout storage。 | 外部 `rsl-rl-lib`。 |
| `rsl_rl/rsl_rl/utils/__init__.py` | utils 包入口。 | 外部库。 |
| `rsl_rl/rsl_rl/utils/utils.py` | normalizer、running mean/std、trajectory padding、slerp。 | 外部 `rsl-rl-lib` / Isaac Lab 工具。 |
