# AMP 迁移方案：从 AMP_for_hardware 到 Ares-training

本文档说明如何把 <https://github.com/escontra/AMP_for_hardware> 中的 AMP（Adversarial Motion Prior）训练能力迁移到当前 `Ares-training` 项目。目标不是直接复制旧仓库，而是在 Isaac Lab manager-based task 和 `rsl-rl-lib>=3.0.1` 的结构下实现可维护的 AMP 训练闭环。

## 1. 背景和结论

`AMP_for_hardware` 是基于旧版 `legged_gym` 和仓库内 vendored `rsl_rl` 的实现。当前 `Ares-training` 是 Isaac Lab extension，任务是 manager-based locomotion task，训练脚本直接依赖已安装的 `rsl-rl-lib`：

```text
scripts/reinforcement_learning/rsl_rl/train.py
```

因此迁移不能只做文件复制。AMP 涉及三条主线：

1. 算法侧：新增 AMP runner、AMP PPO、判别器、AMP replay buffer、motion loader。
2. 环境侧：Ares task 需要暴露 AMP observation，以及 reset/termination 时的 AMP terminal state。
3. 数据侧：把 A1 motion 数据转换成 Ares 关节顺序、身体坐标、默认姿态和控制频率一致的数据。

推荐策略：

- 不覆盖官方 `rsl_rl` 安装包。
- 在 `Ares_training` 包内新增本地 AMP 扩展模块。
- 保留现有 `Flat-Ares-v0`、`Rough-Ares-v0` PPO 任务不变。
- 新增独立 AMP task 和 AMP agent config，先跑通小规模训练，再调 reward 和 motion 数据。

## 2. 当前项目结构

当前项目关键位置：

```text
Ares-training/
├── source/Ares_training/Ares_training/
│   ├── assets/
│   │   └── deeprobotics.py
│   └── tasks/manager_based/locomotion/velocity/
│       ├── velocity_env_cfg.py
│       ├── mdp/
│       │   ├── observations.py
│       │   ├── rewards.py
│       │   ├── events.py
│       │   ├── commands.py
│       │   └── curriculums.py
│       └── config/quadruped/ares/
│           ├── __init__.py
│           ├── flat_env_cfg.py
│           ├── rough_env_cfg.py
│           └── agents/
│               └── rsl_rl_ppo_cfg.py
├── scripts/reinforcement_learning/rsl_rl/
│   ├── train.py
│   └── play.py
└── scripts/reinforcement_learning/rl_utils.py
```

现有 RSL-RL 配置位于：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/agents/rsl_rl_ppo_cfg.py
```

现有训练入口创建的是官方 `OnPolicyRunner`：

```python
from rsl_rl.runners import OnPolicyRunner
```

这意味着 AMP 迁移需要让 `train.py` 能根据 agent config 选择普通 PPO runner 或本地 AMP runner。

## 3. 源仓库 AMP 相关文件

`AMP_for_hardware` 中需要重点参考这些文件：

```text
rsl_rl/rsl_rl/runners/amp_on_policy_runner.py
rsl_rl/rsl_rl/algorithms/amp_ppo.py
rsl_rl/rsl_rl/algorithms/amp_discriminator.py
rsl_rl/rsl_rl/storage/replay_buffer.py
rsl_rl/rsl_rl/datasets/motion_loader.py
rsl_rl/rsl_rl/datasets/motion_util.py
rsl_rl/rsl_rl/datasets/pose3d.py
legged_gym/envs/a1/a1_amp_config.py
legged_gym/envs/base/legged_robot.py
datasets/mocap_motions/*.txt
```

各文件作用：

| 文件 | 作用 | 迁移方式 |
| --- | --- | --- |
| `amp_on_policy_runner.py` | 采样、AMP reward 计算、调用 AMPPPO 更新、保存 discriminator 和 normalizer | 需要适配 Isaac Lab wrapper 和新版 rsl-rl |
| `amp_ppo.py` | PPO loss + AMP discriminator loss + AMP replay buffer | 需要适配新版 `RolloutStorage` API |
| `amp_discriminator.py` | 判别器网络和 AMP reward 计算 | 可大部分复用，但建议本地化 |
| `replay_buffer.py` | 保存 policy 产生的 AMP transition | 可大部分复用 |
| `motion_loader.py` | 读取 expert motion，采样 expert transition | 需要重点改 Ares 数据映射 |
| `motion_util.py` / `pose3d.py` | 姿态、四元数、关节数据处理 | 选择性复用 |
| `a1_amp_config.py` | AMP 训练参数示例 | 转换成 Isaac Lab `RslRlOnPolicyRunnerCfg` 派生配置 |
| `legged_robot.py` | 环境侧 AMP obs、reference initialization、terminal AMP state | 不能直接复制，需要改成 Isaac Lab manager-based 实现 |

## 4. 推荐目标目录

建议新增本地 AMP 包：

```text
source/Ares_training/Ares_training/rl/
├── __init__.py
└── amp/
    ├── __init__.py
    ├── amp_discriminator.py
    ├── amp_ppo.py
    ├── amp_on_policy_runner.py
    ├── replay_buffer.py
    ├── motion_loader.py
    ├── motion_util.py
    └── pose3d.py
```

建议新增 motion 数据目录：

```text
source/Ares_training/Ares_training/data/
└── motions/
    └── ares/
        ├── README.md
        ├── trot0.txt
        ├── trot1.txt
        └── ...
```

如果 motion 文件较大，也可以放到仓库根目录：

```text
datasets/motions/ares/
```

但需要注意 Python 包安装后路径解析。放在 `source/Ares_training/Ares_training/data/` 更容易通过 `importlib.resources` 获取。

## 5. 总体架构

普通 PPO 当前流程：

```text
train.py
  -> gym.make(task, cfg=env_cfg)
  -> RslRlVecEnvWrapper(env)
  -> OnPolicyRunner(env, train_cfg)
  -> runner.learn()
```

AMP 目标流程：

```text
train.py
  -> gym.make(AMP task, cfg=env_cfg)
  -> AMP-compatible VecEnv wrapper
  -> AMPOnPolicyRunner(env, train_cfg)
       -> ActorCritic
       -> AMPDiscriminator
       -> AMPLoader
       -> AMPPPO
  -> rollout:
       obs = env.get_observations()
       amp_obs = env.get_amp_observations()
       action = policy(obs)
       step(action)
       next_amp_obs = env.get_amp_observations()
       amp_reward = discriminator(amp_obs, next_amp_obs, task_reward)
  -> update:
       PPO loss
       discriminator expert/policy classification loss
       discriminator gradient penalty
```

## 6. 必须新增或适配的接口

### 6.1 环境必须提供 AMP observation

AMP runner 需要从环境读取当前 AMP state：

```python
amp_obs = env.get_amp_observations()
```

建议返回 shape：

```text
[num_envs, amp_observation_dim]
```

AMP observation 必须和 motion loader 输出的 expert observation 维度一致。

建议 Ares AMP observation 包含：

| 类别 | 字段 |
| --- | --- |
| root | base height、base orientation 或 projected gravity |
| velocity | base linear velocity、base angular velocity |
| joints | 12 个腿部关节位置、12 个腿部关节速度 |
| feet/key bodies | 足端局部位置、足端速度，按需要加入 |

不建议一开始放太多字段。先和源仓库 A1 AMP observation 对齐，跑通后再扩展。

### 6.2 环境 step 需要返回 terminal AMP state

源仓库 runner 在 done/reset 时需要 terminal AMP state：

```python
obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states = env.step(actions)
```

Isaac Lab 的标准 `RslRlVecEnvWrapper` 不会返回这些额外字段。迁移时有两个选择：

方案 A：新增 AMP wrapper。

```text
AresAmpRlVecEnvWrapper
```

它内部调用 Isaac Lab env 的标准 `step()`，同时从 `infos` 或 env buffer 中取：

```python
reset_env_ids
terminal_amp_states
```

方案 B：让 AMP runner 兼容标准 wrapper。

在 `env.step()` 后使用 `dones` 推导 reset env ids：

```python
reset_env_ids = dones.nonzero(as_tuple=False).squeeze(-1)
```

然后在 reset 前缓存 terminal AMP state。这个方式要求能在环境 reset 前读取终止状态；如果 Isaac Lab step 内部已经完成 reset，则需要在环境侧提前缓存。

推荐先做方案 A，因为对普通 PPO 影响最小。

### 6.3 环境可选支持 reference state initialization

源仓库配置里有：

```python
reference_state_initialization = True
reference_state_initialization_prob = 0.85
```

含义是 reset 时有一定概率从 expert motion 中采样姿态作为初始状态。这通常能显著提高 AMP 训练稳定性。

迁移建议分两阶段：

1. 第一阶段不做 reference initialization，只从当前 Ares 默认初始姿态 reset，先跑通 AMP reward。
2. 第二阶段把 motion state 写入 root pose、root velocity、joint pos、joint vel，用于参考状态初始化。

## 7. AMP observation 设计建议

建议定义一个清晰的构造函数，例如：

```python
def amp_observation(env, asset_cfg=SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.cat(
        [
            asset.data.root_pos_w[:, 2:3],
            asset.data.projected_gravity_b,
            asset.data.root_lin_vel_b,
            asset.data.root_ang_vel_b,
            joint_pos_rel,
            joint_vel,
        ],
        dim=-1,
    )
```

注意事项：

- `joint_pos` 必须使用 Ares 腿部关节顺序，不要包含轮关节或非腿部关节。
- 如果使用 `joint_pos_rel`，motion 数据也必须转换到相同的相对关节定义。
- 如果 AMP obs 使用 body frame velocity，expert motion 也要转成 body frame。
- 不同来源数据的四元数顺序必须统一，Isaac Lab 通常是 `wxyz`。

建议把 AMP obs 的字段顺序写成常量：

```python
AMP_OBS_FIELDS = [
    "base_height",
    "projected_gravity_b",
    "root_lin_vel_b",
    "root_ang_vel_b",
    "joint_pos_rel",
    "joint_vel",
]
```

并在 motion loader 中用同一份字段定义构造 expert observation。

## 8. Motion 数据迁移

### 8.1 不能直接假设 A1 数据适配 Ares

`AMP_for_hardware` 的数据来自 A1：

```text
datasets/mocap_motions/
```

Ares 和 A1 的差异可能包括：

- 关节名称不同。
- 关节顺序不同。
- 默认关节角不同。
- link/body 名称不同。
- 足端 body 命名不同。
- base 高度不同。
- 机体尺寸、腿长和质量分布不同。
- 控制频率和仿真步长不同。

如果直接用 A1 motion，判别器学到的是 A1 的状态分布，Ares policy 可能被错误 reward 引导。

### 8.2 建议先做关节顺序映射

当前项目已有类似工具：

```text
scripts/reinforcement_learning/rl_utils.py
```

其中有：

```python
def reindex(vec):
    return vec[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]

def reindex_feet(vec):
    return vec[:, [1, 0, 3, 2]]
```

迁移时要明确以下顺序：

```text
source_motion_joint_order
ares_sim_joint_order
policy_action_order
amp_observation_joint_order
```

建议新增一个专门文件：

```text
source/Ares_training/Ares_training/rl/amp/ares_motion_mapping.py
```

里面集中定义：

```python
ARES_LEG_JOINT_NAMES = [...]
SOURCE_A1_JOINT_NAMES = [...]
SOURCE_TO_ARES_JOINT_IDS = [...]
SOURCE_TO_ARES_FOOT_IDS = [...]
```

### 8.3 Motion loader 输出要求

`AMPLoader` 至少需要支持：

```python
loader.observation_dim
loader.feed_forward_generator(num_mini_batches, mini_batch_size)
loader.sample_transition_batch(batch_size)
```

每个 expert transition 返回：

```python
expert_state, expert_next_state
```

shape：

```text
expert_state:      [batch_size, amp_observation_dim]
expert_next_state: [batch_size, amp_observation_dim]
```

### 8.4 时间步长必须一致

源仓库用：

```python
time_between_frames = env.dt
```

当前 Isaac Lab 中应使用 policy step 的 `env.step_dt` 或 wrapper 暴露的 `dt`。需要确认：

```text
sim dt
decimation
policy dt / step_dt
motion frame dt
```

如果 motion frame dt 和 policy dt 不一致，motion loader 需要插值。

## 9. AMP runner 迁移

### 9.1 新增 runner

建议新增：

```text
source/Ares_training/Ares_training/rl/amp/amp_on_policy_runner.py
```

职责：

- 创建 actor-critic。
- 创建 `AMPLoader`。
- 创建 `AMPDiscriminator`。
- 创建 `AMPPPO`。
- rollout 时保存 policy AMP transition。
- 用 discriminator 计算 AMP reward。
- 保存和加载 checkpoint。
- 记录 AMP loss、grad penalty、expert/policy discriminator output。

### 9.2 适配新版 rsl-rl

源仓库的 runner 假设旧版 rsl-rl 接口：

```python
self.alg.init_storage(...)
self.alg.act(obs, critic_obs, amp_obs)
self.alg.process_env_step(rewards, dones, infos, next_amp_obs_with_term)
self.alg.update()
```

当前 `rsl-rl-lib==3.0.1` 的内部结构可能不同。迁移时不要盲目复制旧 `RolloutStorage` 调用，应以本机安装的 `rsl_rl.runners.OnPolicyRunner` 和 `rsl_rl.algorithms.PPO` 为基准，把 AMP 差异补进去。

建议做法：

1. 复制当前安装版 `OnPolicyRunner` 的结构到本地 `AMPOnPolicyRunner`。
2. 保留新版 runner 的日志、checkpoint、normalization、device、distributed 处理。
3. 只插入 AMP 特有逻辑：
   - `get_amp_observations()`
   - discriminator reward
   - AMP replay buffer
   - expert motion generator
   - AMP loss logging

### 9.3 Checkpoint 字段

AMP checkpoint 至少保存：

```python
{
    "model_state_dict": actor_critic.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "discriminator_state_dict": discriminator.state_dict(),
    "amp_normalizer": amp_normalizer,
    "iter": current_learning_iteration,
    "infos": infos,
}
```

如果沿用新版 rsl-rl 的 checkpoint 字段，还要保证 `play.py` 能只加载 policy，不被 discriminator 字段影响。

## 10. AMPPPO 迁移

### 10.1 需要保留的 loss

总 loss 结构：

```text
policy_loss =
  PPO surrogate loss
  + value_loss_coef * value loss
  - entropy_coef * entropy
  + discriminator classification loss
  + discriminator gradient penalty
```

判别器目标：

```text
expert transition -> +1
policy transition -> -1
```

AMP reward：

```python
amp_reward = amp_reward_coef * clamp(1 - 0.25 * (D(s, s_next) - 1)^2, min=0)
```

如果启用 task reward mixing：

```python
reward = (1 - amp_task_reward_lerp) * amp_reward + amp_task_reward_lerp * task_reward
```

### 10.2 Replay buffer

policy 产生的 AMP transition 存入 replay buffer：

```python
amp_storage.insert(policy_amp_state, policy_next_amp_state)
```

训练 discriminator 时同时采样：

```python
policy_state, policy_next_state = amp_storage.sample(...)
expert_state, expert_next_state = amp_loader.sample(...)
```

### 10.3 Normalizer

AMP normalizer 用于 expert 和 policy AMP obs 的归一化。注意不要把已经 normalize 后的数据再次 update，建议明确：

- `raw_policy_state`
- `raw_expert_state`
- `normalized_policy_state`
- `normalized_expert_state`

否则调试时很难判断 reward 异常来自数据尺度还是判别器。

## 11. Agent config 迁移

当前 PPO config：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/agents/rsl_rl_ppo_cfg.py
```

建议新增：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/agents/rsl_rl_amp_cfg.py
```

示例结构：

```python
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class AresFlatAMPRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 100
    experiment_name = "ares_flat_amp"
    empirical_normalization = False
    clip_actions = 100

    runner_class_name = "AMPOnPolicyRunner"

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    amp_reward_coef = 2.0
    amp_task_reward_lerp = 0.3
    amp_discr_hidden_dims = [1024, 512]
    amp_replay_buffer_size = 1_000_000
    amp_num_preload_transitions = 2_000_000
    amp_motion_files = []
```

注意：`RslRlPpoAlgorithmCfg` 是否支持 `class_name` 需要按当前 Isaac Lab 版本确认。如果不支持，应新增自定义 config class，或在 `agent_cfg.to_dict()` 后补字段。

## 12. Task 注册

当前 Ares task 注册入口：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/__init__.py
```

建议新增 AMP task，不要复用普通 PPO task 名称：

```text
Flat-Ares-AMP-v0
Rough-Ares-AMP-v0
```

注册时 agent entry point 指向新 AMP config：

```python
gym.register(
    id="Flat-Ares-AMP-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": AresFlatAMPEnvCfg,
        "rsl_rl_cfg_entry_point": AresFlatAMPRunnerCfg,
    },
)
```

如果第一阶段环境配置和普通 flat 一致，可以先：

```python
class AresFlatAMPEnvCfg(AresFlatEnvCfg):
    pass
```

后续再添加 AMP-specific 配置项。

## 13. train.py 修改建议

当前固定创建：

```python
runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
```

建议改成：

```python
runner_class_name = getattr(agent_cfg, "runner_class_name", "OnPolicyRunner")

if runner_class_name == "AMPOnPolicyRunner":
    from Ares_training.rl.amp.amp_on_policy_runner import AMPOnPolicyRunner
    runner_cls = AMPOnPolicyRunner
else:
    from rsl_rl.runners import OnPolicyRunner
    runner_cls = OnPolicyRunner

runner = runner_cls(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
```

如果 `RslRlOnPolicyRunnerCfg` 不允许新增字段，可以选择：

```python
if agent_cfg.algorithm.class_name == "AMPPPO":
    runner_cls = AMPOnPolicyRunner
```

或者通过 `args_cli.agent` 名称判断，但这种方式不够稳健。

## 14. play.py 和导出

AMP 训练出来的 policy 推理时不需要 discriminator。`play.py` 需要能读取 AMP checkpoint 中的 policy 权重。

需要确认：

- AMP checkpoint 的 policy key 和普通 PPO 是否一致。
- `play.py` 加载 checkpoint 时是否会严格检查 optimizer/discriminator 字段。
- ONNX 导出是否只导出 actor。

建议保留 policy checkpoint 兼容：

```python
checkpoint["model_state_dict"]
```

这样普通 `play.py` 改动最小。

## 15. 分阶段实施计划

### 阶段 0：基线确认

目标：确保普通 PPO 没有被 AMP 迁移影响。

检查项：

```bash
python scripts/tools/list_envs.py
python scripts/reinforcement_learning/rsl_rl/train.py --task Flat-Ares-v0 --num_envs 16 --max_iterations 2
```

验收：

- 普通 flat task 能创建。
- PPO 小规模训练能跑完。
- `logs/rsl_rl/ares_flat/` 正常写入。

### 阶段 1：新增 AMP 算法包

新增文件：

```text
source/Ares_training/Ares_training/rl/__init__.py
source/Ares_training/Ares_training/rl/amp/__init__.py
source/Ares_training/Ares_training/rl/amp/amp_discriminator.py
source/Ares_training/Ares_training/rl/amp/replay_buffer.py
source/Ares_training/Ares_training/rl/amp/motion_loader.py
source/Ares_training/Ares_training/rl/amp/amp_ppo.py
source/Ares_training/Ares_training/rl/amp/amp_on_policy_runner.py
```

验收：

```bash
python -m compileall source/Ares_training/Ares_training/rl
```

### 阶段 2：Motion loader 最小验证

目标：motion loader 可以读取 motion 文件并采样 transition。

建议新增测试脚本：

```text
scripts/tools/check_amp_motion_loader.py
```

验收输出：

```text
observation_dim: <int>
expert_state shape: [batch_size, observation_dim]
expert_next_state shape: [batch_size, observation_dim]
contains_nan: false
```

### 阶段 3：环境暴露 AMP observation

目标：Ares env 能返回 AMP obs。

新增或修改：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/observations.py
```

可能新增：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/mdp/amp_observations.py
```

验收：

```bash
python scripts/tools/check_amp_observations.py --task Flat-Ares-v0 --num_envs 4
```

检查：

- shape 正确。
- 无 NaN/Inf。
- reset 前后维度不变。
- 与 motion loader `observation_dim` 一致。

### 阶段 4：新增 AMP task 和 config

新增：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/agents/rsl_rl_amp_cfg.py
```

修改 task 注册：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/__init__.py
```

验收：

```bash
python scripts/tools/list_envs.py
```

应出现：

```text
Flat-Ares-AMP-v0
```

### 阶段 5：修改 train.py 选择 runner

修改：

```text
scripts/reinforcement_learning/rsl_rl/train.py
```

验收：

普通 PPO 仍然能跑：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Flat-Ares-v0 --num_envs 16 --max_iterations 2
```

AMP task 至少能创建 runner：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Flat-Ares-AMP-v0 --num_envs 16 --max_iterations 1
```

### 阶段 6：AMP 小规模闭环

目标：真正执行 rollout、AMP reward、AMPPPO update。

推荐参数：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Flat-Ares-AMP-v0 \
  --num_envs 16 \
  --max_iterations 5
```

验收：

- `Loss/AMP` 有数值。
- `Loss/AMP_grad` 有数值。
- `AMP mean policy pred` 和 `AMP mean expert pred` 有日志。
- reward 不是全 0。
- 没有 NaN/Inf。
- checkpoint 能保存。

### 阶段 7：reference initialization

目标：reset 时可以从 motion 数据初始化 Ares 状态。

需要实现：

- motion frame -> root pose
- motion frame -> root velocity
- motion frame -> joint position
- motion frame -> joint velocity
- 写入 Isaac Lab articulation state

验收：

- 初始化后的机器人不爆炸。
- 初始姿态足端不严重穿地。
- 随机采样多个 frame 都稳定。

### 阶段 8：回放和导出

目标：AMP policy 可以用现有 `play.py` 回放和导出。

验收：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task Flat-Ares-AMP-v0 \
  --checkpoint logs/rsl_rl/ares_flat_amp/<run>/model_<iter>.pt \
  --num_envs 10
```

检查：

- 能加载 actor。
- 不要求加载 discriminator 才能推理。
- ONNX 导出正常。

## 16. 调试指标

训练日志中建议加入：

| 指标 | 意义 |
| --- | --- |
| `Loss/AMP` | 判别器分类损失 |
| `Loss/AMP_grad` | 判别器梯度惩罚 |
| `AMP/policy_pred` | policy transition 的 discriminator 输出 |
| `AMP/expert_pred` | expert transition 的 discriminator 输出 |
| `AMP/reward_mean` | AMP reward 均值 |
| `AMP/reward_min` | AMP reward 最小值 |
| `AMP/reward_max` | AMP reward 最大值 |
| `AMP/obs_mean` | AMP obs 均值 |
| `AMP/obs_std` | AMP obs 标准差 |

常见异常：

| 现象 | 可能原因 |
| --- | --- |
| `AMP reward` 全 0 | 判别器输出远离 expert，obs 尺度或字段顺序错误 |
| `AMP loss` 很快接近 0 | 判别器太容易区分，expert 和 policy 分布差距太大 |
| `AMP loss` 不变化 | replay buffer 没写入，expert generator 没采样，optimizer 未包含 discriminator |
| 出现 NaN | motion 数据异常、normalizer 方差过小、root velocity 尺度错误 |
| policy 不前进 | task reward mixing 太低，AMP reward 主导但 motion 不适配 Ares |
| 机器人抖动严重 | joint velocity 尺度错误、控制频率和 motion dt 不一致 |

## 17. 风险点

### 17.1 rsl-rl API 差异

源仓库 vendored `rsl_rl` 与当前 `rsl-rl-lib==3.0.1` 可能有明显差异。最容易出问题的是：

- `RolloutStorage` 初始化参数。
- mini-batch generator 返回字段。
- recurrent policy 接口。
- actor-critic action distribution 字段名。
- checkpoint 保存和加载格式。

处理原则：以当前安装版 `rsl_rl` 为准，把 AMP 逻辑移植进去，而不是把旧版 rsl-rl 整包复制过来。

### 17.2 Isaac Lab manager-based env reset 语义

Isaac Lab 环境可能在 `step()` 内部处理 reset。AMP 需要 terminal AMP state，如果 reset 后再读取 AMP obs，会拿到新 episode 的初始状态，导致 transition 错误。

处理原则：

- 在 reset 发生前缓存 `terminal_amp_states`。
- 或在 wrapper 中基于 done env ids 保存 step 后、reset 前状态。

### 17.3 Motion 数据和 Ares 形态不匹配

A1 motion 不一定适合 Ares。即使代码跑通，也可能学不到合理步态。

处理原则：

- 第一阶段只用少量低速 trot 数据。
- 降低 `amp_reward_coef` 或提高 `amp_task_reward_lerp`。
- 观察 AMP reward 和速度跟踪 reward 的量级。
- 必要时重新生成 Ares 参考 motion。

### 17.4 Sim-to-real 风险

AMP policy 可能学到看起来像 motion 的高频动作。上硬件前必须检查：

- action rate
- joint velocity
- joint torque
- foot clearance
- base pitch/roll
- command tracking
- push recovery

AMP 迁移完成后仍应保留原有安全 reward 和 domain randomization。

## 18. 推荐初始超参数

从源仓库配置迁移的初始值：

```python
amp_reward_coef = 2.0
amp_task_reward_lerp = 0.3
amp_discr_hidden_dims = [1024, 512]
amp_replay_buffer_size = 1_000_000
amp_num_preload_transitions = 2_000_000
num_learning_epochs = 5
num_mini_batches = 4
entropy_coef = 0.01
```

如果训练不稳定，建议按顺序调整：

1. 把 `amp_task_reward_lerp` 提高到 `0.5`。
2. 把 `amp_reward_coef` 降到 `0.5` 或 `1.0`。
3. 减少 AMP obs 维度，只保留最核心字段。
4. 关闭 reference initialization，确认普通 reset 下能稳定。
5. 减小 learning rate。

## 19. 最小验收标准

AMP 迁移可以认为初步完成，需要满足：

1. 普通 `Flat-Ares-v0` 和 `Rough-Ares-v0` PPO 训练不受影响。
2. `Flat-Ares-AMP-v0` 可以注册并创建环境。
3. AMP motion loader 能输出和环境 AMP obs 同维度的数据。
4. `AMPOnPolicyRunner` 可以完成至少 5 次小规模 iteration。
5. TensorBoard 中有 AMP loss、grad penalty、expert/policy pred。
6. AMP checkpoint 可以保存和恢复。
7. `play.py` 可以加载 AMP checkpoint 中的 actor policy。
8. 导出的 ONNX 只包含 actor 推理，不依赖 discriminator。

## 20. 建议提交拆分

建议不要一次性提交所有迁移。可以按以下 commit 拆分：

1. `docs: add AMP migration plan`
2. `feat: add local AMP rl package skeleton`
3. `feat: add AMP motion loader and Ares motion mapping`
4. `feat: expose AMP observations for Ares env`
5. `feat: add AMP runner and AMPPPO`
6. `feat: register Ares AMP task and agent config`
7. `feat: support AMP runner selection in train script`
8. `test: add AMP motion and observation diagnostics`

这样每一步都能单独验证，也方便回退。

## 21. 待确认问题

迁移前需要确认：

1. 使用 A1 mocap 数据作为 Ares 初始 expert motion，还是已有 Ares 专用 motion 数据。
2. Ares policy action order、sim joint order、硬件 joint order 是否完全一致。
3. AMP obs 是否包含足端位置/速度，还是只用 root + joints。
4. 是否要第一版就支持 reference state initialization。
5. 目标是只在平地 `Flat-Ares` 上做 AMP，还是后续也要支持 `Rough-Ares`。
6. AMP policy 是否需要沿用当前 ONNX 导出和部署链路。

建议第一版目标限定为：

```text
Flat-Ares-AMP-v0 + trot motion + no reference initialization + policy-only export
```

跑通后再逐步扩展到 reference initialization、更多 motion、rough terrain 和硬件部署。
