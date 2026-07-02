# Ares Training

本仓库是 Deep Robotics Ares 机器人在 Isaac Lab 中进行强化学习训练的扩展工程。项目基于 Isaac Lab extension 模板改造，提供 Ares 机器人资产、速度跟踪任务配置、RSL-RL 训练与回放脚本，以及若干训练诊断和模型导出工具。

当前仓库重点支持 Ares 四足机器人在平地和崎岖地形上的 locomotion 训练，已注册的任务包括：

- `Flat-Ares-v0`：平地速度跟踪任务。
- `Rough-Ares-v0`：崎岖地形速度跟踪任务。

仓库中也包含 Lite3、M20、X30 等 Deep Robotics 机器人模型资源，主要位于 `deep_robotics_model/`。

## 目录结构

```text
.
├── source/Ares_training/                 # Isaac Lab 扩展包
│   ├── Ares_training/assets/             # 机器人资产配置
│   └── Ares_training/tasks/              # Gym/Isaac Lab 任务注册与环境配置
├── scripts/reinforcement_learning/rsl_rl # RSL-RL 训练、回放脚本
├── scripts/tools/                        # 环境检查、run 对比、ONNX 导出等工具
├── deep_robotics_model/                  # Deep Robotics 机器人 URDF/USD/MJCF/mesh 资源
├── logs/                                 # 训练日志与 checkpoint，运行后生成
└── pyproject.toml                        # 代码格式化与静态检查配置
```

## 环境要求

- Linux 环境，带 NVIDIA GPU 的机器更适合训练。
- Python `>=3.10`。
- Isaac Sim / Isaac Lab 环境。仓库元数据标注兼容 Isaac Sim `4.5.0` 和 `5.0.0`。
- RSL-RL。训练脚本要求 `rsl-rl-lib >= 3.0.1`。

请先按照 Isaac Lab 官方文档安装 Isaac Sim 和 Isaac Lab，并确保可以通过 Isaac Lab 的 Python 环境启动仿真。

## 安装

在已安装 Isaac Lab 的 Python 环境中，将本扩展以 editable 模式安装：

```bash
python -m pip install -e source/Ares_training
```

如果没有直接激活 Isaac Lab 的 Python 环境，可以使用 Isaac Lab 启动脚本调用 Python，例如：

```bash
/path/to/IsaacLab/isaaclab.sh -p -m pip install -e source/Ares_training
```

安装后可以列出本仓库注册的任务：

```bash
python scripts/tools/list_envs.py
```

正常情况下应能看到 `Flat-Ares-v0` 和 `Rough-Ares-v0`。

## 训练

使用 RSL-RL 训练 Ares 平地任务：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Flat-Ares-v0 \
  --num_envs 4096 \
  --max_iterations 5000
```

训练崎岖地形任务：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Ares-v0 \
  --num_envs 4096 \
  --max_iterations 5000
```

常用参数：

- `--num_envs`：并行仿真环境数量。
- `--max_iterations`：PPO 训练迭代次数。
- `--seed`：随机种子。
- `--video`：训练过程中录制视频。
- `--resume --load_run <run_dir> --checkpoint <checkpoint>`：从 checkpoint 恢复训练。
- `--logger wandb|tensorboard|neptune`：选择日志后端。

训练日志默认写入：

```text
logs/rsl_rl/<experiment_name>/<timestamp>/
```

其中会保存 checkpoint、`params/env.yaml`、`params/agent.yaml` 以及可选视频。

## 回放与导出

回放训练好的策略：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task Flat-Ares-v0 \
  --checkpoint logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
  --num_envs 50
```

使用键盘控制目标速度进行单环境回放：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task Flat-Ares-v0 \
  --checkpoint logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
  --keyboard \
  --real-time
```

`play.py` 在加载 checkpoint 后会默认导出策略到 run 目录下的 `exported/`，包含：

- `policy.pt`
- `policy.onnx`

如果只需要快速从 checkpoint 导出 ONNX，且不想启动 Isaac Sim，可以使用：

```bash
python scripts/tools/export_onnx_fast.py \
  --checkpoint_path logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
  --robot lite3 \
  --output_path exported/policy.onnx
```

当前快速导出工具内置了 `lite3` 和 `m20` 的元数据配置。

## 常用工具

列出已注册任务：

```bash
python scripts/tools/list_envs.py
```

检查 Ares 初始站立稳定性：

```bash
python scripts/tools/check_ares_standing.py \
  --task Flat-Ares-v0 \
  --num_envs 1 \
  --steps 500
```

对比两次训练 run 的环境和 agent 配置：

```bash
python scripts/tools/compare_runs.py \
  logs/rsl_rl/<experiment>/<run_a> \
  logs/rsl_rl/<experiment>/<run_b>
```

## 开发说明

任务注册入口位于：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/__init__.py
```

Ares 平地和崎岖地形配置分别位于：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/flat_env_cfg.py
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/rough_env_cfg.py
```

RSL-RL PPO 配置位于：

```text
source/Ares_training/Ares_training/tasks/manager_based/locomotion/velocity/config/quadruped/ares/agents/rsl_rl_ppo_cfg.py
```

代码格式化和静态检查规则配置在 `pyproject.toml` 中，可使用 `ruff`、`pyright` 等工具进行检查。
