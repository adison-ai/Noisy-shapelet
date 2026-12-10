import subprocess
import os
import time
from pathlib import Path

dataset = 'HAR'    # 可选数据集: HAR, CWRU, Epilepsy
batch_size = '32' if dataset == 'Epilepsy' else '128'

# 设置可见 GPU 设备
my_env = os.environ.copy()
my_env["CUDA_VISIBLE_DEVICES"] = "0"

# 自定义数据集说明: 如需运行自有数据集, 只需在 ./data/<dataset>/ 下准备以下 4 个 .npy 文件,
# 并将上方 dataset 改为对应文件夹名即可直接运行 (无需修改代码):
#   - train_data.npy / test_data.npy : 3D 浮点数组, 形状 (N, C, L), N=样本数, C=特征通道数(单变量为1), L=序列长度
#   - train_label.npy / test_label.npy: 1D 整数数组, 形状 (N,), 类别标签从 0 开始连续编号 (0, 1, ..., K-1)
#   - (若已有真实含噪标签, 可直接提供形状为 (N_train,) 的 train_noise_label.npy 并跳过 generate_data.py)

# 噪声生成与 Shapelet / Noisy-shapelet 运行示例
# noise-mode:
#   - 随机噪声: sym (对称噪声), asym (非对称噪声), sym+asym (混合噪声)
#   - 实例噪声: ins_1 (ins_feat, 特征级实例噪声), ins_2 (ins_cond, 条件级实例噪声)
# label-noise (不同 noise-mode 下含义与取值范围不同):
#   - 当 noise-mode 为 sym / asym / sym+asym 时: 表示噪声比例, 取值范围 [0.0, 1.0)
#       * 0.0 表示无噪声 (仅在 sym 下搭配使用, 如 --noise-mode sym --label-noise 0.0)
#       * sym: (0.0, 1.0), 如 0.40, 0.60
#       * asym: (0.0, 0.50), 如 0.20, 0.45
#       * sym+asym: (0.0, 0.66), 如 0.40, 0.60
#   - 当 noise-mode 为 ins_1 / ins_2 时: 表示每类用于训练弱分类器的 few-shot 样本数 (正整数 >= 1)
#       * 需满足 few_shot * num_classes < 训练集总样本数; 数值越小, 弱分类器越弱, 实际噪声率越高
#       * 论文设置: HAR / CWRU 取 {40, 20, 10, 5}, Epilepsy 取 {20, 10, 5, 2}

commands = [
    {"cmd": ["python", "generate_data.py", "--dataset", dataset, "--noise-mode", "ins_1", "--label-noise", "10"], "cwd": r"."},    # generate noisy labels
    # {"cmd": ["python", "main.py", "--dataset", dataset, "--batch-size", batch_size, "--alpha", "0.0", "--seed", "42"], "cwd": r"."},    # Shapelet
    {"cmd": ["python", "main.py", "--dataset", dataset, "--batch-size", batch_size, "--alpha", "1.0", "--seed", "42"], "cwd": r"."},    # Noisy-shapelet
]

for item in commands:
    cmd, cwd = item["cmd"], item["cwd"]
    cwd = str(Path(cwd).resolve())    # 转换为绝对路径，防止中文路径问题
    print(f"\nRunning command: {' '.join(cmd)} | cwd: {cwd}")
    start_time = time.time()
    subprocess.run(cmd, cwd=cwd, encoding="utf-8", env=my_env)
    end_time = time.time()
    total_seconds_int = int(round(end_time - start_time))
    minutes = total_seconds_int // 60
    seconds = total_seconds_int % 60
    print(f"Elapsed time: {total_seconds_int}s ({minutes}min {seconds}s)")
