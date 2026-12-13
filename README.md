# 因果线性注意力复现

## 组员与分工

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 沈蔡子睦 | 241870147 | 复现 |
| 狄祉 | 241250054 | 实验复核与结果整理 |
| 缪周洋 | 241250010 | 测试与数值正确性校验 |
| 缪宇轩 | 241250009 | 论文原理与复现分析 |
| 待填写 | 待填写 | 待填写 |

## 选题背景

标准因果自注意力在训练时计算每个位置与其前缀之间的点积。逐 token 解码可以缓存历史键和值，缓存大小仍随上下文线性增加。Katharopoulos 等人把注意力相似度改为正特征映射的内积，使历史信息可以压缩进固定形状的状态。本项目复现论文第 3.2–3.4 节的 ELU 核、因果前缀和与递推更新，并比较同一数据和训练预算下的语言建模质量与注意力开销。 [Transformers are RNNs, ICML 2020](https://proceedings.mlr.press/v119/katharopoulos20a.html)

## 方法

对每个头，令 $q_t,k_t\in\mathbb{R}^d$， $v_t\in\mathbb{R}^{d_v}$，特征映射 $\phi(x)=\mathrm{ELU}(x)+1$。论文式 (7)–(12) 和 (18)–(19) 给出以下递推，从零状态开始。

$$
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t) v_t^\top, \\
z_t &= z_{t-1} + \phi(k_t), \\
y_t &= \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t + \varepsilon}.
\end{aligned}
$$

实现将 $\varepsilon$ 设为 $10^{-6}$，以稳定接近零的分母。显式参考实现先生成 $\phi(Q)\phi(K)^\top$ 的下三角矩阵，再按行归一化。训练和整段前向使用分块计算，块内计算带因果遮罩的核，块间用此前各块的键值外积和与键和补齐前缀。尾块在特征映射后补零，使补齐位置的贡献为零。令序列长度为 $T$，分块宽度为 $C$，每个头的计算量为 $O(T[d d_v+C(d+d_v)])$。固定其他维度时，计算量和中间张量规模均随 $T$ 线性增长。反向传播使用 PyTorch 自动微分，保留训练所需的中间张量。

解码时，每个头只保存 $S_t$ 和 $z_t$，分别包含 $d d_v$ 和 $d$ 个元素。Softmax 基线每个头保留 $T(d+d_v)$ 个历史键值元素。两种方法均允许当前 token 关注自身。

## 环境与运行

本项目使用 Python 3.12 和 PyTorch 2.8.0，图表由 Matplotlib 生成。训练和测速脚本支持 CPU 和 CUDA。复跑 GPU 实验时，可使用 PyTorch 的 CUDA 12.8 wheel。以下命令均在仓库根目录运行。

```bash
python -m venv .venv
```

Windows PowerShell 激活方式为 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux Bash 激活方式为 `source .venv/bin/activate`。也可直接用虚拟环境中的 Python 运行以下命令。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Windows 和 Linux 的 CPU 环境可将第一条安装命令中的 `cu128` 改成 `cpu`。macOS 可直接运行 `python -m pip install -r requirements.txt`。以下两条命令可在 CPU 上快速检查数据、训练、评估和测速流程。

```bash
python train.py --device cpu --seeds 17 --steps 20 --eval-every 10 --context 64 --width 64 --heads 4 --layers 2 --batch-size 8 --output runs/smoke-training.json
python benchmark.py --device cpu --prefill-lengths 128 256 --decode-lengths 128 512 --rounds 3 --prefill-calls 4 --decode-calls 8 --output runs/smoke-benchmark.json
```

复跑正文实验和重绘图表的命令如下。

```bash
python benchmark.py --device cuda --output runs/benchmark.json
python train.py --device cuda --output runs/training.json
python plot_results.py --training runs/training.json --benchmark runs/benchmark.json --output-dir runs/figures
```

首次训练会下载固定版本的 Tiny Shakespeare 并校验 SHA-256。已有文件时会校验本地副本。`--data` 可以指定同一原始文件的本地路径。`data/`、`runs/` 和虚拟环境已在 Git 忽略规则中列出。

| 文件 | 用途 |
| --- | --- |
| `linear_attention.py` | 显式参考、并行分块和单步递推 |
| `model.py`、`corpus.py` | 共享 Transformer 结构和可复现的数据划分 |
| `train.py`、`benchmark.py` | 训练评估与注意力测速 |
| `plot_results.py`、`tests/` | 从 JSON 重绘图表与验证实现 |

## 实验设置

**语言建模。** Tiny Shakespeare 按原始顺序切分为前 90% 训练、中间 5% 验证、最后 5% 测试。字符词表只用训练段构建，留出段的未登录字符映射到独立 ID。训练从合法的起点均匀有放回抽样，预测下一个字符。验证和测试将各自留出段切成连续的 128 字符窗口，每个有效目标只记一次，舍去不足一窗的尾部。所有模型按固定步数结束，用最后一次更新的参数评估测试集。主指标为每字符比特数（BPC），等于以自然对数计算的平均交叉熵除以 $\ln 2$，越低越好。

两种模型均为 3 层预归一化 Transformer，宽度 128，4 个注意力头，前馈宽度 512，使用可学习位置嵌入和共享输入输出词嵌入。每组以相同种子初始化，并使用相同的训练窗口序列。种子为 17、29、47。每次 1,500 步，批大小 32，上下文 128。AdamW 的峰值学习率为 $10^{-3}$，前 100 步预热，其后余弦衰减至 $10^{-4}$，梯度裁剪阈值为 1。训练以 FP32 执行，并采用 PyTorch 的 `high` FP32 矩阵乘法精度设置。

**注意力测速。** 使用随机 FP32 张量，批大小 1，4 个头，每头 32 维。整段注意力前向比较显式 ELU 核、分块 ELU 核和 PyTorch 因果 Softmax SDPA，长度为 128 至 4,096。计时只覆盖从 Q、K、V 到输出的计算。SDPA 后端由 PyTorch 自动选择。单 token 解码比较线性递推和缓存 Softmax，长度为 128 至 131,072。两侧都在前缀缓存就绪后计时，包含写入当前 token 与计算输出。Softmax 把当前键值写入预分配的最后位置，线性侧更新前缀状态。缓存大小按持久张量的元素数和数据类型计算。每种配置预热 6 次，测 7 组并取每组平均耗时的中位数。整段前向每组 10 次，解码每组 50 次。GPU 计时在每组结束时同步，包含调用开销。整段前向的额外显存以调用前的输入分配为基准，记录 PyTorch 分配器的峰值增量。

## 实验结果

正式实验使用 Windows 11、Intel Core i7-14700HX、NVIDIA GeForce RTX 4070 Laptop GPU（8 GB）、Python 3.12.9、PyTorch 2.8.0+cu128。数据原始分段为 1,003,854 / 55,770 / 55,770 字符，验证与测试各评分 55,680 个字符，未登录字符数均为 0。 [训练原始记录](results/training.json) · [测速原始记录](results/benchmark.json)

### 数值正确性

在 GPU 上使用 2 个样本、3 个头、97 个位置的 FP32 张量，分别将分块前向和逐 token 递推与同核显式实现对照。最大绝对误差分别为 $1.49\times10^{-7}$ 和 $4.77\times10^{-7}$。单元测试还验证了分块边界、因果性、前缀续算和 Q、K、V 的梯度一致性。

### 语言建模

两种模型均有 619,904 个可训练参数，每次训练预测 6,144,000 个字符目标。下表报告第 1,500 步的验证和测试 BPC，汇总为三组种子的均值与样本标准差。

| 种子 | Softmax 验证 | 分块 ELU 验证 | Softmax 测试 | 分块 ELU 测试 |
| --- | ---: | ---: | ---: | ---: |
| 17 | 2.5571 | 2.6954 | 2.6193 | 2.7623 |
| 29 | 2.5603 | 2.6682 | 2.6526 | 2.7428 |
| 47 | 2.5584 | 2.6742 | 2.6595 | 2.7366 |
| 均值 ± 样本标准差 | 2.5586 ± 0.0016 | 2.6792 ± 0.0143 | 2.6438 ± 0.0215 | 2.7472 ± 0.0134 |

三组配对实验中，Softmax 的测试 BPC 均更低，平均差值为 0.1034 BPC。两种方法的平均测试字符准确率分别为 45.53% 和 43.52%。在 128 字符上下文下，Softmax 和分块 ELU 的训练更新耗时中位数分别为 13.51 秒和 27.20 秒，均按每次训练的更新总耗时统计。

![验证集 BPC 曲线和按种子配对的测试集结果](results/training.png)

曲线阴影为一个样本标准差。右图每条连线连接同一种子的两个测试 BPC，菱形标出各方法的均值。

### 注意力开销

**整段前向。** 延迟为每次前向的毫秒数，显存为 PyTorch 额外峰值分配。表中摘录 3 个长度。

| 上下文 | 显式 ELU（ms / MiB） | 分块 ELU（ms / MiB） | Softmax SDPA（ms / MiB） |
| ---: | ---: | ---: | ---: |
| 128 | 0.108 / 0.50 | 0.354 / 0.44 | 0.028 / 0.06 |
| 1,024 | 0.348 / 32.00 | 0.486 / 3.52 | 0.230 / 0.50 |
| 4,096 | 6.077 / 512.00 | 0.978 / 14.06 | 1.649 / 2.00 |

与使用同一核的显式参考实现相比，分块 ELU 在 4,096 token 时将额外峰值分配从 512.00 MiB 降至 14.06 MiB。PyTorch 的 Softmax SDPA 在该配置下用量为 2.00 MiB，说明实际显存占用也取决于算子实现。

**单 token 解码。** 延迟包含本步状态更新与输出计算，缓存为四个头的持久状态大小。

| 上下文 | 线性递推（ms） | 缓存 Softmax（ms） | 线性状态 | Softmax K/V |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.253 | 0.068 | 16.5 KiB | 128 KiB |
| 2,048 | 0.297 | 0.221 | 16.5 KiB | 2 MiB |
| 8,192 | 0.283 | 0.913 | 16.5 KiB | 8 MiB |
| 131,072 | 0.221 | 14.155 | 16.5 KiB | 128 MiB |

线性状态在全部长度下保持 16.5 KiB，缓存 Softmax 的状态随长度线性增加。短上下文时，分块与递推实现的多次张量操作带来固定开销。在本次单步微基准中，8,192 token 起的测点上线性递推耗时更短。测速使用合成注意力输入，131,072 token 的结果反映算子开销，语言模型的训练上下文为 128 字符。

![整段前向的延迟和额外显存，以及单 token 解码的延迟和缓存](results/scaling.png)

## 参考资料与许可

- Angelos Katharopoulos、Apoorv Vyas、Nikolaos Pappas、François Fleuret，*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*，ICML 2020。项目按论文公式独立实现。 [PMLR 论文](https://proceedings.mlr.press/v119/katharopoulos20a.html)
- Tiny Shakespeare 的下载来源为 Andrej Karpathy 的 `char-rnn` 固定提交。该提交的项目说明标注 MIT，古腾堡项目将莎士比亚原文合集标注为美国公版。 [语料文件](https://github.com/karpathy/char-rnn/blob/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt) · [上游许可说明](https://github.com/karpathy/char-rnn/blob/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/Readme.md#license) · [古腾堡项目版权说明](https://www.gutenberg.org/ebooks/100)
- 依赖包含 PyTorch（BSD 3-Clause）及 Matplotlib（Matplotlib 许可证）。实验模型均从随机初始化开始训练。 [PyTorch 许可证](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE) · [Matplotlib 许可证](https://matplotlib.org/stable/project/license.html)
