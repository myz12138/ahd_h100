# 第一批运行指令

## 首次运行第一批，只执行这一条命令

在 Linux 服务器上进入含有 `run_first.sh` 的仓库根目录，复制下面这一行。示例使用一张 96 GB 显卡，若分配的物理卡号是 3，就把末尾的 `0` 改为 `3`。

```bash
bash run_first.sh --prepare --gpus 0
```

**执行后保持终端运行，等脚本显示「第一批 12 个子批全部完成」。无需再执行其他命令。** 建议在 tmux 中启动。

- 运行前需要 Python 3.12（带 venv）、Bash、taskset、flock、nvidia-smi、支持 CUDA 12.8 的驱动及联网权限。请使用无敏感数据的隔离环境，程序会执行模型生成的代码。
- 脚本自动安装依赖、下载权重并预检，再按 ReEvo、Hercules、EoH、RefineEvo 的顺序执行 01 至 12。CPU 按空闲物理核自动分配。
- 只跑 Qwen3.5-9B 和 Qwen3.5-4B，覆盖 6 个任务、18 个数据组，共 144 对原生与 2 倍增强实验。每侧最多 200 次演化调用。
- 终端持续显示进度和对比结果。默认汇总表为 `../ahd_h100_output/first_progress.csv`，日志为 `../ahd_h100_output/first.log`，详细结果在 `../ahd_h100_output/results/`。

### 其他命令（按需使用，不要依次执行）

| 什么时候用 | 命令 |
|---|---|
| 环境和权重已就绪，且上一次进程已经退出，继续未完成的实验 | `bash run_first.sh --gpus 0` |
| 已安装环境，只查看计划，不启动实验 | `bash run_first.sh plan` |
| 运行中，在另一个终端查看日志 | `tail -f ../ahd_h100_output/first.log` |

续跑请保持原卡号设置或改为新分配的物理卡号，沿用同一份代码、配置、权重和输出目录。等待资源时不要重复启动。安装或权重下载中断时，重新执行首次运行命令。

## 执行顺序与结果说明

命令清单在 [batches/first_commands.sh](../batches/first_commands.sh)。每次只运行一个编号，核对完成后继续下一个。两款模型在每个子批内部复用，子批结束释放，下一批重新加载。各编号内两个模型可同卡运行，求解器按可用物理核分配。程序报错或缺失结果时退出，保留断点。选父提前停止或无有效解属于实验结果，照实打印并继续。不要同时启动多个总命令。

- 运行中的对照每 5 分钟打印一次当前调用次数和含初始化的最优 Gap。每完成一对，立即显示模型、任务、两侧 Gap、实际调用次数、最终差值和相同调用次数下的差值。差值为增强减原生，单位为百分点。
- 完整日志从模型预检开始追加到 `../ahd_h100_output/first.log`。实时汇总表 `../ahd_h100_output/first_progress.csv` 只收录完成配对的结果，重启时从现存回执重建。最终核对各编号 results 下的 comparisons.csv。若使用 AHD_OUTPUT_DIR，上述路径以它为根目录。
- 在另一个终端查看日志用 `tail -f ../ahd_h100_output/first.log`。长时间运行建议在 tmux 中启动。CPU 争用时可在总命令后加 `--pairs-per-replica 1`，显存紧张时可加 `--max-models-per-gpu 1`。

## CPU 并行如何分配

每轮调度先检查作业允许的 CPU 范围、配额和物理核拓扑。采样 3 秒，同一物理核的所有硬件线程空闲率均达到 90% 且能获得独占锁才可选。求解器绑定到一个逻辑核，数值库单线程。同一物理核的另一个硬件线程不会分给其他求解器。

以一张 96 GB 卡、两个模型、两者均有充足待运行任务、显存和主存充足为例，默认每份模型最多并行两对实验，每对最多六个求解核。

|可用物理核|同时加载模型数|并行对照数|各对的求解核数|
|---:|---:|---:|---|
|1|0|0|等待|
|2|1|1|1|
|4|2|2|1、1|
|6|2|4|1、1、1、1|
|10|2|4|2、2、2、2|
|18|2|4|4、4、4、4|
|26 以上|2|4|6、6、6、6|

每份模型另用一个控制核。分配在每轮调度开始时更新，执行中保持绑核不变。发生被检测到的争用时，当前批可能中断，排查后用相同命令续跑。日志中的 LOAD 行列出模型、控制核和各组求解核。

## 可选操作，仅限单批调试或手动安装

使用总命令时无需再执行以下命令。只想先核验单个数据组时，可以先按下方步骤准备环境并运行 pilot。

### 单独准备环境

使用本次交付的代码，在仓库根目录运行。以下假设已分配一张物理编号为 0 的 96 GB 显卡。若分配的是其他卡，把命令中的 0 换成实际物理编号。

```bash
bash setup.sh
./verify.sh quick
./run.sh fetch --models Qwen3.5-9B,Qwen3.5-4B --methods reevo,hercules,eoh,refineevo
./run.sh check --models Qwen3.5-9B,Qwen3.5-4B --methods reevo,hercules,eoh,refineevo
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo bpp_offline_aco smoke --groups 120 --gpus 0
```

已有完整环境和权重时可跳过安装和下载。默认权重目录是仓库内 models。若权重在其他位置，先设置 AHD_MODELS 为权重根目录的绝对路径。RefineEvo 还会使用 MiniLM 做检索。正式实验仅用上述两个生成模型。预检失败时先排查，不要开始正式演化。

### 可选试跑，仅执行一个正式数据组

```bash
./first.sh pilot --gpus 0
```

只跑 ReEvo 的离线 BPP-120，共 13 个实例。两个模型各一对原生与增强。返回终端结果和两个 comparisons.csv，检查两组的实际调用次数、状态和 Gap。确认后再执行 01。pilot 与 01 共用输出目录，已完成的两对会跳过。保持代码、权重、输出根目录和配置不变。

### 子批次编号对照，使用总命令时无需手动执行

| 编号 | 基线 | 任务 | 只执行本行 |
|---|---|---|---|
| 01 | ReEvo | BPP、MKP | `./first.sh 01 --gpus 0` |
| 02 | ReEvo | FSSP、JSSP | `./first.sh 02 --gpus 0` |
| 03 | ReEvo | CVRP、VRPTW | `./first.sh 03 --gpus 0` |
| 04 | Hercules | BPP、MKP | `./first.sh 04 --gpus 0` |
| 05 | Hercules | FSSP、JSSP | `./first.sh 05 --gpus 0` |
| 06 | Hercules | CVRP、VRPTW | `./first.sh 06 --gpus 0` |
| 07 | EoH | BPP、MKP | `./first.sh 07 --gpus 0` |
| 08 | EoH | FSSP、JSSP | `./first.sh 08 --gpus 0` |
| 09 | EoH | CVRP、VRPTW | `./first.sh 09 --gpus 0` |
| 10 | RefineEvo | BPP、MKP | `./first.sh 10 --gpus 0` |
| 11 | RefineEvo | FSSP、JSSP | `./first.sh 11 --gpus 0` |
| 12 | RefineEvo | CVRP、VRPTW | `./first.sh 12 --gpus 0` |

每个编号覆盖两个模型、两个任务、每任务三个数据组，合计 12 对原生与增强。整个第一批共 144 对，含 pilot。各侧演化调用上限 200 次，随机种子 2024，读取冻结初始种群。四种方法的增强系数均为 2，原生组不增强。不要途中更改。

## 检查与续跑

- 只看计划可运行 `./first.sh 02 plan`。只读已导出的表格可运行 `./first.sh 02 report`。将 02 替换为实际编号。
- 每次命令只处理一个编号，结束后自动核对两份 comparisons.csv，每个模型应有 6 行数据，pilot 每个模型 1 行。表中正差值表示增强 Gap 更高。选父失败、提前停止、无有效解按原始状态保留。不要为补足调用次数手动重跑。
- 断电、程序报错或资源争用后，先检查旧进程已退出和日志原因。保持相同目录，重新执行同一编号命令，自动跳过已完成对照。不要清空 runs 或创建新标签。若程序因等待资源而暂时不动，不要再开第二条相同命令。
- 默认每份模型最多并行两对实验，自动检测空闲物理核并加锁，求解单线程且不共用物理核。不要在同一张卡另开多个独立命令。若 CPU 争用频繁，续跑可用 `./first.sh 02 --gpus 0 --pairs-per-replica 1`。若显存不足，可再加 `--max-models-per-gpu 1` 顺序处理两款模型。
- 默认回传仓库同级的 ahd_h100_output/results 下本批对应的两个目录，名称以 first01 等编号结尾。原始 runs 和模型权重保留在服务器上。若指定 AHD_OUTPUT_DIR，所有命令使用同一外部绝对路径。
