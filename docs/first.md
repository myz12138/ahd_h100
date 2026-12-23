# 第一批运行指令

只运行 Qwen3.5-9B 和 Qwen3.5-4B。在 Linux 上解压后进入仓库根目录。默认使用一张 96 GB 显卡，0 代表分配到的物理卡号。

## 一条命令执行完整第一批

新服务器首次运行，自动安装环境、验证、下载两款模型和检索权重、分别用 ReEvo 的 2 倍和 RefineEvo 的 4 倍做短生成预检，再执行 01 至 12。

```bash
bash run_first.sh --prepare --gpus 0
```

已有环境及权重，或上次中断后续跑，直接执行下面这一条。

```bash
bash run_first.sh --gpus 0
```

命令清单在 [batches/first_commands.sh](../batches/first_commands.sh)。每次只运行一个编号，核对完成后继续下一个。两款模型在每个子批内部复用，子批结束释放，下一批重新加载。各编号内两个模型可同卡运行，求解器按可用物理核分配。程序报错或缺失结果时退出，保留断点。选父提前停止或无有效解属于实验结果，照实打印并继续。不要同时启动多个总命令。单独看计划用 `bash run_first.sh plan`。

- 运行中的对照每 5 分钟打印一次当前调用次数和含初始化的最优 Gap。每完成一对，立即显示模型、任务、两侧 Gap、实际调用次数、最终差值和相同调用次数下的差值。差值为增强减原生，单位为百分点。
- 完整日志从模型预检开始追加到 `../ahd_h100_output/first.log`。实时汇总表 `../ahd_h100_output/first_progress.csv` 只收录完成配对的结果，重启时从现存回执重建。最终核对各编号 results 下的 comparisons.csv。若使用 AHD_OUTPUT_DIR，上述路径以它为根目录。
- 在另一个终端查看日志用 `tail -f ../ahd_h100_output/first.log`。长时间运行建议在 tmux 中启动。CPU 争用时可在总命令后加 `--pairs-per-replica 1`，显存紧张时可加 `--max-models-per-gpu 1`。

## 可选的单批操作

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

### 先跑一个正式数据组

```bash
./first.sh pilot --gpus 0
```

只跑 ReEvo 的离线 BPP-120，共 13 个实例。两个模型各一对原生与增强。返回终端结果和两个 comparisons.csv，检查两组的实际调用次数、状态和 Gap。确认后再执行 01。pilot 与 01 共用输出目录，已完成的两对会跳过。保持代码、权重、输出根目录和配置不变。

### 总命令的执行顺序及单批命令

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

每个编号覆盖两个模型、两个任务、每任务三个数据组，合计 12 对原生与增强。整个第一批共 144 对，含 pilot。各侧演化调用上限 200 次，随机种子 2024，读取冻结初始种群。当前配置下 ReEvo 增强 2 倍，Hercules、EoH、RefineEvo 增强 4 倍。不要途中更改。

## 检查与续跑

- 只看计划可运行 `./first.sh 02 plan`。只读已导出的表格可运行 `./first.sh 02 report`。将 02 替换为实际编号。
- 每次命令只处理一个编号，结束后自动核对两份 comparisons.csv，每个模型应有 6 行数据，pilot 每个模型 1 行。表中正差值表示增强 Gap 更高。选父失败、提前停止、无有效解按原始状态保留。不要为补足调用次数手动重跑。
- 断电、程序报错或资源争用后，先检查旧进程已退出和日志原因。保持相同目录，重新执行同一编号命令，自动跳过已完成对照。不要清空 runs 或创建新标签。若程序因等待资源而暂时不动，不要再开第二条相同命令。
- 默认每份模型最多并行两对实验，自动检测空闲物理核并加锁，求解单线程且不共用物理核。不要在同一张卡另开多个独立命令。若 CPU 争用频繁，续跑可用 `./first.sh 02 --gpus 0 --pairs-per-replica 1`。若显存不足，可再加 `--max-models-per-gpu 1` 顺序处理两款模型。
- 默认回传仓库同级的 ahd_h100_output/results 下本批对应的两个目录，名称以 first01 等编号结尾。原始 runs 和模型权重保留在服务器上。若指定 AHD_OUTPUT_DIR，所有命令使用同一外部绝对路径。
