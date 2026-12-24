# 开源模型启发式演化对照实验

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

[第一批编号、单批调试及 CPU 分配说明](docs/first.md) · [实验协议](docs/protocol.md)

<details>
<summary>仅限另行指定的实验或手动安装。第一批使用上方总命令即可，以下为完整六模型计划。</summary>

请在仓库根目录操作。按模型和基线分为 **24 批，每批 18 对实验**。一次只需执行分配给你的脚本。每对包括原生和五路注意力增强，四个基线的增强系数均为 2。

四种方法的原生组和增强组各有 **200 次演化 LLM 调用上限**，辅助调用和重试计入，各模型和方法直接加载同一任务的 8 份 Qwen3-4B 初始代码，按当前实例重新评估，初始化不调用模型。RefineEvo 的第五路优先增强已检索到的反思，缺失时使用父代描述。各方法代数和计数规则见[实验协议](docs/protocol.md)。

本轮运行离线 BPP、CVRP、MKP、FSSP、JSSP 和 VRPTW。共 241 个实例，6 个模型和 4 个基线合计 432 对实验。各批次共用 [冻结实例清单](data/plan.csv)，[选样规则](docs/protocol.md#实例筛选) 对所有模型和方法一致。训练期间不重新抽样。

## 96 GB 单卡分批运行

在仓库根目录按下文安装环境。命令格式为 `./batch.sh 模型列表 基线列表 任务列表 [动作] --gpus 物理卡号`。多个名称用英文逗号分隔。脚本执行所列模型、基线、任务的全部组合，默认包含每个任务的三个规模及原生、增强两组。任务可填 `all`。只选一个任务时可加 `--groups 20,50` 等实际组名。

首次运行先准备权重。已有权重可跳过 fetch。下面示例只跑 ReEvo 的 FSSP。

```bash
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo fssp_gls plan
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo fssp_gls fetch
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo fssp_gls check
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo fssp_gls smoke --gpus 0
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo fssp_gls --gpus 0
```

下列为可单独分发的命令示例。每批只执行分配的那一行。更换模型或使用 RefineEvo 时先准备对应权重并做预检。

```bash
# 双模型，同一基线，一次跑两个任务
./batch.sh Qwen3.5-9B,Qwen3.5-4B reevo bpp_offline_aco,cvrp_aco --gpus 0
# 单模型，两种基线，共用一份模型权重
./batch.sh Qwen3.5-2B reevo,hercules jssp_gls,mkp_aco --gpus 0
# 单模型，一个基线，跑全六个任务
./batch.sh Qwen3-14B eoh all --gpus 0
# 双模型，仅跑一个数据组
./batch.sh Llama3.2-3B,Llama3.2-1B refineevo vrptw_lns --groups C --gpus 0
```

- 推荐先按同一基线分批，Qwen3.5 的 9B 和 4B 同批，2B 单批。下一阶段单跑 Qwen3-14B，最后两个 Llama 同批。若 CPU 充裕且 GPU 常等待求解，可把三个 Qwen3.5 放入同一条命令，追加 `--max-models-per-gpu 3`，对照实际每小时完成的评估数和争用记录。
- 默认同卡最多两个模型。9B 与 4B 合计预留 49,096 MiB，三个 Qwen3.5 合计预留 60,096 MiB。以启动时实际可用量为准。仅指定已分配的卡，双卡写 `--gpus 0,1`。不要同时开两条命令抢同一张卡。
- 每份模型权重在该轮调度中常驻，同一份权重的生成请求串行，独立实验可交错生成和评估。默认每份权重最多两对实验并行。每份权重占一个控制核，每对分配 1 至 6 个独立物理核。两模型各两对最多用 26 核。程序采样空闲物理核并加锁，资源不足时减少并发或等待。CPU 紧张可加 `--pairs-per-replica 1`。保持数值库单线程、原生和增强的先后顺序及各自预算。
- 脚本默认等待可用资源。结果按模型、基线和数据组分开，复用相同标签会跳过已完成的组。已有不同增强幅度的结果时，新批次统一加 `--tag x2`，续跑时保持标签一致。单批只执行部分任务时，按本次所选范围核对结果行数。

## 运行前必读（给代跑人员和 AI）

**可直接交给代跑 AI 的提示**

> 只执行分配给你的模型和基线。收到压缩包后在 Linux 上解压，进入 ahd_h100，先完成下方安装和预检。不要把旧项目的虚拟环境、模型目录或运行结果覆盖进来。每个批次使用 batches 下对应的脚本，保留默认的原生和增强两组。

> **先跑 Qwen3.5，再跑 Qwen3，最后跑 Llama。** 第一阶段做 Qwen3.5-9B、4B、2B，第二阶段做 Qwen3-14B，第三阶段做 Llama3.2-3B、Llama3.2-1B。每阶段完成指定基线的原生和增强后再进入下一阶段。阶段内可按资源并行。同一调度队列会自动分阶段，分开提交的任务由执行人员保证先后顺序。
>
> 请先查现有进程、空闲显存、物理核、内存及已有断点。可自行分配已获授权的 GPU，允许多个任务、多个模型同卡运行。用同一条带 `--share-gpu` 的 `sequence.sh` 命令管理同卡的组合。
>
> 以完成同等工作量的总耗时为准。先在小范围比较独占与共享时的吞吐、单次生成耗时和峰值显存。用相同输入、种子核对输出和增强位置，再用同一候选和实例核对目标值、迭代数、墙钟时间和 CPU 时间。结果受影响、吞吐下降或显存余量不足时，依次减少同卡模型数、并发实验数，必要时恢复单独运行。不要为提高利用率改动数据、初始化、预算、生成顺序或求解时限。
>
> CPU 求解必须按物理核隔离，避开推理核和其他任务，同一物理核的两个超线程不能分给不同任务。保持数值库单线程。若发现争用，暂停检查并从断点恢复。不同批次分别保存和汇报。

**实现范围**　同一张卡上的不同模型各有独立进程。同一模型可服务多对实验，默认最多 2 对，CPU 求解与 GPU 生成可重叠。单个模型进程逐条生成，五路子代仍按原顺序执行。调度器检查资源容量，实际速度和限时求解稳定性需要在目标机核验。

## 1. 安装

Linux x86-64，Python 3.12（带 venv），Bash、taskset、nvidia-smi，以及能运行 PyTorch 2.8.0 cu128 的驱动。需要能读取物理核拓扑、进程显卡占用和 /proc/pressure/memory。使用作业分配给你的独占整卡及 CPU 核。每个模型副本至少留一个推理核和一个求解核。请在无敏感数据的隔离账号或计算容器中运行。程序会执行模型生成的代码，AST 检查、子进程和资源上限无法提供完整安全隔离。

```bash
bash setup.sh
./run.sh plan
./verify.sh quick
```

若 Python 命令为 python，使用 `PYTHON=python bash setup.sh`。安装脚本单独创建 CPU 求解环境 .venv 和 GPU 推理环境 .gpu-env。首次安装需要联网。仅检查数据和执行导出时可用 `./setup.sh cpu`。离线权重就绪后，实验本身不调用闭源 API。无需任何原服务器项目目录。

全量 plan 应显示 241 个实例、432 对。quick 不用下载真实权重。它用微型权重测试模型架构、分词、分片读取、混合缓存和五路增强。`./verify.sh full` 还会占用少量独立物理核验证求解、模拟演化和续跑。

## 2. 权重和首个实验

默认从当前仓库 models/ 读取。也可在每个终端先执行 `export AHD_MODELS=/实际的模型根目录`。下一级目录名须与下表一致。已有权重可跳过 fetch。推理环境使用 Transformers 5.10.4，旧环境需要重新执行安装脚本。RefineEvo 还需要 sentence-transformers/all-MiniLM-L6-v2，fetch 会自动包含它。

|命令中的模型名|权重目录|增强层数 / 文本总层数|单卡空闲门槛 MiB|
|---|---|---:|---:|
|Qwen3-14B|Qwen3-14B|40 / 40|38000|
|Qwen3.5-9B|Qwen3.5-9B|8 / 32|28000|
|Qwen3.5-4B|Qwen3.5-4B|8 / 32|17000|
|Qwen3.5-2B|Qwen3.5-2B|6 / 24|11000|
|Llama3.2-3B|Llama-3.2-3B-Instruct|28 / 28|12000|
|Llama3.2-1B|Llama-3.2-1B-Instruct|16 / 16|8000|

两个 Llama 仓库需分别获得 Meta 访问授权。下载时使用有权限的 Hugging Face 账号登录或在环境中提供 HF_TOKEN。不要把密钥写入代码。可先单独下载已获授权的模型。

Qwen3.5 仅加载文本解码器。五路分别在全注意力层对目标提示区域加 ln(增强系数)，线性注意力层保持原样。Qwen3 和 Llama 的全部文本层都参与增强。每款模型的原生组、增强组使用相同的聊天模板和推理参数。Qwen 关闭思考模式。

表中数值是启动时检查的空闲显存门槛，实际峰值需在目标机验证。每卡一个模型副本同时处理两对实验时，建议预留 13 个独立物理核，双卡共 26 个。CPU 不足时程序会减少并发。先核对磁盘配额，六款权重按 BF16 约需 70 GB，另外为安装、缓存、原始回执和导出预留空间。

第一阶段可单独执行 `./run.sh check --models Qwen3.5-9B,Qwen3.5-4B,Qwen3.5-2B`，无需等待 Llama 授权。全部权重就绪后运行 `./run.sh check`。它离线检查六款模型、RefineEvo 的 MiniLM、分片索引、文件长度、分词模板和增强区域，不启动正式实验。若只负责一批，按下方示例仅检查该批。check 不会验证每个参数值或实测显存，实际用卡前仍需 smoke。

下载只在 fetch 时联网。Llama 授权未完成时，可先单独准备 Qwen。完整的 RefineEvo 批次须用对应的 refineevo.sh 做 fetch 和 smoke。

以 Qwen3.5-4B × ReEvo 为例，在项目根目录执行。已有相应权重可跳过第一行。GPU 编号以当前运行环境的 nvidia-smi 为准。plan 只检查计划，smoke 做短生成检查，最后一行才开始正式实验。

```bash
./batches/Qwen3.5-4B/reevo.sh fetch
./batches/Qwen3.5-4B/reevo.sh plan
./batches/Qwen3.5-4B/reevo.sh check
./batches/Qwen3.5-4B/reevo.sh smoke --gpus 0
./batches/Qwen3.5-4B/reevo.sh --gpus 0
```

## 3. 按模型和方法分批执行

每个模型目录中的脚本只运行一个组合，包含 6 个任务、18 个独立数据组，每组固定 13 或 14 个实例（原始 10 例加 3 或 4 例）。每组先跑原生，再复用相同初始化跑增强。每批共 18 对实验，默认种子 2024。每个数据组独立演化。只运行分配给你的组合。

|模型目录|ReEvo|Hercules|EoH|RefineEvo|
|---|---|---|---|---|
|batches/Qwen3-14B/|reevo.sh|hercules.sh|eoh.sh|refineevo.sh|
|batches/Qwen3.5-9B/|reevo.sh|hercules.sh|eoh.sh|refineevo.sh|
|batches/Qwen3.5-4B/|reevo.sh|hercules.sh|eoh.sh|refineevo.sh|
|batches/Qwen3.5-2B/|reevo.sh|hercules.sh|eoh.sh|refineevo.sh|
|batches/Llama3.2-3B/|reevo.sh|hercules.sh|eoh.sh|refineevo.sh|
|batches/Llama3.2-1B/|reevo.sh|hercules.sh|eoh.sh|refineevo.sh|

**单独启动**。按分配选择对应命令，先确保权重已下载。

```bash
./batches/Qwen3-14B/hercules.sh --gpus 0
./batches/Qwen3.5-9B/refineevo.sh --gpus 0
```

**顺序执行**。把已准备好权重的组合用英文逗号连接。下例依次运行 Qwen3.5-4B × ReEvo、Qwen3.5-4B × Hercules、Qwen3.5-2B × EoH。每批独立导出，上一批成功退出后才启动下一批。遇到执行错误时队列停止。原算法按规则提前结束的轨迹会标记实际状态。

```bash
./batches/sequence.sh Qwen3.5-4B/reevo,Qwen3.5-4B/hercules,Qwen3.5-2B/eoh --gpus 0
```

**分三个阶段执行**。以 ReEvo 为例，每个阶段先做短生成检查，再正式运行。用 `&&` 确保前一阶段成功结束后才进入下一阶段。两张卡可改用 `--gpus 0,1`。若指定多个基线，按阶段完成全部指定基线。

```bash
./batches/sequence.sh Qwen3.5-9B/reevo,Qwen3.5-4B/reevo,Qwen3.5-2B/reevo smoke --gpus 0 --share-gpu &&
./batches/sequence.sh Qwen3.5-9B/reevo,Qwen3.5-4B/reevo,Qwen3.5-2B/reevo --gpus 0 --share-gpu --wait &&
./batches/Qwen3-14B/reevo.sh smoke --gpus 0 &&
./batches/Qwen3-14B/reevo.sh --gpus 0 --wait &&
./batches/sequence.sh Llama3.2-3B/reevo,Llama3.2-1B/reevo smoke --gpus 0 --share-gpu &&
./batches/sequence.sh Llama3.2-3B/reevo,Llama3.2-1B/reevo --gpus 0 --share-gpu --wait
```

- 第一阶段三个 Qwen3.5 同卡至少要有 60,096 MiB，第二阶段 Qwen3-14B 需 38,000 MiB，第三阶段两个 Llama 同卡至少要有 24,096 MiB 空闲显存。放不下时会拆分到其他已分配的卡或后续批次。单个模型也放不下时，请换用合适的卡。
- 追加 `--max-models-per-gpu 2` 可限制每卡最多两个模型。追加 `--pairs-per-replica 1` 可让每个副本一次只跑一对，也可根据实测提高并发数。省略 `--share-gpu` 保持原有的逐批顺序。
- 同一组合、标签的结果目录与顺序执行一致。共享命令中任一批设置 STOP 会暂停整条命令。独立启动的脚本不能加入已占用的卡。

**同一组合再开一轮**。同一命令默认续跑，跳过已完成的配对。需要单独保存新一轮时使用新标签，例如下方的 `r2`。标签只区分目录，不改变随机种子。后续续跑和导出均带上原标签。

```bash
./batches/Qwen3.5-4B/reevo.sh --gpus 0 --tag r2
```

**验收和续跑**　每批结束检查 results 下对应批次的 comparisons.csv，应有 18 行数据。paired 和 no_score 还需分别检查两侧 status，选父停止或无有效解均如实保留。pending、partial 或 error 要检查运行目录下的错误日志和 STOP 标记，排除故障后以相同路径和原命令续跑。避免用新标签重复运行已完成批次。整批交回 results 下的对应目录，原始 runs 留在计算机上用于续跑和复核。

**代码和实验输出分开存放。** 默认输出根目录是代码文件夹同级的 `../ahd_h100_output/`。下表及后文的 `runs/` 和 `results/` 都相对于输出根目录。代码目录改名后，默认输出目录随之改为同级的“代码目录名_output”。

如要使用其他磁盘，请在运行前执行 `export AHD_OUTPUT_DIR=/实际的外部输出目录`。运行、续跑和导出都使用同一个绝对路径。别把输出目录设在代码目录内。单独复制代码时无需复制任何实验结果。

|组合|运行记录及断点|回传目录|
|---|---|---|
|Llama3.2-1B × ReEvo|runs/h100_v1_Llama3.2-1B_reevo/|results/h100_v1_Llama3.2-1B_reevo/|
|Qwen3.5-4B × ReEvo|runs/h100_v1_Qwen3.5-4B_reevo/|results/h100_v1_Qwen3.5-4B_reevo/|
|Qwen3.5-4B × Hercules|runs/h100_v1_Qwen3.5-4B_hercules/|results/h100_v1_Qwen3.5-4B_hercules/|
|Qwen3.5-4B × ReEvo，标签 r2|runs/h100_v1_Qwen3.5-4B_reevo_r2/|results/h100_v1_Qwen3.5-4B_reevo_r2/|

分批脚本调用根目录的 `run.sh`。项目统一使用 `h100_v1`，模型名、方法名和可选标签仅用于区分实验批次。仅需单个任务或规模时仍可用 `./run.sh run --study h100_v1_Qwen3.5-4B_reevo_bpp120 --models Qwen3.5-4B --methods reevo --tasks bpp_offline_aco --groups 120 --gpus 0`。

## 4. 中断和回传

- 默认资源不足时退出，追加 `--wait` 可等待资源。不要同时启动同一批次。多机分工时分配不同组合。
- 如需停止 Qwen3.5-4B × ReEvo，在该批运行目录下创建 `runs/h100_v1_Qwen3.5-4B_reevo/STOP`。已发出的请求和正在评估的候选可能仍需时间。停止后移走该标记，重复原命令续跑。保留 runs/ 下的所有内容。
- 已提交的请求按哈希重放。未落盘的最后一次请求可能重新执行。模型、代码、配置、数据或回执不一致时检查错误日志。修改实验设置后换新标签。
- 每批结束时自动导出。中途回传或外部中断后需要手动导出时，使用对应脚本的 export 命令。以下两行分别导出默认批次和带 r2 标签的批次，仅执行已启动的那一批。

```bash
./batches/Qwen3.5-4B/reevo.sh export
./batches/Qwen3.5-4B/reevo.sh export --tag r2
```

**每批只回传对应的 results 子目录，保留目录名。** 检查 comparisons.csv 中的 pair_status 和实际调用数。每个目录包含以下七个文件。

|文件|内容|
|---|---|
|summary.csv|每个个体一行。先看平均目标值、平均 Gap、成功实例数及状态，按 ID 追溯父代|
|children.json|按个体 ID 保存完整代码、代码哈希、父代 ID 列表、代数、原始算子、增强区域和倍数|
|instances.json|按相同 ID 保存该组全部实例的状态、参考值、目标值、Gap、耗时、迭代数和具体解|
|comparisons.csv|每对一行。主结果使用该组全部 13 或 14 例，另列同一最优代码在原始 10 例上的 Gap 及差值。两侧目标值、Gap、增强减原生的百分点差、共同预算差、调用和失败数、反思增强及回退次数|
|instances.csv|各组最终选中代码的逐实例参考值、目标值、Gap、迭代数、运行时间和 CPU 核|
|winners.jsonl|每个有分数的实验组一条记录，含 winner_id、完整代码、哈希及是否来自初始化|
|protocol.json|实验设置、求解预算、模型信息与数据、初始化、源码和环境核验信息|

例如 `bpp_offline_aco/120/reevo/Qwen3.5-4B/2024/enhanced/G001_I003` 是该批增强组第 1 代第 3 个个体。用 `comparisons.csv` 的 `native_winner_id` 或 `enhanced_winner_id` 查询 `children.json`，沿 `parents` 逐级找到父代。再用同一个 ID 查 `instances.json` 可查看这一份代码的每个解。两组共同使用的初始个体只存一份，归到 `shared/G000_…`。跨批次汇总时同时保留目录名。

导出按已结束的原生组或增强组更新。失败个体也会保留，已并行完成的实例保留实际结果，无求解回执的实例标为 `not_scored`，失败个体的平均分留空。模型权重、完整提示和推理缓存均无需回传。详细字段见[个体记录](docs/protocol.md#个体记录)。

原始日志、断点和导出文件存放在代码目录外。若准备上传 Git，请以本目录为仓库根，保留脚本可执行位和 data 下的冻结数据。上游出处见 [vendor/sources.json](vendor/sources.json)。RefineEvo 本地源码快照未附独立 LICENSE，请先确认共享范围，建议使用项目私有仓库。

详细预算、并行规则、代码位置及验收方法见 [实验说明](docs/protocol.md)。

</details>
