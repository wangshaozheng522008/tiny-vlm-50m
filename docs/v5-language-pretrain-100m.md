# MiniLLM-87M 中文继续预训练

**2026-12-21 · 正式新增 100M 已完成，评测继续运行 · Improved using Qwen**。本次实际累计 120,001,696 个监督目标。六个阶段权重已保存，最终能力评测、INT4、独立 Test、模型评分和全量 pytest 完成后发布正式实测附录。历史诊断见 [首次库存与预检](v5-language-pretrain-initial.md)。人工评分 NOT_REQUIRED。

## 数据及许可范围

限定本地、非商业、非军事的语言建模研究。没有发布改编语料或模型权重。[独立来源清单](../configs/v5-pretrain-sources.json)包含数据地址、版本、文件长度、SHA256、文件观测时间、原文地址和排除记录。外部下载时间用本机下载文件最后写入的 UTC 时间记录。已有 Wikimedia 文件保留原提取清单和时间，不推断原 XML 的精确下载时刻。许可原文保存在清单指定的本地路径，冻结时核对摘要。

| 来源 | 准入范围与义务 |
|---|---|
| [中文维基百科](https://zh.wikipedia.org/)和[维基导游](https://zh.wikivoyage.org/) 20261101 | [Wikimedia 条款](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)及 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode)。只处理文本，保留贡献者修订号和永久链接格式。改动包括提取、简化字转换、规范化及选段，保留署名与相同方式共享义务。 |
| [OpenCSG SmolTalk 中文版](https://huggingface.co/datasets/opencsg/smoltalk-chinese/tree/5edf5d0d7b06794755cf78b274a150a4efe1c9d4) | 选用 Magpie 生成的日常、建议、信息问答、规划及备用创意问答分片。[数据卡](https://huggingface.co/datasets/opencsg/smoltalk-chinese)同时指向社区协议及 Apache 2.0。保留协议，商业用途不在本次范围。核对逐行生成模型，只接受 [Qwen2.5-72B](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE) 和 [DeepSeek-V2.5](https://github.com/deepseek-ai/DeepSeek-V2/blob/main/LICENSE-MODEL)。执行上游用途限制，全部计入合成预算。 |

检查了 Hugging Face、ModelScope 和 Wikimedia 的候选。排除 Qwen2-72B 生成的旧版 Magpie 中文集，因[上游模型条款](https://huggingface.co/Qwen/Qwen2-72B-Instruct/blob/main/LICENSE)限制训练其他模型。排除无法核清原网页用途的 FineWeb 混合库、许可缺失的 COIG-CQIA、来源不明的农林问答、角色冒充及高风险建议样本。当前规则只核验支持的来源和固定许可版本，不能保证网页贡献者未引用第三方内容，也不自动授权商用或分发。

## 数据与证据

1. 读取来源注册表，校验输入、版本、许可文件与关键条款。支持逐行 JSONL、JSON 数组、TXT 段落、Parquet 行组以及 gzip、xz、bz2、zstd。分片下载续传到独立临时文件。SQLite 同一事务提交文档、去重索引、统计及已处理行数。恢复时从逻辑行号续读，压缩文件可能重解码前缀。
2. NFKC、HTML 清理和 OpenCC 转换后按类型过滤。保留完整段落，区分 12 字符对话与 110 字符正文。过滤广告、乱码、疑似手机号和邮箱、高风险内容、重复段落及明显低信息文本。候选类别结合来源、角色交替、主题密度、首段与叙述结构。对生活类百科再检查正文集中度，剔除人物传记和日期列表等误标。无法可靠支持的候选不入选。
3. 复核 MiniMind、旧 Pilot、V4 和 V5 的哈希、原始来源行与 391,578 个独立历史索引条目。文档精确去重及五字符片段 bottom-k 草图近似去重。历史 300 题、97 条探针及 PR #22 验证、测试和泛化文本只用于筛查。拒绝完整问题或长答案命中，短答案自然出现单独计数。该检查不能穷尽语义改写。
4. 本地 [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b) 首轮校准 8/8。每个来源分片与类别组合按 Token 长度排序、分层随机抽取 200 条，不足则全检。长文审查首中尾节选，保存实际提示词、原始模型输出、原因代码、模型与样本摘要。合成问答额外检查相关性、事实与套话。低于 90% 自动剔除失败项、收紧过滤再审，未通过的批次不入池。抽样不等于逐条事实核验。审核模型与部分生成模型同属 Qwen 家族，可能共享偏差。
5. 冻结重放抽检、污染筛查、历史文件及文档签名。先按固定哈希顺序隔离独立 Val、Test，再分配 Train。每个文档只属于一个切分。采用现有 Tokenizer 重编码，目标配比分别为 40%、30%、20%、10%。Train 100M、Val 和 Test 各 1M。合成目标总上限为 20M，其中 Train 上限 19.6M。切分末文档可截断，保留真实目标。每篇首位置无损失，长文相邻窗口仅共享上下文，无跨文档、padding 或重复目标。原文 Token 指入选整篇追加 EOS 的编码长度，区别于实际存储、监督、重复和累计消费。

## 训练与验收

86,528,640 参数、24,576 词表。核对 PR #21 20M FP32、Tokenizer 与配置，模型 SHA256 为 `b5df228811485fe3cefa6fe1e910e70c7d836861f03479d4c7fad921ff656859`。沿用 [T1200 配置](../configs/pilot-v5-language-pretrain-100m-t1200.json)，新目录由 campaign_settings 指定。历史 GPU 诊断之外，新长度分布另做 100 步短程验证。正式任务回到 Base，重新初始化 AdamW。序列上限 1024，微批 1，累积 8，FP32、梯度检查点、学习率 1e-4 至 1e-5、2% 预热余弦调度、种子 42。按实际监督目标加权，尾批保留，单轮连续训练。

每 50 步及首次跨过每个 20M 边界时保存。阶段目录先原子发布，随后提交滚动收据。若在两者之间退出，验证阶段和待提交状态后续接。遇到非有限数值、磁盘不足或 CUDA 故障，终止该次进程并由用户服务重试。数据或身份不符时不绕过校验。六节点按新增 Val Loss 最低、平局取早选模，含 Base。另报旧 V5 和候选能力变化。final.pt 与 best.pt 分开，锁定后才使用独立 Test。Test 原始窗口明细、汇总及 FP32、INT4、数据、Tokenizer、配置、实现和选模锁均须复核。

沿用 PR #22 的 Raw 续写、Chat、填空及候选评分，97 题逐项报告正确答案相对于干扰项均值的每 Token 对数概率差。问答对 Greedy 输出做独立模型六维评分，保留原文、评分理由与适用项分母。工程验收与能力结论分别记录；完成后见实测附录。


## 正式训练实测进度（12 月 21 日）

冻结 Content ID 为 `ff3d4cad68eb917451b077c58f39e2eb9b9146a17922f089c4420835267f9662`。重新核验全部六个冻结文件的 SHA256，Train、Val 和 Test 文档 ID 两两互斥。训练集 234,929 篇，共 100,234,929 个存储 Token，其中 100,000,000 个有效监督目标。Val、Test 分别为 2,282 和 2,350 篇，各 1,000,000 个目标。Train 合成 18,736,151 个目标，三集合合计 19,136,151，低于 20M 上限。规划问答分片三次抽检均低于 90%，整批淘汰。

基于新数据的短程诊断完成 100 步和 305,044 个监督目标。正式训练另行初始化，完成 33,199 步，更新计时 74,611.666 秒（20.725 小时），平均 1,340.27 个监督目标/秒，峰值分配 1,924,612,608 字节。训练日志中 Loss 和梯度范数均为有限值，最终学习率为 1e-5。以下 Validation Loss 来自保存阶段时的实测记录，独立 Test 尚未解锁。

| 节点 | 更新步 | 实际新增监督目标 | 新 Val Loss | PPL |
|---|---:|---:|---:|---:|
| Base | 0 | 0 | 6.636769 | 762.63 |
| Stage 1 | 6,656 | 20,000,711 | 4.566123 | 96.17 |
| Stage 2 | 13,307 | 40,003,459 | 4.167226 | 64.54 |
| Stage 3 | 19,965 | 60,002,620 | 3.955735 | 52.23 |
| Stage 4 | 26,570 | 80,002,792 | 3.831158 | 46.12 |
| Stage 5 | 33,199 | 100,000,000 | 3.775223 | 43.61 |

暂停指令发出后，已启用的用户服务在之后系统启动时继续运行。恢复任务时 GPU 已正常，正式训练也已结束。为便于完整暂停，先禁用并停止自动完成服务，再禁用主服务，避免系统重启后意外续跑。

```bash
systemctl --user disable --now minillm-v5-100m-finish.service
systemctl --user disable --now minillm-v5-100m.service
```

恢复时重新启用两个服务，评测复用已提交的节点收据。阶段评测开始前的短程诊断和正式检查点仍可从原路径验证。

```bash
systemctl --user enable --now minillm-v5-100m.service
systemctl --user enable --now minillm-v5-100m-finish.service
```

### 运行事件与自动恢复

2026-12-17（上海时间）11:50，系统发生内存耗尽并终止了一个飞书进程，随后进入并退出休眠。内核记录 NVIDIA Xid 31 和 154，`nvidia-smi -q` 返回 GPU Recovery Action 为 Reboot，独立 PyTorch 进程 CUDA 初始化失败。[NVIDIA 的 Xid 说明](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html)区分设备重置和节点重启。没有重启桌面或重置正在使用的显卡。关掉本地审核服务器默认的 8 GiB 提示缓存，主服务设置 MemoryHigh 5 GiB、MemoryMax 7 GiB、MemorySwapMax 1 GiB。现有记录不足以把系统的内存事件归因到单个进程。

故障后审核模型由 llama.cpp 自动回退到 CPU，沿用同一模型哈希并重用已存决策。后端数值差异可能影响边界判断。正式训练只使用 CUDA，若初始化失败，服务保留审核与冻结进度等待设备恢复。系统启动后由用户服务自动复查。

故障前专项与 SFT 回归 60 项通过。故障跨越第一次 1,175 项全量运行，该轮 1,014 通过、113 失败、48 错误，日志包含设备不可用及训练中止后的连带失败。故障后专项 CPU 复跑 58 通过、2 个 CUDA 用例跳过。原始测试证据保存在本地 reports/v5-auto-100m，不能以 CPU 复跑代替最终 CUDA 验收。

## 复现与恢复

使用仓库根目录、原有资产布局和本机 PR #22 的 llama.cpp 运行时。另需 curl、pdftotext、systemd 用户会话。无需人工填写 review.json。重启续跑依赖用户管理器启动，本机已启用 linger。

```bash
.venv/bin/python -m pip install -e '.[dev]' -r requirements-pretrain.txt
bash scripts/install_v5_campaign.sh
systemctl --user status minillm-v5-100m
tail -f artifacts/v5-auto-100m/campaign.log
```

若进程退出，服务会自动重试。手动重启同一流程的命令为 `systemctl --user restart minillm-v5-100m`。独立步骤如下，运行服务时不另起相同任务。审核与评分期间单独运行 `bash scripts/v5_review_server.sh`，其余 GPU 步骤释放该服务。

```bash
.venv/bin/python scripts/run_v5_language_pretrain_100m.py inventory
.venv/bin/python scripts/run_v5_language_pretrain_100m.py audit
.venv/bin/python scripts/run_v5_language_pretrain_100m.py freeze
.venv/bin/python scripts/run_v5_language_pretrain_100m.py execute
.venv/bin/python scripts/run_v5_language_pretrain_100m.py evaluate
.venv/bin/python scripts/run_v5_language_pretrain_100m.py score
.venv/bin/python scripts/report_v5_auto.py
.venv/bin/python -m pytest
```

数据和审核记录位于 `artifacts/v5-auto-100m`，训练状态位于 `runs/v5-auto-100m`，Test 锁、评测明细及报告位于 `reports/v5-auto-100m`。历史 v1 路径保留。
