import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';

export type Lang = 'zh' | 'en';

type Dict = Record<string, string>;

const zh: Dict = {
  'app.tagline': 'LLM 推理工作台',
  'nav.simulator': '推理模拟器',
  'nav.planner': '选型计算器',
  'nav.benchmark': '实测校准',
  'nav.aria': '主导航',
  'lang.aria': '界面语言',
  'footer.methodology':
    '估算基于 Roofline 显存与带宽模型、离散事件调度模拟及可选真机校准；模型结构参数来自官方 config.json。结果用于架构规划参考，不构成性能承诺。',
  'common.copy': '复制',
  'common.copied': '已复制',
  'common.restoreDefault': '恢复默认效率',
  'common.clear': '清除报告',
  'common.tokens': 'tokens',
  'common.before': '校准前',
  'common.after': '校准后',
  'common.none': '无',
  'unit.ms': 'ms',
  'unit.tokensPerSec': 'tokens/s',
  'unit.qps': 'QPS',
  'unit.gib': 'GiB',
  'unit.gibPerGpu': 'GiB/卡',

  'warn.fp8-unsupported':
    '所选 GPU 不支持 FP8 张量核，FP8 权重无法按原生 FP8 加速运行，建议改用 BF16 或 INT8。',
  'warn.kv-head-divisibility':
    'TP 与 KV head 数不能互相整除，引擎可能复制 KV head，实际 KV 显存占用会高于切分估算。',
  'warn.cross-node-tp':
    '单个 TP 组跨 {param} 台物理节点，依赖 InfiniBand 或 RoCE 高速互联，否则集合通信会显著拉高 TPOT。',
  'warn.consumer-p2p':
    '消费级 GPU 无 NVLink 且部分平台禁用 P2P，多卡 AllReduce 走 PCIe 或主机内存时延迟会高于估算。',
  'warn.max-context-too-small':
    '平均输入长度超过当前 max_model_len，请求会被截断或拒绝，请调大 max_model_len。',
  'warn.no-kv-space':
    '扣除权重与激活开销后 KV 池空间不足，请增大 TP、降低上下文长度或改用更低比特量化。',
  'warn.native-fp8-hint':
    '该模型官方提供原生 FP8 权重，切换到 FP8 量化可直接加载官方权重，避免离线量化误差。',
  'warn.tp-replicates-kv':
    'TP 大于 KV head 数，KV Cache 会在部分 rank 间复制，继续增大 TP 对 KV 容量的收益递减。',
  'warn.max-model-len-exceeds-card':
    'max_model_len 超过模型官方上下文上限 {param} tokens，运行时会按官方上限截断或触发外推。',

  'sim.title': '推理模拟器',
  'sim.lede':
    '在浏览器里实时运行离散事件调度器，观察连续批处理、前缀缓存、分块预填充与 KV 块池如何决定 TTFT、TPOT 与吞吐。',
  'sim.presetLabel': '场景预设',
  'sim.play': '开始模拟',
  'sim.pause': '暂停',
  'sim.step': '推进 1 秒',
  'sim.reset': '重置',
  'sim.speed': '倍速',
  'sim.lensTitle': 'KV Cache 块池透镜',
  'sim.throughput': '实时输出吞吐',
  'sim.tokensPerSecUnit': 'tokens/s',
  'sim.simClock': '仿真时钟',
  'sim.totalBlocks': '块池总量',
  'sim.blocksUnit': '块',
  'sim.blockSizeNote': '每块 16 tokens，每格聚合约 {n} 块',
  'sim.blocksCaption': '块地址经固定步长交织排布（一一对应全部块），格内色块高度对应该区域驻留块的比例，颜色表示主导块状态。',
  'sim.legend.free': '空闲块',
  'sim.legend.cache': '可驱逐缓存',
  'sim.legend.shared': '共享前缀',
  'sim.legend.prefill': 'Prefill 写入',
  'sim.legend.decode': 'Decode 驻留',
  'sim.tracesTitle': '实时指标轨迹',
  'sim.chart.tps': '输出吞吐 (tokens/s)',
  'sim.chart.ttft': '首字延迟 TTFT p50 (ms)',
  'sim.chart.tpot': 'Token 间延迟 TPOT 均值 (ms)',
  'sim.warmup': '正在积累窗口样本，稍后自动绘制曲线',
  'sim.schedulerTitle': '调度策略',
  'sim.toggle.chunked': 'Chunked Prefill 分块预填充',
  'sim.toggle.chunked.hint': '把长 Prompt 切片混入解码批次，降低长输入对 TPOT 的阻塞。',
  'sim.toggle.prefix': 'Prefix Caching 前缀缓存',
  'sim.toggle.prefix.hint': '复用已计算的前缀 KV 块，命中部分无需重新 Prefill。',
  'sim.toggle.preempt': '重计算抢占',
  'sim.toggle.preempt.hint': 'KV 块耗尽时驱逐低优先级请求并回收其私有块，稍后重算。',
  'sim.controlsTitle': '流量与引擎参数',
  'sim.arrivalRate': '请求到达率',
  'sim.avgInput': '平均输入长度',
  'sim.avgOutput': '平均输出长度',
  'sim.sharedPrefix': '共享前缀长度',
  'sim.maxBatchedTokens': '单步 token 预算 (max_num_batched_tokens)',
  'sim.maxNumSeqs': '最大序列数 (max_num_seqs)',
  'sim.templates': '前缀模板数量',
  'sim.tp': '张量并行 (TP)',
  'sim.pattern': '到达模式',
  'sim.pattern.poisson': '泊松随机到达',
  'sim.pattern.burst': '周期性突发',
  'sim.hardwareLabel': '模拟硬件拓扑',
  'sim.tryHint': '可以试试：关闭“前缀缓存”观察 TTFT 变化，或在“突发流量”预设下关闭“Chunked Prefill”观察 TPOT 抖动。',
  'sim.stat.running': '运行中请求',
  'sim.stat.waiting': '排队请求',
  'sim.stat.kvUsed': '活跃 KV 占用',
  'sim.stat.completed': '已完成',
  'sim.stat.preemptions': '累计抢占次数',
  'sim.stat.hitRate': '窗口前缀命中率',
  'sim.stat.queueWait': '平均排队时长',
  'sim.stat.ttftP95': 'TTFT p95',
  'sim.stat.tpotP95': 'TPOT p95',
  'sim.tableTitle': '活跃请求队列',
  'sim.tableCount': '显示 {shown} 条，在途共 {total} 条',
  'sim.col.id': '请求编号',
  'sim.col.state': '当前状态',
  'sim.col.progress': '阶段进度',
  'sim.col.prompt': 'Prompt tokens',
  'sim.col.output': '已输出 tokens',
  'sim.col.blocks': '持有块数',
  'sim.col.cached': '前缀命中',
  'sim.col.ttft': 'TTFT',
  'sim.col.elapsed': '在途时长',
  'sim.state.waiting': '排队中',
  'sim.state.prefill': 'Prefill 中',
  'sim.state.decode': 'Decode 中',
  'sim.empty.title': '当前没有排队或运行中的请求',
  'sim.empty.body': '点击“推进 1 秒”或“开始模拟”，新到达的请求会立刻进入块池与调度队列。',

  'preset.chat.name': '日常多轮对话',
  'preset.chat.desc': '中等输入与输出、少量共享系统提示，典型交互式助手负载。',
  'preset.longdoc.name': '长文档共享前缀',
  'preset.longdoc.desc': '4K 长输入配合 3K 共享文档前缀，检验前缀缓存对 TTFT 的削减效果。',
  'preset.code.name': '高并发代码补全',
  'preset.code.desc': '短输入短输出、高到达率，对 TPOT 与调度开销极其敏感。',
  'preset.burst.name': '周期性突发流量',
  'preset.burst.desc': '每 8 秒集中涌入一批请求，观察排队积压、恢复速度与抢占行为。',
  'preset.kvp.name': 'KV 显存极限与抢占',
  'preset.kvp.desc': '长上下文配合较小显存约束，主动触发块池耗尽与重计算抢占。',

  'planner.title': '私有化部署选型计算器',
  'planner.lede':
    '输入模型架构、量化方式与业务 SLO，对比不同 TP/DP 组合的显存余量、KV 容量、持续吞吐与达标所需卡数。',
  'planner.configTitle': '模型与硬件参数',
  'planner.workloadTitle': '负载 SLO 与效率假设',
  'planner.model': '模型架构',
  'planner.gpu': 'GPU 型号',
  'planner.quant': '权重量化精度',
  'planner.kvPrecision': 'KV Cache 精度',
  'planner.kv.bf16': 'BF16 / FP16（2 字节）',
  'planner.kv.fp8': 'FP8（1 字节）',
  'planner.kvFp8Warn': 'FP8 KV Cache 依赖引擎与硬件支持；在不支持 FP8 的显卡上可能回退或报错。',
  'planner.repoOverride': '模型仓库 ID 或本地路径覆盖',
  'planner.repoOverride.hint': '留空使用官方 Hugging Face 仓库；INT4 量化请填写对应的 AWQ 权重仓库。',
  'planner.servedName': '对外服务名 served-model-name',
  'planner.gpuCount': '可用 GPU 总卡数',
  'planner.avgInput': '平均输入 tokens',
  'planner.avgOutput': '平均输出 tokens',
  'planner.sharedPrefix': '共享前缀 tokens',
  'planner.targetQps': '目标业务 QPS',
  'planner.sloTtft': 'TTFT SLO (ms)',
  'planner.sloTpot': 'TPOT SLO (ms)',
  'planner.maxModelLen': 'max_model_len 上限',
  'planner.maxNumSeqs': 'max_num_seqs 上限',
  'planner.advSummary': '高级显存与 Roofline 效率假设',
  'planner.memUtil': 'gpu_memory_utilization',
  'planner.actOverhead': '每卡激活与框架开销 (GiB)',
  'planner.bwEff': '显存带宽有效利用率',
  'planner.mfu': '计算效率 MFU',
  'planner.calibratedBadge': '已应用实测校准参数',
  'planner.enablePrefix': '启用 Prefix Caching',
  'planner.enableChunked': '启用 Chunked Prefill',
  'planner.arch.mla': 'MLA 低秩注意力：KV 潜变量在 TP rank 间通常复制，单 token KV 显存远低于同规模 MHA。',
  'planner.arch.gqa': 'GQA 分组查询注意力：KV head 随 TP 分片，单 token KV 体积适中。',
  'planner.arch.mha': 'MHA 多头注意力：每个头都有独立 KV，长上下文时 KV Cache 占用较高。',
  'planner.gpuNote.exportH20':
    'H20 拥有 96GB 大显存与 4.0 TB/s 带宽，但 BF16 算力仅 148 TFLOPS：Decode 性价比高，Prefill 计算容易成为瓶颈。',
  'planner.gpuNote.consumerP2P':
    'GeForce 消费级显卡无 NVLink 且部分平台限制 P2P，多卡 TP 对 PCIe 与主机内存通信敏感。',
  'planner.configSource': '查看该模型 Hugging Face config.json 来源',
  'planner.resultTitle': '推荐部署形态',
  'planner.recTopology': '推荐并行拓扑',
  'planner.recEmpty': '当前约束下没有可运行的 TP 方案',
  'planner.recEmptyHint': '请增加可用 GPU 总卡数、降低 max_model_len，或选择更激进的权重量化。',
  'planner.replicasDesc': '{replicas} 副本并行，共 {total} 张 {gpu}',
  'planner.stat.minTp': '显存可装下所需最小 TP',
  'planner.stat.gpusForQps': '满足目标 QPS 估算需卡',
  'planner.stat.poolQps': '所选池可持续 QPS',
  'planner.stat.estTtft': '目标 QPS 下预计 TTFT',
  'planner.vramTitle': '单卡显存构成',
  'planner.vram.weights': '模型权重',
  'planner.vram.kv': 'KV Cache 池',
  'planner.vram.overhead': '激活与运行时开销',
  'planner.vram.headroom': '预留余量',
  'planner.vram.caption':
    '预算按 gpu_memory_utilization = {u} 计算；该 TP 单副本 KV 池总计可容纳约 {tokens} tokens 的上下文。',
  'planner.verifyInSim': '在模拟器中验证所选方案',
  'planner.selectedForCmd': '当前选中 TP={tp}，已同步用于命令生成与模拟器验证。',
  'planner.tableTitle': 'TP / DP 方案对比',
  'planner.tableHint': '点击第一列 TP 按钮选中拓扑；推荐算法优先满足目标 QPS 与 SLO，再优化单卡效率。',
  'planner.col.tp': 'TP 并行度',
  'planner.col.replicas': '副本数',
  'planner.col.wGpu': '每卡权重',
  'planner.col.kvTokens': 'KV 池 tokens',
  'planner.col.conc': '稳态并发',
  'planner.col.tpot': 'TPOT（目标负载）',
  'planner.col.ttft': '预计 TTFT',
  'planner.col.qps': '池最大 QPS',
  'planner.col.needGpus': '达标需卡',
  'planner.col.status': '评估结论',
  'planner.badge.recommended': '推荐',
  'planner.badge.sloPass': 'SLO 达标',
  'planner.badge.targetMet': '吞吐达标',
  'planner.badge.sloMiss': 'SLO 未达',
  'planner.badge.noFit': '显存不足',
  'planner.warnTitle': '选中拓扑风险提示',
  'planner.noWarnings': '当前选中拓扑无架构或显存风险告警。',
  'planner.cmdTitle': '引擎启动命令',
  'planner.cmd.int4Note':
    '当前选择 INT4 (AWQ)：启动命令中的模型路径必须指向 AWQ 量化检查点，直接指向原始 BF16 仓库会加载失败。',
  'planner.cmd.nativeFp8Note': '模型本身即官方 FP8 权重，命令无需额外附加 --quantization 参数。',
  'planner.kvTokensUnit': 'tokens',
  'planner.cardsUnit': '张卡',

  'bench.title': '实测校准与报告导入',
  'bench.lede':
    '在目标机器上用零依赖 CLI 压测 OpenAI 兼容服务，导入 JSON 报告校准带宽与算力效率，让选型估算贴近真实内核表现。',
  'bench.cliTitle': '第一步：对服务端发起压测',
  'bench.cliLede':
    'CLI 仅使用 Python 标准库，支持流式 TTFT、ITL、TPOT 分位数统计，并自动生成 JSON 与离线 HTML 报告。',
  'bench.url': 'OpenAI 兼容 Base URL',
  'bench.modelName': '服务端模型名 (--model)',
  'bench.concurrency': '并发档位（逗号分隔）',
  'bench.requests': '每档请求数',
  'bench.inputTokens': '输入 tokens',
  'bench.outputTokens': '输出 tokens',
  'bench.prefixTokens': '共享前缀 tokens',
  'bench.hwNote': '硬件备注（写入报告）',
  'bench.mode.local': '仓库内免安装',
  'bench.mode.installed': 'kvlens-bench 命令',
  'bench.outNote': '命令结束后会生成 kvlens-results.json，拖到右侧（或下方）即可导入。',
  'bench.importTitle': '第二步：导入报告并匹配拓扑',
  'bench.fileLabel': '选择 kvlens-results.json',
  'bench.fileDropHint': '也可以直接把 JSON 文件拖放到此面板',
  'bench.loadSample': '加载合成示例',
  'bench.sampleNote':
    '暂时没有可用 GPU？内置合成示例来自 Qwen2.5-32B FP8 在 2× L40S（TP=2、FP8 KV）上的设定，加载时会自动切换到对应硬件拓扑以便对比。',
  'bench.sampleApplied': '已载入合成示例并匹配到 Qwen2.5-32B、L40S、FP8 权重、TP=2 拓扑。',
  'bench.parseErrorPrefix': '报告解析失败：',
  'bench.syntheticBadge': '合成示例数据（非真机测量）',
  'bench.realBadge': '真实压测报告',
  'bench.meta.model': '报告模型名',
  'bench.meta.endpoint': '压测端点',
  'bench.meta.hwNote': '硬件备注',
  'bench.meta.shape': '负载配置',
  'bench.meta.shapeValue': '输入 {i} / 输出 {o} tokens，前缀 {p}，每档 {r} 请求',
  'bench.tpLabel': '服务端 TP 并行度',
  'bench.targetSummary': '对比硬件拓扑',
  'bench.calTitle': '实测与 Roofline 预测对比',
  'bench.legend.measured': '实测 p50',
  'bench.legend.predicted': '模型预测 p50',
  'bench.mode.before': '校准前拟合',
  'bench.mode.after': '校准后拟合',
  'bench.chart.tpot': 'TPOT p50 随并发变化 (ms)',
  'bench.chart.ttft': 'TTFT p50 随并发变化 (ms)',
  'bench.applyCal': '保存为当前拓扑校准档案',
  'bench.calApplied': '已保存拓扑校准档案',
  'bench.calBwLabel': '显存带宽有效利用率',
  'bench.calMfuLabel': '计算效率 MFU',
  'bench.applyHint':
    '校准结果保存为绑定模型、GPU、量化、KV 精度与 TP 指纹的独立档案。选型与模拟仅在指纹匹配时自动应用；切换拓扑不会串用旧参数。MFU 校准使用首 token TTFT，避免思考时间干扰。',
  'bench.appliedNote':
    '校准档案已保存到对应指纹。当前拓扑若与指纹一致即自动生效，可前往选型计算器查看匹配 TP 的结果。',
  'bench.goPlanner': '前往选型计算器',
  'bench.resetCal': '重置为默认效率',
  'bench.tableTitle': '分并发档位实测明细',
  'bench.col.conc': '并发',
  'bench.col.req': '请求数',
  'bench.col.err': '失败数',
  'bench.col.rps': 'RPS',
  'bench.col.tps': '输出 tokens/s',
  'bench.col.ttft50': 'TTFT p50 (ms)',
  'bench.col.ttft95': 'TTFT p95 (ms)',
  'bench.col.tpot50': 'TPOT p50 (ms)',
  'bench.col.tpot95': 'TPOT p95 (ms)',
  'bench.errorsTitle': '主要报错信息',
  'bench.reading': '正在读取并解析报告…',
  'bench.reportEmptyTitle': '尚未加载压测报告',
  'bench.reportEmptyBody':
    '在左侧运行终端命令生成 kvlens-results.json 后拖入页面，或先加载合成示例体验校准对比与参数回写流程。',
  'bench.tpotBias': 'TPOT 预测偏差中位数（当前拟合）',
  'bench.ttftBias': 'TTFT 预测偏差中位数（当前拟合）',

  'common.shareLink': '分享链接',
  'sim.calibratedChip': '当前 TP 已应用校准档案',
  'planner.gpuNote.hccs':
    '昇腾 910B2 使用 HCCS 全互联（单对端链路 56 GB/s 双向，7 链路聚合 392 GB/s），不支持原生 FP8；376 TFLOPS 为官方 FP16/BF16 标称值（纯 Cube 矩阵峰值约 354）。',
  'planner.gpuNote.ifLink':
    'MI300X 采用 Infinity Fabric（单对端链路 128 GB/s 双向，7 链路聚合 896 GB/s），并非 NVSwitch 交换芯片全互联，多卡 TP 延迟特性不同。',
  'planner.gpuSpecSource': '查看 GPU 官方规格来源',
  'planner.calibratedScope': '仅对指纹匹配的拓扑自动生效：{fp}',
  'planner.otherProfileHint':
    '该模型已有其他 TP 或精度的校准档案（TP={tps}），当前 TP={tp} 未自动套用，可切换 TP 或针对当前 TP 重新压测校准。',
  'planner.manualSlidersHint':
    '滑块修改基础默认值；当存在匹配指纹的校准档案时，校准档案的带宽与 MFU 优先。点击恢复默认可移除当前 TP 的校准档案。',
  'custom.modelImportToggle': '自定义模型：粘贴 config.json 或从 HF 拉取',
  'custom.gpuImportToggle': '自定义 GPU：输入显存、带宽与算力',
  'custom.sourceRepo': 'HF 仓库拉取',
  'custom.sourceJson': '粘贴 config.json',
  'custom.hfRepoLabel': 'Hugging Face 仓库 ID 或链接',
  'custom.hfRepoHint': '例如 Qwen/Qwen3-8B 或 https://huggingface.co/Qwen/Qwen3-8B',
  'custom.fetchBtn': '拉取并添加模型',
  'custom.fetching': '正在拉取…',
  'custom.jsonLabel': 'config.json 内容',
  'custom.jsonHint':
    '自动识别 GQA / MHA / MLA、MoE 专家数与参数量估算；多模态 text_config 自动展开，混合线性注意力架构暂不支持。',
  'custom.optLabel': '自定义显示名（可选）',
  'custom.addJsonBtn': '解析并添加模型',
  'custom.modelAdded': '已添加自定义模型 {label}，并切换为当前模型。',
  'custom.gpuAdded': '已添加自定义 GPU {label}，并切换为当前 GPU。',
  'custom.gpuLabel': 'GPU 名称',
  'custom.gpuVendor': '厂商',
  'custom.memGB': '显存 (GB)',
  'custom.bwGBs': '显存带宽 (GB/s)',
  'custom.bf16Tflops': 'BF16 算力 (TFLOPS)',
  'custom.interGBs': '单链路互联带宽 (GB/s)',
  'custom.maxPerNode': '单机最大卡数',
  'custom.supportsFp8': '支持原生 FP8 张量核',
  'custom.nvlink': 'NVLink 级低延迟互联',
  'custom.addGpuBtn': '添加并选用 GPU',
  'custom.customBadge': '自定义',

  'bench.loadModeLabel': '压测负载模式',
  'bench.loadMode.closed': '闭环并发',
  'bench.loadMode.open': '开环 QPS',
  'bench.qpsLevels': '目标 QPS 档位（逗号分隔）',
  'bench.qpsHint':
    '开环模式按泊松间隔发送请求，不等待前一请求完成，可暴露过载排队。与 --concurrency 互斥。',
  'bench.examplesLabel': '示例报告库（不同硬件拓扑）',
  'bench.examplesPlaceholder': '选择示例报告直接加载…',
  'bench.examplesHint':
    '文件位于仓库 examples/reports/，全部明确标注为物理模型合成数据（非真机实测）。',
  'bench.exampleApplied':
    '已加载示例并匹配对应硬件拓扑。该示例为物理模型合成数据，非真机测量。',
  'bench.example.l40s-qwen25-32b-closed': 'Qwen2.5-32B FP8 / 2x L40S (TP=2, 闭环)',
  'bench.example.h100-qwen3-32b-closed': 'Qwen3-32B FP8 / 2x H100 (TP=2, 闭环)',
  'bench.example.b200-deepseek-r1-closed': 'DeepSeek-R1 MLA FP8 / 8x B200 (TP=8, 闭环)',
  'bench.example.mi300x-qwen3-30b-openloop': 'Qwen3-30B-A3B MoE / 2x MI300X (TP=2, 开环 QPS)',
  'bench.modeBadge.open': '开环压测',
  'bench.modeBadge.closed': '闭环压测',
  'bench.ttftMetricLabel': 'TTFT 口径',
  'bench.ttftMetric.first': '首 token（含思考）',
  'bench.ttftMetric.answer': '正文首 token',
  'bench.chart.ttftFirst': '首 token TTFT p50 (ms)',
  'bench.chart.ttftAnswer': '正文 TTFT p50 (ms)',
  'bench.chart.tpotOpen': 'TPOT p50 随目标 QPS 变化 (ms)',
  'bench.axisOpenNote':
    '横轴为目标泊松到达 QPS（offered QPS）；表格同时给出实际完成 RPS 与峰值在途并发。',
  'bench.axisClosedNote':
    '横轴为闭环并发档位（完成即补，可能掩盖过载排队，建议配合开环 --qps 交叉验证）。',
  'bench.col.loadQps': '目标 QPS',
  'bench.col.inflight': '峰值在途',
  'bench.col.ttftFirst50': '首 token TTFT p50',
  'bench.col.ttftAnswer50': '正文 TTFT p50',
  'bench.col.reasonMean': '思考 tok 均值',
  'bench.profileFpLabel': '绑定指纹',
  'bench.calibratedExisting': '当前目标指纹已有校准档案',
};

const en: Dict = {
  'app.tagline': 'LLM Inference Workbench',
  'nav.simulator': 'Simulator',
  'nav.planner': 'Planner',
  'nav.benchmark': 'Calibration',
  'nav.aria': 'Primary navigation',
  'lang.aria': 'Interface language',
  'footer.methodology':
    'Estimates use a Roofline memory and bandwidth model, discrete-event scheduling simulation, and optional hardware calibration. Model topology comes from official config.json files. Figures guide planning and are not performance guarantees.',
  'common.copy': 'Copy',
  'common.copied': 'Copied',
  'common.restoreDefault': 'Reset to default efficiency',
  'common.clear': 'Clear report',
  'common.tokens': 'tokens',
  'common.before': 'Before',
  'common.after': 'After',
  'common.none': 'None',
  'unit.ms': 'ms',
  'unit.tokensPerSec': 'tokens/s',
  'unit.qps': 'QPS',
  'unit.gib': 'GiB',
  'unit.gibPerGpu': 'GiB/GPU',

  'warn.fp8-unsupported':
    'This GPU lacks FP8 tensor cores. FP8 weights cannot run native FP8 math; prefer BF16 or INT8.',
  'warn.kv-head-divisibility':
    'TP and KV head count do not divide evenly. Engines may replicate KV heads, raising real KV memory above the sharded estimate.',
  'warn.cross-node-tp':
    'A single TP group spans {param} physical nodes. Requires InfiniBand or RoCE; standard Ethernet will inflate TPOT.',
  'warn.consumer-p2p':
    'Consumer GPUs have no NVLink and may restrict P2P. AllReduce over PCIe or host memory can exceed modeled overhead.',
  'warn.max-context-too-small':
    'Average input exceeds max_model_len. Requests will be truncated or rejected; increase max_model_len.',
  'warn.no-kv-space':
    'Insufficient KV pool after weights and activations. Increase TP, shorten context, or use a lower-bit weight quant.',
  'warn.native-fp8-hint':
    'This model ships native official FP8 weights. Selecting FP8 avoids offline quantization loss and extra flags.',
  'warn.tp-replicates-kv':
    'TP exceeds the KV head count, so KV cache is replicated on some ranks and extra TP yields diminishing KV capacity.',
  'warn.max-model-len-exceeds-card':
    'max_model_len exceeds the model card limit of {param} tokens. Runtime will clamp or require RoPE extrapolation.',

  'sim.title': 'Inference Simulator',
  'sim.lede':
    'Run a live discrete-event scheduler in your browser to see how continuous batching, prefix caching, chunked prefill, and the KV block pool shape TTFT, TPOT, and throughput.',
  'sim.presetLabel': 'Scenario presets',
  'sim.play': 'Run simulation',
  'sim.pause': 'Pause',
  'sim.step': 'Step 1s',
  'sim.reset': 'Reset',
  'sim.speed': 'Speed',
  'sim.lensTitle': 'KV Cache Block Lens',
  'sim.throughput': 'Live output throughput',
  'sim.tokensPerSecUnit': 'tokens/s',
  'sim.simClock': 'Sim clock',
  'sim.totalBlocks': 'Pool blocks',
  'sim.blocksUnit': 'blocks',
  'sim.blockSizeNote': '16 tokens per block, ~{n} blocks per cell',
  'sim.blocksCaption':
    'Block addresses are interleaved by a fixed coprime stride (every block mapped once). Bar height shows cell occupancy; color marks dominant state.',
  'sim.legend.free': 'Free',
  'sim.legend.cache': 'Evictable cache',
  'sim.legend.shared': 'Shared prefix',
  'sim.legend.prefill': 'Prefill write',
  'sim.legend.decode': 'Decode resident',
  'sim.tracesTitle': 'Live Metric Traces',
  'sim.chart.tps': 'Output throughput (tokens/s)',
  'sim.chart.ttft': 'TTFT p50 (ms)',
  'sim.chart.tpot': 'Mean TPOT (ms)',
  'sim.warmup': 'Collecting window samples; traces appear shortly',
  'sim.schedulerTitle': 'Scheduling Policies',
  'sim.toggle.chunked': 'Chunked Prefill',
  'sim.toggle.chunked.hint': 'Slices long prompts into decode batches to protect TPOT.',
  'sim.toggle.prefix': 'Prefix Caching',
  'sim.toggle.prefix.hint': 'Reuses computed prefix KV blocks instead of recomputing them.',
  'sim.toggle.preempt': 'Recompute Preemption',
  'sim.toggle.preempt.hint': 'Evicts low-priority sequences when blocks run out and recomputes later.',
  'sim.controlsTitle': 'Traffic & Engine Parameters',
  'sim.arrivalRate': 'Arrival rate',
  'sim.avgInput': 'Avg input tokens',
  'sim.avgOutput': 'Avg output tokens',
  'sim.sharedPrefix': 'Shared prefix tokens',
  'sim.maxBatchedTokens': 'Token budget (max_num_batched_tokens)',
  'sim.maxNumSeqs': 'Max sequences (max_num_seqs)',
  'sim.templates': 'Prefix template count',
  'sim.tp': 'Tensor parallel (TP)',
  'sim.pattern': 'Traffic pattern',
  'sim.pattern.poisson': 'Poisson arrivals',
  'sim.pattern.burst': 'Periodic bursts',
  'sim.hardwareLabel': 'Simulated topology',
  'sim.tryHint':
    'Try turning off Prefix Caching to watch TTFT climb, or switch to Periodic bursts and disable Chunked Prefill to see TPOT spikes.',
  'sim.stat.running': 'Running',
  'sim.stat.waiting': 'Waiting',
  'sim.stat.kvUsed': 'Active KV used',
  'sim.stat.completed': 'Completed',
  'sim.stat.preemptions': 'Preemptions',
  'sim.stat.hitRate': 'Window hit rate',
  'sim.stat.queueWait': 'Avg queue wait',
  'sim.stat.ttftP95': 'TTFT p95',
  'sim.stat.tpotP95': 'TPOT p95',
  'sim.tableTitle': 'Active Request Queue',
  'sim.tableCount': 'Showing {shown} of {total} in-flight requests',
  'sim.col.id': 'Request',
  'sim.col.state': 'State',
  'sim.col.progress': 'Progress',
  'sim.col.prompt': 'Prompt tokens',
  'sim.col.output': 'Output tokens',
  'sim.col.blocks': 'KV blocks',
  'sim.col.cached': 'Prefix hit',
  'sim.col.ttft': 'TTFT',
  'sim.col.elapsed': 'Elapsed',
  'sim.state.waiting': 'Waiting',
  'sim.state.prefill': 'Prefill',
  'sim.state.decode': 'Decode',
  'sim.empty.title': 'No running or queued requests right now',
  'sim.empty.body': 'Press “Step 1s” or “Run simulation” to admit new arrivals into the scheduler and block pool.',

  'preset.chat.name': 'Multi-turn chat',
  'preset.chat.desc': 'Moderate prompt and reply sizes with a shared system prompt, typical assistant traffic.',
  'preset.longdoc.name': 'Shared long document',
  'preset.longdoc.desc': '4K input tokens with a 3K shared document prefix to demonstrate prefix cache reuse.',
  'preset.code.name': 'Code completion burst',
  'preset.code.desc': 'Short prompts, short completions, high arrival rate; sensitive to scheduling overhead.',
  'preset.burst.name': 'Periodic bursts',
  'preset.burst.desc': 'A batch of requests arrives every 8 seconds; watch queue buildup, recovery, and preemption.',
  'preset.kvp.name': 'KV pressure & preemption',
  'preset.kvp.desc': 'Long contexts against tight KV memory to trigger pool exhaustion and recomputation.',

  'planner.title': 'Private Deployment Planner',
  'planner.lede':
    'Compare TP/DP layouts across VRAM headroom, KV pool capacity, sustainable throughput, and GPU counts needed to meet your SLO.',
  'planner.configTitle': 'Model & Hardware',
  'planner.workloadTitle': 'Workload SLO & Efficiency',
  'planner.model': 'Model',
  'planner.gpu': 'GPU',
  'planner.quant': 'Weight quantization',
  'planner.kvPrecision': 'KV cache precision',
  'planner.kv.bf16': 'BF16 / FP16 (2 bytes)',
  'planner.kv.fp8': 'FP8 (1 byte)',
  'planner.kvFp8Warn': 'FP8 KV cache needs engine and silicon support; non-FP8 GPUs may fall back or fail.',
  'planner.repoOverride': 'Model repo ID or local path override',
  'planner.repoOverride.hint':
    'Leave blank for the official HF repo. For INT4, point to an AWQ/GPTQ checkpoint.',
  'planner.servedName': 'Served model name',
  'planner.gpuCount': 'Available GPUs',
  'planner.avgInput': 'Avg input tokens',
  'planner.avgOutput': 'Avg output tokens',
  'planner.sharedPrefix': 'Shared prefix tokens',
  'planner.targetQps': 'Target QPS',
  'planner.sloTtft': 'TTFT SLO (ms)',
  'planner.sloTpot': 'TPOT SLO (ms)',
  'planner.maxModelLen': 'max_model_len',
  'planner.maxNumSeqs': 'max_num_seqs',
  'planner.advSummary': 'Advanced memory & Roofline assumptions',
  'planner.memUtil': 'gpu_memory_utilization',
  'planner.actOverhead': 'Activation & runtime overhead (GiB/GPU)',
  'planner.bwEff': 'Effective memory bandwidth ratio',
  'planner.mfu': 'Compute MFU',
  'planner.calibratedBadge': 'Calibrated from benchmark',
  'planner.enablePrefix': 'Enable Prefix Caching',
  'planner.enableChunked': 'Enable Chunked Prefill',
  'planner.arch.mla': 'MLA: latent KV is typically replicated across TP ranks, but tiny per token.',
  'planner.arch.gqa': 'GQA: KV heads are sharded across TP ranks, moderate KV footprint per token.',
  'planner.arch.mha': 'MHA: every head has full KV, making KV cache grow quickly with context.',
  'planner.gpuNote.exportH20':
    'H20 pairs 96GB and 4.0 TB/s bandwidth with just 148 TFLOPS BF16: strong for decode, compute-bound in prefill.',
  'planner.gpuNote.consumerP2P':
    'GeForce GPUs lack NVLink and P2P may be restricted, so multi-GPU TP is sensitive to PCIe and host memory traffic.',
  'planner.configSource': 'View model config.json provenance on Hugging Face',
  'planner.resultTitle': 'Recommended Deployment',
  'planner.recTopology': 'Recommended topology',
  'planner.recEmpty': 'No runnable TP layout under current constraints',
  'planner.recEmptyHint':
    'Add more GPUs, lower max_model_len, or choose a smaller weight quantization.',
  'planner.replicasDesc': '{replicas} replicas, {total} total {gpu}',
  'planner.stat.minTp': 'Minimum TP to fit VRAM',
  'planner.stat.gpusForQps': 'GPUs for target QPS',
  'planner.stat.poolQps': 'Selected pool sustainable QPS',
  'planner.stat.estTtft': 'Estimated TTFT at target QPS',
  'planner.vramTitle': 'Per-GPU Memory Breakdown',
  'planner.vram.weights': 'Weights',
  'planner.vram.kv': 'KV cache pool',
  'planner.vram.overhead': 'Activation & runtime',
  'planner.vram.headroom': 'Headroom',
  'planner.vram.caption':
    'Budgeted at gpu_memory_utilization = {u}. The KV pool of one replica holds about {tokens} tokens of context.',
  'planner.verifyInSim': 'Verify selected plan in simulator',
  'planner.selectedForCmd': 'TP={tp} selected for launch commands and simulator verification.',
  'planner.tableTitle': 'TP / DP Candidates',
  'planner.tableHint':
    'Click a TP button in the first column to select a layout. Ranking favors meeting target QPS and SLO, then per-GPU efficiency.',
  'planner.col.tp': 'TP',
  'planner.col.replicas': 'Replicas',
  'planner.col.wGpu': 'Weights/GPU',
  'planner.col.kvTokens': 'KV pool tokens',
  'planner.col.conc': 'Steady batch',
  'planner.col.tpot': 'TPOT (loaded)',
  'planner.col.ttft': 'Est. TTFT',
  'planner.col.qps': 'Pool max QPS',
  'planner.col.needGpus': 'GPUs needed',
  'planner.col.status': 'Assessment',
  'planner.badge.recommended': 'Recommended',
  'planner.badge.sloPass': 'Meets SLO',
  'planner.badge.targetMet': 'Throughput met',
  'planner.badge.sloMiss': 'Misses SLO',
  'planner.badge.noFit': 'Out of memory',
  'planner.warnTitle': 'Warnings for selected topology',
  'planner.noWarnings': 'No architectural or memory warnings for this layout.',
  'planner.cmdTitle': 'Launch Commands',
  'planner.cmd.int4Note':
    'INT4 (AWQ) selected: the model path in launch commands must point to an AWQ checkpoint, not raw BF16 weights.',
  'planner.cmd.nativeFp8Note':
    'Model weights are natively FP8, so launch flags omit an extra --quantization override.',
  'planner.kvTokensUnit': 'tokens',
  'planner.cardsUnit': 'GPUs',

  'bench.title': 'Benchmark & Calibration',
  'bench.lede':
    'Benchmark any OpenAI-compatible server with a zero-dependency Python CLI, import the JSON report, and calibrate bandwidth and compute efficiency.',
  'bench.cliTitle': 'Step 1: Run Benchmark Against Server',
  'bench.cliLede':
    'Pure Python standard library. Measures streaming TTFT, ITL, and TPOT percentiles and writes JSON plus a self-contained HTML report.',
  'bench.url': 'OpenAI-compatible Base URL',
  'bench.modelName': 'Served model name (--model)',
  'bench.concurrency': 'Concurrency levels (comma-separated)',
  'bench.requests': 'Requests per level',
  'bench.inputTokens': 'Input tokens',
  'bench.outputTokens': 'Output tokens',
  'bench.prefixTokens': 'Shared prefix tokens',
  'bench.hwNote': 'Hardware note (saved in report)',
  'bench.mode.local': 'Run from repo (no install)',
  'bench.mode.installed': 'Installed kvlens-bench',
  'bench.outNote': 'When finished, kvlens-results.json is written in the working directory. Import it alongside.',
  'bench.importTitle': 'Step 2: Import Report & Match Topology',
  'bench.fileLabel': 'Choose kvlens-results.json',
  'bench.fileDropHint': 'Or drop the JSON file anywhere on this panel',
  'bench.loadSample': 'Load synthetic sample',
  'bench.sampleNote':
    'No spare GPU right now? The built-in sample models Qwen2.5-32B FP8 on 2x L40S (TP=2, FP8 KV) and automatically aligns the target hardware so you can try calibration.',
  'bench.sampleApplied':
    'Synthetic sample loaded and matched to Qwen2.5-32B, L40S, FP8 weights, TP=2.',
  'bench.parseErrorPrefix': 'Could not parse report: ',
  'bench.syntheticBadge': 'Synthetic sample (not real measurements)',
  'bench.realBadge': 'Measured report',
  'bench.meta.model': 'Report model',
  'bench.meta.endpoint': 'Endpoint',
  'bench.meta.hwNote': 'Hardware note',
  'bench.meta.shape': 'Workload shape',
  'bench.meta.shapeValue':
    '{i} in / {o} out tokens, prefix {p}, {r} requests per level',
  'bench.tpLabel': 'Server TP size',
  'bench.targetSummary': 'Comparison target hardware',
  'bench.calTitle': 'Measured vs. Roofline Prediction',
  'bench.legend.measured': 'Measured p50',
  'bench.legend.predicted': 'Predicted p50',
  'bench.mode.before': 'Before calibration',
  'bench.mode.after': 'After calibration',
  'bench.chart.tpot': 'TPOT p50 across concurrency (ms)',
  'bench.chart.ttft': 'TTFT p50 across concurrency (ms)',
  'bench.applyCal': 'Save calibration profile',
  'bench.calApplied': 'Saved topology calibration profile',
  'bench.calBwLabel': 'Memory bandwidth efficiency',
  'bench.calMfuLabel': 'Compute MFU',
  'bench.applyHint':
    'Saved as a profile bound to model, GPU, quant, KV precision, and TP fingerprint. Planner and simulator apply it only on fingerprint match. MFU calibration uses first-token TTFT so reasoning time does not distort compute estimates.',
  'bench.appliedNote':
    'Calibration profile saved for its fingerprint. It activates automatically when hardware and TP match. Open the planner to inspect matching layouts.',
  'bench.goPlanner': 'Open capacity planner',
  'bench.resetCal': 'Reset to default efficiency',
  'bench.tableTitle': 'Measured Levels',
  'bench.col.conc': 'Concurrency',
  'bench.col.req': 'Requests',
  'bench.col.err': 'Errors',
  'bench.col.rps': 'RPS',
  'bench.col.tps': 'Output tokens/s',
  'bench.col.ttft50': 'TTFT p50 (ms)',
  'bench.col.ttft95': 'TTFT p95 (ms)',
  'bench.col.tpot50': 'TPOT p50 (ms)',
  'bench.col.tpot95': 'TPOT p95 (ms)',
  'bench.errorsTitle': 'Top error messages',
  'bench.reading': 'Reading and parsing report…',
  'bench.reportEmptyTitle': 'No benchmark report loaded yet',
  'bench.reportEmptyBody':
    'Run the terminal command on the left to generate kvlens-results.json and drop it in, or load the synthetic sample to try calibration end to end.',
  'bench.tpotBias': 'Median TPOT prediction bias (current fit)',
  'bench.ttftBias': 'Median TTFT prediction bias (current fit)',

  'common.shareLink': 'Share link',
  'sim.calibratedChip': 'Calibration profile active for this TP',
  'planner.gpuNote.hccs':
    'Ascend 910B2 uses HCCS full-mesh links (56 GB/s bidirectional per peer, 392 GB/s aggregate across 7 links) without native FP8. 376 TFLOPS is the vendor FP16/BF16 headline (~354 TFLOPS pure Cube matrix peak).',
  'planner.gpuNote.ifLink':
    'MI300X uses Infinity Fabric links (128 GB/s bidirectional per peer, 896 GB/s aggregate across 7 links) rather than an NVSwitch crossbar.',
  'planner.gpuSpecSource': 'View GPU specification source',
  'planner.calibratedScope': 'Auto-applied only on matching fingerprint: {fp}',
  'planner.otherProfileHint':
    'Calibration profiles exist for other TP layouts of this model (TP={tps}); current TP={tp} does not inherit them. Switch TP or calibrate at this TP.',
  'planner.manualSlidersHint':
    'Sliders edit baseline defaults. When a calibration profile matches the fingerprint, its bandwidth and MFU take precedence. Reset removes the profile for the selected TP.',
  'custom.modelImportToggle': 'Custom model: paste config.json or fetch from HF',
  'custom.gpuImportToggle': 'Custom GPU: enter memory, bandwidth, and compute specs',
  'custom.sourceRepo': 'Fetch from HF',
  'custom.sourceJson': 'Paste config.json',
  'custom.hfRepoLabel': 'Hugging Face repo ID or URL',
  'custom.hfRepoHint': 'Example: Qwen/Qwen3-8B or https://huggingface.co/Qwen/Qwen3-8B',
  'custom.fetchBtn': 'Fetch and add model',
  'custom.fetching': 'Fetching...',
  'custom.jsonLabel': 'config.json content',
  'custom.jsonHint':
    'Auto-detects GQA / MHA / MLA, MoE experts, and parameter estimates. Unwraps multimodal text_config. Hybrid linear attention is not supported yet.',
  'custom.optLabel': 'Display name (optional)',
  'custom.addJsonBtn': 'Parse and add model',
  'custom.modelAdded': 'Added custom model {label} and selected it.',
  'custom.gpuAdded': 'Added custom GPU {label} and selected it.',
  'custom.gpuLabel': 'GPU label',
  'custom.gpuVendor': 'Vendor',
  'custom.memGB': 'Memory (GB)',
  'custom.bwGBs': 'Memory bandwidth (GB/s)',
  'custom.bf16Tflops': 'BF16 compute (TFLOPS)',
  'custom.interGBs': 'Interconnect link bandwidth (GB/s)',
  'custom.maxPerNode': 'Max GPUs per node',
  'custom.supportsFp8': 'Supports native FP8 tensor cores',
  'custom.nvlink': 'NVLink-class low-latency fabric',
  'custom.addGpuBtn': 'Add and select GPU',
  'custom.customBadge': 'Custom',

  'bench.loadModeLabel': 'Load mode',
  'bench.loadMode.closed': 'Closed-loop',
  'bench.loadMode.open': 'Open-loop QPS',
  'bench.qpsLevels': 'Offered QPS levels (comma-separated)',
  'bench.qpsHint':
    'Open-loop mode dispatches requests at Poisson intervals without waiting for completions, exposing overload queueing. Mutually exclusive with --concurrency.',
  'bench.examplesLabel': 'Example report library (hardware topologies)',
  'bench.examplesPlaceholder': 'Choose a sample report to load...',
  'bench.examplesHint':
    'Stored in examples/reports/ in the repo. All are explicitly labeled synthetic physics-model data, not real GPU measurements.',
  'bench.exampleApplied':
    'Example loaded with its matching hardware topology. Synthetic physics-model data, not real GPU measurements.',
  'bench.example.l40s-qwen25-32b-closed': 'Qwen2.5-32B FP8 on 2x L40S (TP=2, closed-loop)',
  'bench.example.h100-qwen3-32b-closed': 'Qwen3-32B FP8 on 2x H100 (TP=2, closed-loop)',
  'bench.example.b200-deepseek-r1-closed': 'DeepSeek-R1 MLA FP8 on 8x B200 (TP=8, closed-loop)',
  'bench.example.mi300x-qwen3-30b-openloop': 'Qwen3-30B-A3B MoE on 2x MI300X (TP=2, open-loop QPS)',
  'bench.modeBadge.open': 'Open-loop',
  'bench.modeBadge.closed': 'Closed-loop',
  'bench.ttftMetricLabel': 'TTFT metric',
  'bench.ttftMetric.first': 'First token (incl. reasoning)',
  'bench.ttftMetric.answer': 'First answer token',
  'bench.chart.ttftFirst': 'First-token TTFT p50 (ms)',
  'bench.chart.ttftAnswer': 'Answer TTFT p50 (ms)',
  'bench.chart.tpotOpen': 'TPOT p50 vs offered QPS (ms)',
  'bench.axisOpenNote':
    'X-axis is offered Poisson arrival QPS. The table shows achieved RPS and peak in-flight requests alongside it.',
  'bench.axisClosedNote':
    'X-axis is closed-loop concurrency. Refilling completions immediately can hide overload queueing; cross-check with open-loop --qps.',
  'bench.col.loadQps': 'Offered QPS',
  'bench.col.inflight': 'Peak in-flight',
  'bench.col.ttftFirst50': 'First TTFT p50',
  'bench.col.ttftAnswer50': 'Answer TTFT p50',
  'bench.col.reasonMean': 'Reason tok mean',
  'bench.profileFpLabel': 'Bound fingerprint',
  'bench.calibratedExisting': 'A calibration profile already exists for this target fingerprint',
};

const DICTS: Record<Lang, Dict> = { zh, en };

interface I18nValue {
  lang: Lang;
  setLang: (lang: Lang) => void;
  t: (key: string, params?: Record<string, string | number>) => string;
}

const I18nContext = createContext<I18nValue | null>(null);

const STORAGE_KEY = 'kvlens.lang';

function initialLang(): Lang {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'zh' || saved === 'en') return saved;
  } catch {
    // Ignore storage restrictions.
  }
  return typeof navigator !== 'undefined' && navigator.language.toLowerCase().startsWith('zh')
    ? 'zh'
    : 'en';
}

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(initialLang);

  const setLang = (next: Lang) => {
    setLangState(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage restrictions.
    }
  };

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    document.title =
      lang === 'zh'
        ? 'KVLens: LLM 推理实验室与私有化选型计算器'
        : 'KVLens: LLM Inference Simulator & Deployment Planner';
  }, [lang]);

  const value = useMemo<I18nValue>(() => {
    const dict = DICTS[lang];
    return {
      lang,
      setLang,
      t: (key, params) => {
        const template = dict[key] ?? en[key] ?? key;
        if (!params) return template;
        return template.replace(/\{(\w+)\}/g, (_, name: string) =>
          params[name] !== undefined ? String(params[name]) : `{${name}}`,
        );
      },
    };
  }, [lang]);

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nValue {
  const ctx = useContext(I18nContext);
  if (!ctx) throw new Error('useI18n must be used within I18nProvider');
  return ctx;
}
