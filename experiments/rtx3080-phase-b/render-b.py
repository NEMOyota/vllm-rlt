"""Render review evidence from the final-commit raw observations."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import json, math
def read(name):
    p=Path(name)
    return json.loads(p.read_text()) if p.exists() else {}
def jsonls(name):
    p=Path(name)
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
def f(v,d=1):return '—' if v is None else f'{v:,.{d}f}'
def table(head,rows):
    pipe=lambda a:'| '+' | '.join(str(v) for v in a)+' |'
    return [pipe(head),pipe(['---']*len(head)),*[pipe(v) for v in rows]]
def write(name,ls):Path(name).write_text('\n'.join(ls)+'\n')
db=read('GRAPH-COST-DATABASE.json'); perf=db['serving_rounds']; hist=db['width_histogram']; costs=db['stage_measurements']; ranks=db['rank_checks']
res=db['resources']; correct=read('correctness-index.json'); states=read('states.json'); logits=read('native-logits.json'); fails=read('failures-index.json')
groups=defaultdict(list)
for x in perf:
    if x['round']>=0:groups[x['tp'],x['suite'],x['case'],x['concurrency'],x['mode']].append(x)
def value(key,metric='tok_s'):
    xs=[v[metric] for v in groups.get(key,[]) if v[metric] is not None]
    return median(xs) if len(xs)>=3 else None
def ratio(x,y):return 100*(x/y-1) if x is not None and y else None
def pct(x):return '—' if x is None else f'{x:+.1f}%'
modes='ABCD'
p=['# 3080 服务性能','', 'A 为稀疏捕获、关闭 TP padding，B 为稠密精确捕获，C 为稀疏捕获、开启 TP padding，D 为原生 vLLM。A/C 在相同 sparse 实例交替运行。B/D 使用各自独立实例。主对照固定每卡 90% 显存预算；fixed-all 对照指定相同块数并关闭弹性 KV。same-kv 在同一个已捕获稠密图的实例上改变可派发的宽度，隔离调度效果。该组的显存成本仍属于稠密实例。','', '下表为三轮服务窗口输出 token/s 的中位数。横线表示未取得三轮结果。相对增幅均以右侧命名的对照为分母。']
idx=sorted({k[:4] for k in groups})
for suite in ('budget','fixed-all','fixed-pair01','same-kv'):
    p+=['','## '+{'budget':'相同总显存预算','fixed-all':'指定 KV 块数','same-kv':'同实例、相同 KV 池','fixed-pair01':'GPU 0/1 上提前启动的独立固定容量对照'}[suite],'']
    rows=[]
    for tp,s,case,c in idx:
        if s!=suite:continue
        a,b,cc,d=[value((tp,s,case,c,m)) for m in modes]
        rows.append([tp,case,c,*[f(x) for x in (a,b,cc,d)],pct(ratio(cc,a)),pct(ratio(cc,b)),pct(ratio(cc,d))])
    p+=table(['TP','请求分布','并发','A','B','C','D','C 对 A','C 对 B','C 对 D'],rows)
p+=['','## 冷启动与 KV','','冷启动从启动容器到 HTTP 健康检查成功，包括加载、JIT、捕获和轮询误差。每实例一次，捕获列为各 rank 中最慢的 GPU 同步完毕耗时。Graph GiB 来自引擎日志，代表每卡尺度；固定 KV 的引擎若跳过估算，该项留空。原生图与插件 per-op 图粒度不同。','']
rows=[]
for r in res:
    vals=r['capture_s_per_rank']
    rows.append([r['arm'],r['graph_count'] if r['graph_count'] is not None else r['full_native_count'],f(max(vals) if vals else r['capture_s_native_log']),f(r['cold_start_s'],0),f(r['graph_gib_per_rank'],2),f(r.get('kv_blocks'),0),f(r['kv_tokens'],0)])
p+=table(['实例','已捕获图','捕获 s','冷启动 s','Graph GiB','实际 KV blocks','实际 KV tokens'],rows)
p+=['','GPU 0/1 的额外固定容量复测与 GPU 2/3 的后续实验有墙钟重叠。逐轮记录含 clock_samples 和 both_pairs_active_samples，容器、GPU 利用率和物理核心分配见 pair-overlap.csv、pair-cpu-assignment.jsonl。不同卡对独立成表。','']
p+=['','## 时延、波动与负载','','performance-rounds.csv 中每行保留一次窗口的吞吐、TTFT/TPOT/ITL P50、P95、请求数和持续时间。P95 在每轮内按请求或相邻输出 token 计算。下面报告三轮窗口 P95 的中位数；全套 P50/P95 和每轮吞吐均可在 CSV 查询。SSE 聚合多个 token 时共享时间戳。','']
rows=[]
for key in sorted(groups):
    tp,s,case,c,m=key
    if s!='budget' or case!='azure' or c not in (32,64):continue
    rows.append([tp,c,m,', '.join(f(x['tok_s']) for x in sorted(groups[key],key=lambda e:e['round'])),*[f(value(key,k+'_p95_ms')) for k in ('ttft','tpot','itl')]])
p+=table(['TP','并发','模式','三轮 tok/s','TTFT P95 ms','TPOT P95 ms','ITL P95 ms'],rows)
p+=['','mixed 为历史混合长度样本，dynamic 为可复现的短输入与不同完成时刻组合。azure 使用微软公开的对话推理 trace，保留所选记录的输入/输出长度和相对到达时间，将各窗口到达跨度压到一秒，以合成 token ID 向模型提交。筛选范围为输入最多 1024、输出 2–96，结论适用于该子集。C128 另以短输入检验可服务能力。正式窗口没有开启算子 Profiler 或 CUDA event 细分。额外的真实宽度、路径频率和通信测量来自单独诊断窗口。']
p+=['','## Phase B 安全检查的开销','','两种测量各有用途。dispatch-cost.json 在独立 CPU 工作区内交错调用两个版本的真实宽度派发函数，每组包含五个算子，每个宽度八对样本。这部分仅测 Python 派发。另从快照源码重新构建 Phase A，使用相同模型、后端、固定块数和稀疏加 padding 请求流，比较整个服务路径，两次启动和服务波动也计入观测差别。','']
refs=defaultdict(list)
for x in read('phase-a-reference-rounds.json'):
    if x['round']>=0:refs[x['tp'],x.get('candidate_suite','fixed-all'),x['case'],x['concurrency']].append(x['tok_s'])
p+=table(['TP','同卡对照','请求','并发','Phase A tok/s','Phase B tok/s','变动'],[[tp,suite,case,c,f(median(xs)),f(bv),pct(ratio(bv,median(xs)))] for (tp,suite,case,c),xs in sorted(refs.items()) if len(xs)>=3 and (bv:=value((tp,suite,case,c,'C'))) is not None])
micro=read('dispatch-cost.json')
if micro:
    p+=['',*table(['TP','live','Phase A 五阶段 μs','Phase B 五阶段 μs','配对差 μs'],[[v['tp'],v['width'],f(median(v['a']),2),f(median(v['b']),2),f(v['delta_us'],2)] for v in micro])]
write('PERFORMANCE.md',p)
co=['# 正确性、状态隔离与运行稳定性','', 'commit '+db['commit']+'。以下每项来自此次执行。固定完整 token history 并匹配物理宽度的逐值比较能定位状态污染；改变物理宽度时，BF16 GEMM 的归约顺序可能改变。生成字符串相同不足以断言全部内部状态相同。','','## 固定 history 与物理对照','']
rows=[]
for key,ev in states.items():
    for typ in ('Exact','Physical'):
        if typ not in ev:continue
        v=ev[typ]; cats=v['categories']; n=sum(x['n'] for x in cats.values())
        rows.append([key,typ,n,sum(x['same'] for x in cats.values()),f(max((x['max_abs'] for x in cats.values()),default=0),5),len(v['shape_mismatch']),len(v['missing'])])
co+=table(['rank','Padded 对照','非空张量','逐值相同','最大绝对差','形状不符','缺键'],rows)
co+=['','覆盖可观测的 attention KV、short conv、stack、AttnRes bank、输入以及采样前 logits。空张量独立计数。每个数据点对应一个 rank、一个选定真实行和特定深度/位置。物理对照在相同 batch 宽度保留所有真实请求。页 canary 只覆盖所选未引用位置。','']
co+=table(['rank','dummy geometry 数','异常','页 canary 数','内容变化','探针错误'],[[k,v['isolation']['stages'],len(v['isolation']['bad']),v['isolation']['canaries'],len(v['isolation']['changed']),len(v['isolation']['errors'])] for k,v in states.items()])
co+=['','### 采样前 logits','']
co+=table(['TP','两端','张量数','逐值相同','top-1 相同','最大有限绝对差'],[[k,pair,len(v),sum(x['exact'] for x in v),sum(x['top1_equal'] for x in v),f(max((x['max_abs'] for x in v),default=None),5)] for k,w in logits.items() for pair,v in w.get('logits',{}).items()])
co+=['','## 随机采样、取消与补充','','三种种子，live=3/5/7，物理宽度 4/8，temperature=0.85、top-k=16，每条真实行生成 12 个 token。重复结果与同物理宽度分别对照。','']
rows=[]
for name,r in correct.items():
    v=r['repeat'];q=r['physical']
    if not v['seqs']:continue
    cancel=r.get('cancel',{});replacement=r.get('replacement',{})
    rows.append([name,f"{v['equal_seq']}/{v['seqs']}",f"{q['equal_seq']}/{q['seqs']}",r['seed_changes'],str(cancel.get('equal','—'))+'/'+str(cancel.get('total','—')),str(replacement.get('equal','—'))+'/'+str(replacement.get('total','—')),replacement.get('new_completed','—')])
co+=table(['实例','同种子重复','匹配物理宽度','换种子后发生改变的宽度数','取消后重放','仍在运行的请求保持一致','新补充完成'],rows)
co+=['','## 抢占、KV 压力、槽位和页复用','']
for name,r in correct.items():
    if (cc:=r.get('matched_cancel')):
        for case,x in cc.items():
            co.append(f"- {name} {case}，同一调度边界下比较实际断开流与自然完成，gate 中存活请求输出计数 {x['gate_before']}、完整阶段布局一致={x['same_geometry']}，存活请求 {x['survivors_equal']}/{x['survivors']} 序列相同，新请求相同={x['new_equal']}。")
    if (rng:=r.get('rng_state')):
        co.append(f"- {name} 在真实 sampler 调用处记录实际 slot 对应的 seed 和 logits 位置。真实行序列 {rng['equal']}/{rng['row_histories']} 在缩批与物理对照间一致，{rng['expected']}/{rng['row_histories']} 与提交的 seed+位置序列一致。异常几何记录数 {sum(len(h['bad']) for h in rng['geometry'].values())}。")
    for pr in r.get('forced_preemption',[]):
        co.append(f"- {name}，{pr['mode']}，temperature={pr['temp']}，强制抢占日志记录 {len(pr['victims'])} 个事件，恢复后 {pr['equal']}/{pr['seqs']} 条与未中断的完整 token 序列相同。")
    if (z:=r.get('soak')):
        own=r.get('pressure_reuse',{});co.append(f"- {name} 连续采样 {f(z['sample_duration_s'])} 秒，{z['requests']} 条请求、{z['tokens']} 个输出 token。KV 峰值 {100*z['peak_kv']:.1f}%，中位数 {100*z['kv_p50']:.1f}%，超过 90% 的采样点 {z['above90']}。调度器记录 {z['actual_preemptions']} 次该负载的真实抢占。复用观测 {json.dumps(own,ensure_ascii=False)}。")
    if (z:=r.get('slot_evidence')):
        co.append(f"- {name} 跟踪到 {z['slots_reassigned']}/{z['slots']} 个槽位分配给不同 owner，单槽最多 {z['max_slot_owners']} 个 owner，dummy 尾、真实行或采样索引异常 {len(z['bad'])} 次。")
co+=['','## 路径与各 rank 的判定','']
for arm in sorted(set(x['arm'] for x in ranks)):
    sel=[x for x in ranks if x['arm']==arm];bad=[x['label'] for x in sel if not x['identical']]
    co.append(f"- {arm} 的 {len(sel)-len(bad)}/{len(sel)} 份多 rank 轨迹在算子、深度、live/physical、路径、请求顺序和位置上相同。异常标签 {bad}。")
co+=['','短循环的原始证据为 scope2-rank*.json，完整三循环的正对照为 scope3-rank*.json。transitions-r*.json 包含受控宽度 3、17、3 在上界 16 下的逐阶段记录。启动库存分歧与运行时单 rank 绑定失败使用单独 Gloo 和 mock graph 测试。','', '运行错误和未通过的检查见 failures-index.json。各测试的实际对照数量、逐张量偏差和 canary 变化可在 correctness-index.json、states.json 和 native-logits.json 查阅。']
co+=['','## 受控抢占后的固定自然历史','','从未抢占请求保存完整的 96 个输出 token，随后在记录自然 sampler 决定后逐步强制回同一历史。early 在第一个输出后退出占位请求，matched 保留第四个真实请求直到第七个输出，使第五码抢占时的重算保持四个真实请求，physical 始终保留第四个请求。plain 为关闭 padding 的三行参考。表内还核对了重算的 prefill op/深度、请求顺序及跨度。状态切片采样 rank 0 上一条真实行，完整 logits 针对三条真实行的选定位置。','']
cases=read('matched-history-index.json')
co+=table(['TP','左','右','相同 seed/位置','自然采样相同','top-1 相同','选定 logits 逐值相同','选定内部状态逐值相同','prefill 布局一致'],[[x['tp'],x['left'],x['right'],f"{x['seed_matches']}/{x['total']}",f"{x['chosen_matches']}/{x['total']}",f"{x['top1_matches']}/{x['total']}",f"{x['logits'].get('equal',0)}/{x['logits'].get('count',0)}",f"{x['states'].get('equal',0)}/{x['states'].get('count',0)}",x['prefill_geometry_same']] for x in cases])
write('CORRECTNESS.md',co)
gc=['# 按宽度与深度记录的 Graph 成本','', 'GRAPH-COST-DATABASE.json 和相邻 CSV 均由最终提交的原始记录生成。所有时间单位为毫秒。collective_input_bytes 是单 rank 的调用输入字节数；链路带宽、算法、分片和交换次数决定实际链路流量。不同 rank 的 CUDA event 时间可能重叠，不能简单相加为墙钟时间。','','## 桶对照','', '下表固定同一个实际宽度、上下文标称长度和 TP 度，保留目标 live 宽度确实出现的 decode 步。每个值取 rank 0 上各 op/depth 的 stage 中位数再求和，代表一轮完整 decode 的五阶段成本估计。通信列汇总相同阶段内的 measured collective intervals。两列均来自专门插桩实例。准备耗时按 host 记录，和设备时间可能重叠。','']
summ=defaultdict(lambda:defaultdict(list))
for x in costs:
    if x['rank']==0 and x['at_target'] and not x.get('superseded'):
        summ[(x['tp'],x['prompt_context'],x['live'],x['requested_bucket'],x['mode'])][x['op'],x['depth']].append(x)
def stage_sum(ops,field):
    if len(ops)!=5:return None
    sums=[]
    for xs in ops.values():
        ms=[x[field] for x in xs if x[field] is not None]
        if not ms:return None
        sums.append(median(ms))
    return sum(sums)
gc+=table(['TP','context','live','目标物理宽','方式','五阶段 ms','通信 ms','collective 次数','输入 KiB/rank','阶段样本'],[[tp,ctx,w,(b or w),m,f(stage_sum(ops,'step_ms'),3),f(stage_sum(ops,'collective_ms'),3),f(stage_sum(ops,'collective_count'),0),f(n/1024,1) if (n:=stage_sum(ops,'collective_input_bytes')) is not None else '—',sum(map(len,ops.values()))] for (tp,ctx,w,b,m),ops in sorted(summ.items())])
gc+=['','## 真实到达窗口中的宽度分布','','按各阶段观察，而非按客户端同时连接数计数。均选未经 Profiler 的服务窗口以外的同形负载测量路径。填充开销按累计物理行数除以累计真实行数减一。原生 vLLM 的路径命名遵循其执行描述符。','']
agg=defaultdict(list)
for x in hist:
    if x['label'].endswith('-azure'):agg[x['arm'],x['label']].append(x)
rows=[]
for (arm,label),xs in sorted(agg.items()):
    paths=Counter();width=Counter();l=m=0
    for x in xs:
        n=x['stages'];paths[x['path']]+=n;width[x['live']]+=n;l+=x['live']*n;m+=x['physical']*n
    rows.append([arm,label,str(dict(paths)),f((m/l-1)*100)+'%',', '.join(f'{w} ({n})' for w,n in width.most_common(5))])
gc+=table(['实例','轨迹','各路径阶段数','额外物理行','最常见 live 宽度（阶段数）'],rows)
gc+=['','capture-cost.csv 记录每次实际捕获的 collective 几何和输入数据量。stage-cost.csv 保留第几个 rank、目标桶、实际宽度、执行路径、操作及 core depth、prompt 长度和实际 token 位置。other_stream_ms 为阶段耗时减 collective intervals，包含 kernel、launch 间隙和未单独观测的 staging。prepare_host_ms 包含 CPU 准备和 enqueue，不能和设备差值相加作为纯算力成本。空值表示无测量。性能窗口的时延与吞吐来自另一个无插桩实例。','', '诊断阶段以同步事件读取已捕获图中的 collective intervals，会影响执行重叠。建议后续分桶研究同时拟合这些局部成本和独立的服务指标，用实际宽度分布做验证。当前补丁只用已捕获的下一个合格宽度。']
gc+=['','## 原生 vLLM 通信','','以下为原生 vLLM 单独的 CUPTI 诊断窗口，共五次模型 forward。按 kernel 名称识别 NCCL、自定义 all-reduce 和 all-gather。重叠时长按 kernel 各自计入。各 rank 的图级调用输入字节见 capture-cost.csv。这一单位与插件的 per-op 外部 event 不同。','']
gc+=table(['实例','TP','目标宽','rank','GPU kernel 总数','通信 kernel 数','通信合计 ms'],[[x['arm'],x['tp'],x['nominal_width'],x['rank'],x['total_kernels'],x['collective_kernels'],f(x['summed_collective_ms'],3)] for x in db.get('native_kernel_windows',[])])
write('GRAPH-COST.md',gc)
report=['# TP-safe CUDA Graph Padding Phase B','', '候选提交为 '+db['commit']+'，基于 Phase A 快照 eb2cd19d4ea85963855a2e9c5f3aa6c120343242。评测设备为 nemo-server 上的四张 RTX 3080 20 GB。TP2 和 TP4 分别表示一个实例用两张或四张卡。原生对照为同一套卡、同一 TP 度、同一 checkpoint 和 vLLM 版本。','','## 当前结论','', '保持显式 opt-in。已定义多 rank 选择条件和本地绑定错误的 fail-stop 路径。只有通过检测的 Mini 三循环模型和已测试的后端、单机 MP 纯 TP2/TP4 才尝试扩宽。尚待在 Hopper 上验证后端/collective，并评估异常时服务重启的要求；当前压力测试时长和模型覆盖均有边界。','']
for tp in (2,4):
    rows=[]
    for c in (8,16,32,64):
        get=lambda m:value((tp,'budget','azure',c,m))
        if get('C') is None:continue
        rows.append(f"C{c} 的 C 对 A {pct(ratio(get('C'),get('A')))}、对 B {pct(ratio(get('C'),get('B')))}、对 D {pct(ratio(get('C'),get('D')))}")
    if rows:report.append(f"- TP{tp} 公开 Azure 子集，三轮吞吐中位数。"+'；'.join(rows)+'。')
phys=[v for x in states.values() for v in x.get('Physical',{}).get('categories',{}).values()]
isols=[x['isolation'] for x in states.values()]
report+=['',f"固定 history、匹配物理宽度时，{sum(v['same'] for v in phys)}/{sum(v['n'] for v in phys)} 份非空真实行张量逐值一致。选定未引用页的 canary 共比较 {sum(v['canaries'] for v in isols)} 次，观察到 {sum(len(v['changed']) for v in isols)} 次变化。"]
for tp in (2,4):
    nk=logits.get(str(tp),{}).get('logits',{}).get('Padded vs DPadded',[])
    if nk:report.append(f"- TP{tp} 同物理宽度下与原生比较的采样前 logits，{sum(r['exact'] for r in nk)}/{len(nk)} 份逐值相同。")
    zz=correct.get(f't{tp}pressure-repeat',correct.get(f't{tp}pressure',{})).get('soak',{})
    if zz:report.append(f"- TP{tp} KV 压力连续 {zz['sample_duration_s']:.0f} 秒，完成 {zz['requests']} 条请求，峰值使用率 {zz['peak_kv']:.1%}。")
report+=['','## 已知独立问题与送审条件','','在该基线的活跃请求上，HTTP keep + clear_cache 的暂停确认曾超时。复现和维护记录见 REVIEW.md。抢占恢复验收使用有已提交输出、可安全重算的真实请求，并记录调度器实际释放和恢复的证据。默认启用还受模型/后端覆盖、服务恢复语义和测量时长限制。H100 尚待实机验证。作者已在本次对话明确答复“看完 Phase B 报告再定”。上游 PR 的必要性由作者审阅报告后决定，当前没有上游 PR。']
report+=['','## 抢占和性能边界','']
for tp in (2,4):
    vv=correct.get(f't{tp}forced',{}).get('forced_preemption',[])
    for v in vv:
        report.append(f"- TP{tp} 策略 {v['mode']}、temperature={v['temp']}，恢复后与不中断参考相同 {v['equal']}/{v['seqs']} 条，首次不同的输出下标（从 0 开始）{v['first_different']}。实际抢占事件 {len(v['victims'])} 次。")
    vals=[value((tp,s,'azure',64,m)) for s in ('budget','fixed-all') for m in ('C','D')]
    if all(vals):
        report.append(f"- TP{tp} 公开轨迹 C64，显存预算对照中 C/D={100*vals[0]/vals[1]:.1f}%，固定实际 KV 池时 C/D={100*vals[2]/vals[3]:.1f}%。该比例依赖服务负载和容量。")
m=correct.get('t4cancel-control',{}).get('matched_cancel',{})
for variant,x in m.items():
    report.append(f"- TP4 {variant} 受控取消，在相同输出计数后用新请求接替，受保护的存活请求 {x['survivors_equal']}/{x['survivors']} 条序列相同，阶段布局相同={x['same_geometry']}。原异步混合取消波次的自由输出与无邻居参考为 2/3。")
for x in read('matched-history-index.json'):
    if x['left'].endswith('-matched-resume') and x['right'].endswith('-physical-resume'):
        report.append(f"- TP{x['tp']} 固定自然历史 {x['left']} 对 {x['right']}，完整 prefill 布局相同={x['prefill_geometry_same']}，采样决策 {x['chosen_matches']}/{x['total']}、选定原始 logits {x['logits'].get('equal')}/{x['logits'].get('count')}、选定层状态 {x['states'].get('equal')}/{x['states'].get('count')} 相同。")
n=sum(len(v) for v in fails.values())
report+=['', '原始请求、启动和引擎日志、每个 rank 的图和状态探针见实验目录。有 '+str(n)+' 条客户端检查出错记录，详见 failures-index.json。错误为空不足以证明语义比较通过，应同时核对 CORRECTNESS.md 的一致数。','', '独立材料包括 REVIEW.md、CORRECTNESS.md、PERFORMANCE.md、GRAPH-COST.md、GRAPH-COST-DATABASE.json、REPRODUCE.md、H100-PLAN.md、h100-kit.tar.gz、feature.bundle、series.mbox 和单提交 phase-b.patch。']
checks=read('acceptance.json')
if checks:
    report+=['','## 验收清单','',f"{sum(x['ok'] for x in checks)}/{len(checks)} 项通过。严格的无条件自由 token 序列相等检查保留原判定。未通过的项目如下。",'']
    report+=['- '+x['check'] for x in checks if not x['ok']]
report+=['','完整 CPU 测试为 553 passed、200 skipped。最终镜像中另行执行四个相关回归模块，137 passed。独立验证包含两/四个真实 CPU Gloo 进程以及实际 GPU 轨迹。原服务 32769、32777 的恢复生成分别记录在 restored-32769.json 与 restored-32777.json。','', '阅读与复现包为 phase-b-review-kit.tar.gz，完整逐轮记录和原始张量为 phase-b-results.tar.gz。RAW-MANIFEST.tsv 给出原始文件校验值。']
write('REPORT.md',report)
