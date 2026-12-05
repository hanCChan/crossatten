"""Build S59-A reports and a proposed source-only validation protocol from audit evidence."""
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from audit_iq import write_csv

HERE=Path(__file__).resolve().parent
E=HERE/'evidence'
PAPER='https://www.eng.auburn.edu/~szm0001/papers/tifs24.pdf'
PIN='de6b73fa9624899d6a7dd6d60c232e6028da5815'
REPO='https://github.com/gxhen/federatedRFFI/tree/'+PIN


def main():
    audit=json.loads((E/'AUDIT_RESULTS.json').read_text())
    archive=json.loads((E/'ARCHIVE_MANIFEST.json').read_text())
    physical=json.loads((E/'PHYSICAL_SUMMARY.json').read_text())
    countrows=list(csv.DictReader((E/'FILE_LABEL_COVERAGE.csv').open()))
    counts=defaultdict(list)
    for row in countrows: counts[row['file']].append(int(row['packets']))
    def n(file):
        assert len(set(counts[file]))==1
        return counts[file][0]
    settings={
        'PLUTO': [('LoPy4',range(1,6))],
        'B200_mini':[('LoPy4',range(6,11)),('mbed1272',range(1,6))],
        'B200':[('LoPy4',range(11,16)),('mbed1272',range(6,11)),('mbed1261',range(1,6))],
        'B210':[('LoPy4',range(16,21)),('mbed1272',range(11,16)),('mbed1261',range(6,11)),('FiPy',range(1,6))],
        'N210':[('LoPy4',range(21,26)),('Dragino',range(1,6))],
        'RTL':[('LoPy4',range(21,26)),('Dragino',range(1,6))]}
    inventory=defaultdict(set)
    for rx,groups in settings.items():
        for family,indexes in groups:
            for i in indexes: inventory[f'{family}_{i:02d}'].add(rx)
    assert len(inventory)==60
    train={'PLUTO':'client_1_train.h5','B200_mini':'client_2_train.h5','B200':'client_3_train.h5','B210':'client_4_train.h5'}
    test={'PLUTO':'pluto_test.h5','B200_mini':'b200_mini_test.h5','B200':'b200_test.h5','B210':'b210_test.h5','N210':'n210_A_test.h5','RTL':'rtl_test.h5'}
    matrix=[]
    for tx,rxs in sorted(inventory.items()):
        r={'physical_tx_paper_inventory':tx,'inventory_source':'paper Table I; not a hardware serial number'}
        for rx in settings:
            r[rx+'_train_packets']=n('train/'+train[rx]) if rx in rxs and rx in train else 0
            if rx=='N210':
                for location in 'ABCD':r['N210_'+location+'_packets']=n(f'test/n210_{location}_test.h5') if rx in rxs else 0
            else:r[rx+'_test_packets']=n('test/'+test[rx]) if rx in rxs else 0
        matrix.append(r)
    write_csv(HERE/'TX_RX_COVERAGE.csv',matrix)
    simple=[]
    for r in matrix:
        simple.append({'physical_tx':r['physical_tx_paper_inventory'],**{
            rx:(sum(r[f'N210_{loc}_packets'] for loc in 'ABCD') if rx=='N210' else
                r[rx+'_train_packets']+r[rx+'_test_packets']) for rx in settings}})
    write_csv(E/'PHYSICAL_RX_COVERAGE.csv',simple)
    shared=set(inventory)
    for rx in ('N210','RTL'): shared &= {tx for tx,rxs in inventory.items() if rx in rxs}
    assert len(shared)==10
    rows=list(csv.DictReader((E/'PACKET_HASH_LEDGER.csv').open()))
    labelmap={label:i for i,label in enumerate([1,2,3,4,5,21,22,23,24,25])}
    write_csv(E/'SHARED_LABEL_MAP.csv',[{'raw_label':label,'class_index':i,
        'identity_basis':'same raw IDs plus shared TX inventory in Table I; no serial-number crosswalk supplied'} for label,i in labelmap.items()])
    bylabel=defaultdict(list)
    for r in rows:
        if r['file'] in ('test/n210_A_test.h5','test/rtl_test.h5'):
            bylabel[(r['file'],int(r['raw_label']))].append(r)
    proposed=[]
    for (file,label),group in sorted(bylabel.items()):
        assert len(group)==500
        for rank,r in enumerate(group):
            proposed.append({**r,'class_index':labelmap[label],'within_class_row_rank':rank,
                'proposed_global_role':'source_train' if rank<160 else ('source_validation' if rank<200 else 'held_out_test')})
    write_csv(E/'PROPOSED_ROW_ROLES.csv',proposed)
    official=Path('D:/crossatten/.execution-s59/official')
    snapshots=HERE/'sources';snapshots.mkdir(exist_ok=True)
    sourcefiles=[]
    for file in sorted(official.glob('*.py')):
        sourcefiles.append({'file':file.name,'url':f'https://raw.githubusercontent.com/gxhen/federatedRFFI/{PIN}/{file.name}',
            'sha256_lf_normalized_snapshot':hashlib.sha256(file.read_bytes()).hexdigest()})
    for file in ('README.md','utils.py'):
        shutil.copyfile(official/file,snapshots/('official_'+file))
    sources={'accessed_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'dataset_page':'https://ieee-dataport.org/documents/lorafederatedrffidataset',
        'dataset_doi':'10.21227/nkdv-az07','archive_sha256':archive['archive_sha256'],
        'paper_url':PAPER,'paper_doi':'10.1109/TIFS.2024.3469820',
        'paper_pdf_bytes':(official/'paper_partial.pdf').stat().st_size,
        'paper_pdf_sha256':hashlib.sha256((official/'paper_partial.pdf').read_bytes()).hexdigest(),
        'official_repository':REPO,'official_code_files':sourcefiles,
        'official_license':'CC BY-NC-SA 4.0 (official README)',
        'version_note':'Local user-supplied archive; no publisher SHA-256 found. Version fixed by local archive digest and pinned code.',
        'preexisting_baseline':'92f771283b9cc98390a34ee1b1066ca961ac2d09'}
    (E/'SOURCES.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
    filetable='\n'.join(f"| {d['file']} | {d['rows']:,} | {len(d['labels'])} | {n(d['file'])} |" for d in audit['metadata'])
    (HERE/'DATA_AUDIT.md').write_text(f'''# S59-A：Federated LoRa TIFS 2024 数据审计

状态：数据读取及完整性审计完成；可准备带明确条件的 N210↔RTL 双向10类实验。**正式训练未启动，协议草案未授权。**

## 身份与来源

用户提供 `D:/crossatten/tifs_2024_dataset.zip`，{archive['archive_bytes']:,} 字节（{archive['archive_bytes']/2**30:.3f} GiB）。归档 SHA-256：`{archive['archive_sha256']}`。
这是 *Federated Radio Frequency Fingerprint Identification Powered by Unsupervised Contrastive Learning* 对应语料，区别于 S53 TIFS 2022 和 S58 TMC 2024。
来源：[DataPort，DOI 10.21227/nkdv-az07](https://ieee-dataport.org/documents/lorafederatedrffidataset)、[官方代码固定版本]({REPO})、[原论文]({PAPER})。
不能将其称为另一独立采集团队的数据；与既有 Shen 语料是否复用物理板卡，缺少跨论文序列号记录，尚未证明。
官方声明数据和代码采用 CC BY-NC-SA 4.0；本交付包不含原始 IQ 或原论文 PDF。

## 真实覆盖

论文 Table I 给出60个 TX 的分组、6台不同型号 RX；本地文件的逐类数量与其分组规模相符。前4个客户端覆盖互不相同的50台 TX；N210 与 RTL 共享另外10台：LoPy4 21–25、Dragino 1–5。
N210 A/B/C/D 是同一 RX 的4个位置记录，不能计作4台独立接收机。全体6台 RX 的共同 TX 交集为空；只有 N210–RTL 具有10类闭集交集。

| 文件 | 包数 | 标签数 | 每标签包数 |
|---|---:|---:|---:|
{filetable}

合计 {audit['total_packets']:,} 包：官方 train 目录75,000包、test 目录50,000包。每包8192个复数采样，float64 的 I 块后接 Q 块。
`TX_RX_COVERAGE.csv` 按论文设备清单与实际均衡计数生成；`evidence/FILE_LABEL_COVERAGE.csv` 保存不作身份推断的原始标签计数。
不同客户端相同的数值标签不能直接合并成同一个物理 TX。Table I 确定设备组，但 HDF5 未给出序列号或逐标签物理身份交叉表；两台目标 RX 的相同标签及共同设备组为配对依据，仍需保留其来源层级。

## 审计结论与边界

1. 所有13个成员 CRC、长度校验通过；IQ 全量扫描无 NaN/Inf、全零包或完全重复包。与已有44,000包冻结证据比较无完全重复，详见完整性报告。
2. 1024点强周期和约0.125 cycles/sample 频带支持存储端约1 MHz；官方加载器默认抽取2倍，对应4096复点、论文500 kHz，不能再盲目重采样。
3. 该发布物是已截取的前导 IQ，论文描述包括同步与频偏补偿。保存的 CFO 字段不能当成当前 IQ 上应再次消除的残差；不得重复补偿。
4. 可以规划双向跨硬件识别，无法实现附件设想的源 RX／独立开发 RX／测试 RX 三路互斥。草案改用源 RX 验证并明确降低外部验证口径。
5. HDF5 没有事件 ID、时间戳、会话边界或原始连续捕获数据。无完全重复不等于证明不同物理发射事件；不得声称严格事件隔离或接收机硬件因果分离。
6. 没有加载模型、输出目标准确率、启动训练或改动主稿；未读取旧 TMC Confirm 或6台受保护 RX 的 IQ。S58 冻结结果保持原样。

下一步是审阅 `SPLIT_PROTOCOL.md`，完成必要的标签／事件来源说明和外部基线适用性核验，再登记正式训练；当前不扩大模型搜索。
''',encoding='utf-8')
    med='\n'.join(f"| {name} | {v['lag_1024_coherence']['median']:.5f} | {v['lag_512_coherence']['median']:.5f} | {v['occupied_99pct_bandwidth_cycles_per_sample']['median']:.5f} |" for name,v in physical.items())
    (HERE/'IQ_FORMAT_AUDIT.md').write_text(f'''# S59-A：IQ 格式与物理统计

13个 HDF5 均只有 `data`、`label`、`CFO`、`SNR` 四个数据集。根节点及数据集属性为空。
`data` 为 `(N,16384)` float64；其余为 `(1,N)` float64。标签均为整数值。按官方 `utils.py` 的转换，`x=data[:,:8192]+j*data[:,8192:]`。

## 采样条件：文献配置与本地实测分开

[原论文]({PAPER})给出868.1 MHz、BW125 kHz、SF7、500 kHz 的网络处理配置，并使用8个重复上啁啾前导。官方加载器默认每2点取1点。
本地原始记录有8192复点；SF7/BW125 kHz 的符号时长为1.024 ms。观察到1024点重复和约0.125 cycles/sample 的占用带宽，共同支持原文件约1 MHz、抽取后500 kHz的解释。该速率是基于文献、代码、波形的重建，**不是 HDF5 明示元数据**。
因此草案直接保留8192点供内部三结构使用，不先抽取再插值。外部方法的原生4096点处理须明确记录，作为完整方法对比；训练前完成固定预处理实现检查。

下表来自每文件每标签固定前8包（共1,200包），不是随机总体估计；不用于筛包或调增强。周期相干性为归一化复相关绝对值；99%带宽由 Hann 窗全前导功率谱的0.5%–99.5%能量分位点计算，不等同于监管带宽。

| 文件 | lag1024相干性中位数 | lag512相干性中位数 | 99%带宽中位数 cycles/sample |
|---|---:|---:|---:|
{med}

## CFO、SNR、相位与信道

`evidence/PACKET_HASH_LEDGER.csv` 保留所有125,000包的原存 CFO/SNR，`CFO_SNR_BY_FILE_TX.csv` 保存每文件每标签的全量分位数。字段没有单位或估计算法属性；Hz/dB 是文献语境下的解释，不能当作已校准硬件真值。
`PHYSICAL_DIAGNOSTICS.csv` 保存1,200包的 RMS、PAPR、首采样相位、频谱中心、带宽、重复相干性和相邻相位差诊断。首采样相位依赖裁剪起点，不等于独立信道相位；线性均值不用于总结周期相位分布。
新增周期相位速率基于1 MHz假设、1024点间隔，仅在976.5625 Hz模意义下观测，不是无歧义 CFO 估计。
文件未提供独立噪声捕获、信道脉冲响应、定时误差真值或未经补偿的连续 IQ，因此不能仅凭上述诊断恢复真实 SNR、原始信道分布或绝对同步误差。

论文描述 acquisition 已做同步、前导截取及 CFO 补偿；波形的重复相位与大幅存储 CFO 字段并不相同，也支持该字段并非当前剩余频偏。**不得把存储 CFO 再施加一次反向旋转**。源域的 RMS 归一化等未来变换须固定并同用于所有内部控制，不能根据目标分布调参。
''',encoding='utf-8')
    prior=sum(s['rows'] for s in audit['prior_comparison_sources'])
    (HERE/'DATA_INTEGRITY_REPORT.md').write_text(f'''# S59-A：完整性、重复及历史暴露

- ZIP：{archive['archive_bytes']:,}字节，SHA-256 `{archive['archive_sha256']}`。
- 13个 HDF5 解压后合计 {sum(m['bytes'] for m in archive['members']):,}字节；全部成员按 ZIP CRC 完整读出、核对长度、另记 SHA-256，见 `ARCHIVE_MANIFEST.json`。未获取发布方签名哈希，不能将本地校验表述为独立来源认证。
- 全量125,000包检查：有限值125,000包，全零0包；float64 与转换到 float32 后分别有125,000个不同的完整包 SHA-256。无本文件、跨文件或跨标签完全重复。
- 与 S53 的24,000条冻结包哈希及原 TMC 的20,000条获准源／开发缓存比较，共{prior:,}条既有包证据；float32 `[I,Q]` 完整8192点表示的匹配为0。旧缓存读取前核验其冻结文件 SHA，范围白名单写在 `audit_iq.py`，未读取 Confirm 或6台受保护接收机。
- 原文件与前述缓存可能经历不同预处理；没有比较 CFO／相位／时间平移等价的近重复，也没有访问既有语料全量原始 IQ。因此不能宣称所有旧数据或物理事件均不重叠。

## 历史暴露与独立性

旧 S54 阶段只审阅了官方文献／代码／文件名，数据当时缺失。当前 ZIP 首次在本工作流中解压读取。当前阶段已查看全体文件标签、原存 CFO/SNR、IQ 完整性及固定样本物理统计；**这不是从未打开目标原始数据的盲测**。没有计算分类预测或目标准确率，也未利用目标表现选模型／子集。
作为新采集协议的外部验证仍有价值，但采集团队同属 Shen 等，跨论文的板卡复用未知；记录名不是独立物理设备证明。N210 A–D 不是4台 RX。6台 RX 并未共同观测60台 TX。

## 事件隔离

文件没有包事件 ID、时间戳或会话边界。文件 SHA、包 SHA 不同只能排除精确复制，无法排除同次发射被不同 RX 观测，也不能证明源验证为独立会话。未来结果应称为本发布物下的跨接收硬件／记录泛化，不能声称已证明发射事件独立或单独识别接收机硬件因果效应。
若论文必须主张严格事件隔离，需要来自原作者的采集日志或明确书面说明；本轮没有发送邮件或编造这些证明。

## 已保持冻结的对象

S58 与此前所有研究结果、权重、原始 IQ、主稿及图件未被改动。当前代码不导入分类模型，训练次数0、目标预测0。访问证据保留在 `AUDIT_RESULTS.json` 和 `SOURCES.json`。
''',encoding='utf-8')
    (HERE/'SPLIT_PROTOCOL.md').write_text(f'''# S59-B：待审阅的双向10类协议草案

**DRAFT / NOT AUTHORIZED / NO TRAINING**。这是基于本次实际覆盖的可执行划分提案，不能当作已冻结正式实验登记。归档绑定 SHA-256 `{archive['archive_sha256']}`。S54 历史可行性记录保留，不覆盖它。

## 研究问题与证据口径

测试 HStem+A2 在另一采集语料中的跨 N210／RTL 硬件泛化，并将结构效应和 A2 效应分开。该语料与旧 Shen 研究来自相同研究团队，不能称为独立团队验证；无板卡序列号交叉表、物理发射事件独立证明。
6 RX 共同闭集不可行，只有 N210 和 RTL 共享10台设备。故附件的三路独立 RX 划分不成立，**必须显式改用源 RX 验证**；N210 A–D 不充当额外独立开发 RX。

## 数据与固定行角色提案

选 N210 A 为单一源位置／对应目标位置，不把4个 N210 位置混入训练；RTL 为另一个硬件域。此选择按 A 为官方 fine-tune 参考位置作出，没有比较目标准确率。B/C/D 仅完成数据审计，留作未登记的辅助材料，不按表现择优替换 A。
原标签 `1,2,3,4,5,21,22,23,24,25` 固定映射到0–9。官方 Table I 列出同一组10台 TX；HDF5 无硬件序列号交叉表，保留该身份依据的限制。

为所有方向共同定义不重叠的全局行角色：每文件每标签按 HDF 行出现顺序，0–159为源训练、160–199为源验证、200–499为目标测试。因此每方向训练1,600包、验证400包、测试3,000包；另一 RX 的前200包仅用于另一个方向的源训练／验证，绝不进入本方向拟合。
`evidence/PROPOSED_ROW_ROLES.csv` 包含两文件全部10,000行及输入哈希。这继承官方每类200个源标注／300个评价样本的预算，但这里从头训练、跨 RX 测试，**不是原论文联邦预训练加本 RX 微调的复现**。
源训练／验证属于同一 RX、同一文件的不同包，不能称为独立会话；HDF行顺序也没有被证明是真实时间顺序。不作随机跨 RX 混包，不重复采样扩充唯一包数量。

## 模型与训练登记前核验

内部四臂：HStem+A、HStem+A2、CM-LP-FR+A2、Long-Patch+A2。沿用原四级 Tokenizer、两层共同 MHA、8192复点及原10类输出头；不搜索新结构。拟用原固定201/202/203种子，双方向共24次内部拟合。
A2 绑定 S58 冻结物理增强实现；原始 A 保留 AWGN 配方。AdamW、200轮、原始包 batch64、共同优化预算与配对后端初始化均需在正式登记中绑定哈希。按本草案每轮25次更新、每拟合5,000次，内部24次合计120,000次；A2每包双视图使实际前向计算多于单视图 A，不能称训练 FLOP 完全相同。
外部 Spec+Siamese、IB-RFF 先核验单源适用性、原生表示、损失与增强。若适用，每方法另加双方向3种子；不把外部原生优化目标强改成 A2 后仍宣称忠实原方法。共同数据角色、标签、目标隔离与报告指标保持一致，训练成本单独报告。Shen-DANN 的多源条件在这里不满足；不硬改成单源版本。ASKnet 按用户既有要求不加入。
正式训练前需补全：两个外部方法适用性、真实参数/MAC、输入处理、源验证选模、固定种子与初始化配对、断点恢复、访问守卫、授权文件和源协议哈希；本审计没有谎称这些工程项已经完成。

## 目标访问与评价

当前已发生格式／标签／物理诊断审计，需如实保留；未来禁止目标样本参与监督训练、BN 校准、伪标签或超参选择。两方向所有登记模型完成、权重封存后，一次性统一目标评价；不根据一方向结果修改另一方向，不根据结果取消数据／方法。
主指标为各方向10个 TX 等权准确率，再对方向等权；同时给出 macro-F1、每种子、每 TX、混淆矩阵、原始分母及两种 TX 型号组的逐设备表现。种子是重复拟合，不是独立 RX；只有2台物理 RX，不计算声称代表 RX 总体的显著性。
报告所有有利、不利和混合结果。没有充分证据前不写严格事件隔离、普遍接收机不变性或独立采集团队结论。正式登记与真实评价完成前主稿保持冻结。
''',encoding='utf-8')
    # Audit-only figure; values combine verified counts with the paper's hardware inventory.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    presence=np.array([[int(rx in inventory[r['physical_tx']]) for rx in settings] for r in simple])
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig,ax=plt.subplots(figsize=(7.3,12.5),layout='constrained')
        ax.pcolormesh(np.arange(7)-.5,np.arange(61)-.5,presence,
            cmap=ListedColormap(['#f2f2f2','#317b9b']),vmin=0,vmax=1,shading='flat')
        ax.set_xlim(-.5,5.5)
        ax.set_ylim(59.5,-.5)
        ax.set_xticks(range(6),list(settings),rotation=25,ha='right')
        ax.set_yticks(range(60),[r['physical_tx'] for r in simple],fontsize=6.5)
        for i,j in np.ndindex(presence.shape):ax.text(j,i,'+' if presence[i,j] else '-',ha='center',va='center',color='white' if presence[i,j] else '#777777',fontsize=7)
        ax.set_title('S59-A: TX / physical-RX coverage\n+ observed; - absent from release\nN210 A-D are four locations of one RX',fontsize=11,pad=14)
        ax.set_xlabel('Paper Table I inventory + audited local counts; no serial-number crosswalk',fontsize=8)
        for ext in ('png','pdf','svg'):fig.savefig(HERE/('TX_RX_COVERAGE.'+ext),dpi=180,facecolor='white')
        plt.close(fig)
    svg=HERE/'TX_RX_COVERAGE.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    provenance={'purpose':'internal data-audit visualization; not manuscript replacement',
        'source':'TX_RX_COVERAGE.csv; evidence/FILE_LABEL_COVERAGE.csv; original paper Table I',
        'mapping':'hardware inventory from paper, coverage/counts from local archive',
        'missing':'minus = not present in released files; not a dropped observation',
        'independent_units':'6 physical RX, only N210 and RTL share TX; N210 locations not independent RX',
        'transform':'presence/absence encoding, no smoothing, no inference or uncertainty intervals',
        'alt_text':'60 TX form disjoint groups for PLUTO, B200 mini, B200, B210; final 10 shared by N210 and RTL only.'}
    (E/'COVERAGE_FIGURE_PROVENANCE.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('Five requested deliverables, proposed row roles and audit coverage figure written.')


if __name__=='__main__': main()
