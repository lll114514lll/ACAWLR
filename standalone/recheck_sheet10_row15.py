"""Recheck raw and loaded depth interpretations without editing observations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ACAWLR.grade_data import load_grade_data
from ACAWLR.visual.style import apply_acawlr_style


def run(bundle):
    source = bundle / 'source_snapshot.xlsx'
    sheets = pd.read_excel(source, sheet_name=None)
    raw = sheets['Sheet1'].copy()
    raw['excel_row'] = np.arange(len(raw)) + 2
    hole = raw[raw.hole_id.str.lower() == 'zksb1-4'].copy()
    gd = load_grade_data(source, sheets['Sheet1'])
    loaded = gd['intersections'].query('source_sheet == "Sheet10" and source_row == 15').copy()
    intervals = []
    segments = []
    for r in loaded.itertuples():
        overlap = np.maximum(0, np.minimum(hole.depth_to, r.bottom_depth_m) - np.maximum(hole.depth_from, r.top_depth_m))
        positive = float(overlap[hole.mineralized > 0].sum())
        intervals.append(dict(orebody=r.orebody_id, top_elevation=r.top_z_m,
                              collar_elevation=r.collar_elevation_m, thickness=r.thickness_m,
                              grade_pct=r.grade_pct, top_depth=r.top_depth_m, bottom_depth=r.bottom_depth_m,
                              overlap_positive_segment_length_m=positive, loader_status=r.qc_status))
        selected = hole[overlap > 1e-8].copy()
        selected['orebody'] = r.orebody_id
        selected['overlap_m'] = overlap[overlap > 1e-8]
        segments.append(selected)
    comparison = pd.DataFrame(intervals)
    evidence = pd.concat(segments, ignore_index=True)
    target = comparison[comparison.orebody == 3].iloc[0]
    assert np.isclose(target.top_depth, 212.38) and np.isclose(target.bottom_depth, 235.38)
    assert target.overlap_positive_segment_length_m == 0
    assert np.isclose(evidence.query('orebody == 3').overlap_m.sum(), 23.)
    alternatives = []
    for interpretation, top in [('顶界高程（当前代码）', 553.318 - 340.938),
                                ('中心高程（仅检验）', 553.318 - 340.938 - 23 / 2),
                                ('底界高程（仅检验）', 553.318 - 340.938 - 23),
                                ('顶界埋深（仅检验）', 340.938)]:
        bottom = top + 23
        overlap = np.maximum(0, np.minimum(hole.depth_to, bottom) - np.maximum(hole.depth_from, top))
        alternatives.append(dict(interpretation=interpretation, top_depth=top, bottom_depth=bottom,
                                 positive_segment_overlap_m=float(overlap[hole.mineralized > 0].sum()),
                                 within_logged_range=bool(top >= hole.depth_from.min() and bottom <= hole.depth_to.max())))
    with pd.ExcelWriter(bundle / 'Sheet10第15行复核.xlsx') as writer:
        comparison.to_excel(writer, sheet_name='same_row_three_bodies', index=False)
        evidence.to_excel(writer, sheet_name='raw_overlap_rows', index=False)
        hole.to_excel(writer, sheet_name='all_hole_segments', index=False)
        pd.DataFrame(alternatives).to_excel(writer, sheet_name='interpretation_sensitivity', index=False)
        loaded.to_excel(writer, sheet_name='actual_loader_output', index=False)
    apply_acawlr_style()
    fig, ax = plt.subplots(figsize=(10, 8), layout='constrained')
    for r in hole.itertuples():
        color = '#dc2626' if r.mineralized > 0 else '#cbd5e1'
        ax.barh((r.depth_from + r.depth_to) / 2, .6, height=r.depth_to-r.depth_from,
                left=-.3, color=color, edgecolor='white', linewidth=.4)
    for r in comparison.itertuples():
        ax.barh((r.top_depth+r.bottom_depth)/2, .65, height=r.thickness, left=r.orebody-.325,
                color='#2563eb', alpha=.8)
        ax.text(r.orebody+.38, (r.top_depth+r.bottom_depth)/2,
                f'{r.top_depth:.2f}—{r.bottom_depth:.2f}m\n品位{r.grade_pct:.4f}%', va='center', fontsize=10)
    for r in hole[(hole.excel_row >= 177) & (hole.excel_row <= 181)].itertuples():
        ax.text(-.38, (r.depth_from+r.depth_to)/2, f'行{r.excel_row}', ha='right', va='center', fontsize=9)
    ax.set_xticks([0, 1, 2, 3], ['Sheet1编录', 'Sheet10矿体1', 'Sheet10矿体2', 'Sheet10矿体3'])
    ax.set_xlim(-.9, 4.5)
    ax.set_ylim(265, 115)
    ax.set_ylabel('孔深（m，向下增大）')
    ax.grid(axis='y', alpha=.2)
    ax.set_title('ZKSB1-4：Sheet10第15行与Sheet1对照\n红色仅表示编录段mineralized>0；不表示整段全部为矿石')
    fig.savefig(bundle / 'Sheet10第15行深度对照.png', dpi=180)
    plt.close(fig)
    note = '''# Sheet10第15行重新核实

用户要求：忽略Sheet5与Sheet8的问题；Sheet12已废用。上述表不进入待处理事项。原文件未修改。

## 第15行的结论

孔号ZKSB1-4、研究区1、3号矿体。原值thickness_3=23m、grade_3=0.0052%、z_3=340.938m，孔口高程553.318m。本次源数据中这些值没有变化。

当前grade_data.py第227行将z赋给top_z_m，第228行计算bottom_z_m=z-thickness，第247行用孔口高程减顶界高程求孔深。因此：

- 顶界孔深=553.318-340.938=212.380m。
- 底界孔深=212.380+23=235.380m。

|Sheet1行|编录孔深/m|mineralized/m|与矿体3交段相交长度/m|
|---|---|---|---|
|177|211.10—216.25|0|3.87|
|178|216.25—217.60|0|1.35|
|179|217.60—221.75|0|4.15|
|180|221.75—225.15|0|3.40|
|181|225.15—236.05|0|10.23|

相交长度合计23m，完整覆盖第15行矿体3，而这些编录段矿化厚度全部为0。不是XY投影重叠问题，也不是Excel行号错位。

同一行矿体1换算孔深124.13—130.73m、矿体2换算164.63—167.73m，均落入Sheet1有正矿化记录的段。这支持检查孔号/行匹配正确，但不能代替原始化验验证。

将340.938分别解释为中心或底界高程，交段为200.88—223.88m、189.38—212.38m，仍未与该孔正矿化记录相交；当作顶界埋深则为340.938—363.938m，超出本孔编录至262.95m的范围。以上仅是解释敏感性检查，不是建议改值。

**准确结论是两个来源不一致，尚不能证明Sheet10错误。** 需要依据原始矿体划分/化验/编录资料，确认Sheet1的0是否表示按另一阈值无矿化、遗漏记录，或Sheet10层位/厚度/孔号是否另有解释。0.0052%属于当前品位代码的低品位分类，不等于零品位；也不能据此认定两表采用同一矿化阈值。

当前真实数据加载器将该交段标记为valid。它未因本次核对而被剔除，诊断程序也未改写掩膜、储量或训练标签。

## 其他修改核实与新出现的单位风险

- Sheet2重复顶点已减少一行，原重复行问题消失；后续该表行号相应变化。
- Sheet1的ZKSB1-0全部28条记录XY已统一更新为(702043.15,4665963.68)，已不再与ZKX0-0重合。但Sheet6第17行仍是(702429.70,4665637.70)，两表相差505.65m，尚未同步。
- Sheet10第12行z_1现已补为177.25。代码将其当高程，得到孔深374.602—381.602m，Sheet1对应第574—576行矿化为0。
- **177.25恰好等于该孔Sheet1第535行的depth_from，疑似填入了埋深。** 如果原意是顶界埋深177.25m，按孔口高程551.852m，对应顶界高程应为374.602m；这只是条件换算，未经确认不得自动替换。将177.25按埋深理解时，7m区间为177.25—184.25m，与已有正矿化段相交，但不能据此唯一确定真实顶界。
- 其他0.56m/0.003m孔位精度差异、0.003m矿化厚度差异及岩性尾空格仍记录在全检查表；本轮未扩大处理范围。

## 对训练的影响

本次修改已涉及Sheet1孔位和Sheet10交段，已不再是单纯边界更新。之前“只改Sheet2无需主模型重训”的前提不再成立；需要核对训练/验证孔划分和几何、品位标签依赖后决定重训范围。未在本次运行任何训练或重建储量。
'''
    (bundle / '第15行复核结论.md').write_text(note, encoding='utf-8')
    proof = dict(target_depth=[float(target.top_depth), float(target.bottom_depth)],
                 target_overlap_rows=evidence.query('orebody == 3').excel_row.tolist(),
                 target_raw_overlap_sum_m=float(evidence.query('orebody == 3').overlap_m.sum()),
                 target_loader_status=str(target.loader_status),
                 target_positive_segment_overlap_m=float(target.overlap_positive_segment_length_m))
    (bundle / 'row15_verification.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')
    print(comparison.to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    run(p.parse_args().bundle)
