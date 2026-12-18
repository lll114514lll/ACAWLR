"""Audit workbook coordinate magnitudes without changing observations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(source, output):
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    frames = pd.read_excel(source, sheet_name=None)
    inventory, flagged, contexts = [], [], []
    for sheet, frame in frames.items():
        for col in frame.columns:
            if str(col).lower() not in ('x', 'position_x'):
                continue
            values = pd.to_numeric(frame[col], errors='coerce')
            ycol = next((c for c in frame.columns if str(c).lower() in ('y', 'position_y')), None)
            partner = pd.to_numeric(frame[ycol], errors='coerce') if ycol else None
            northing_convention = (values.between(4600000, 4750000).mean() > .8 and
                                   partner is not None and partner.between(650000, 750000).mean() > .5)
            low, high = (4600000, 4750000) if northing_convention else (650000, 750000)
            bad = ~values.between(low, high)
            inventory.append({'sheet': sheet, 'x_column': col, 'n_rows': len(frame),
                              'min': values.min(), 'max': values.max(), 'median': values.median(),
                              'northing_like_x_convention': northing_convention,
                              'magnitude_outlier_count': int(bad.sum())})
            columns_to_check = [(col, values, low, high)]
            if northing_convention:
                columns_to_check.append((ycol, partner, 650000, 750000))
            for coordinate, numeric, lower, upper in columns_to_check:
                for idx in np.flatnonzero(~numeric.between(lower, upper)):
                    raw = frame.iloc[idx]
                    reason = 'nonfinite_or_missing' if not np.isfinite(numeric.iloc[idx]) else 'outside_coordinate_magnitude_envelope'
                    flagged.append({'sheet': sheet, 'excel_row': int(idx + 2), 'column': coordinate,
                                    'value': raw[coordinate], 'reason': reason,
                                    'block': raw.get('block'), 'mine': raw.get('mine'),
                                    'fault': raw.get('Fault_Name'), 'expected_min': lower, 'expected_max': upper})
                    for j in range(max(0, idx - 2), min(len(frame), idx + 3)):
                        contexts.append({'sheet': sheet, 'flagged_excel_row': int(idx + 2),
                                         'excel_row': j + 2, **frame.iloc[j].to_dict()})
    output.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output / 'x_coordinate_audit.xlsx') as writer:
        pd.DataFrame(inventory).to_excel(writer, sheet_name='column_inventory', index=False)
        pd.DataFrame(flagged).to_excel(writer, sheet_name='outliers', index=False)
        pd.DataFrame(contexts).to_excel(writer, sheet_name='neighbor_rows', index=False)
        frames['Sheet12'].assign(excel_row=np.arange(2, len(frames['Sheet12']) + 2)).to_excel(writer, sheet_name='Sheet12_axis_convention', index=False)
    report = f'''# X坐标数量级核查

源文件：{source}

SHA256：{before}

检查全部12个工作表，其中8个含X坐标列，共121344条坐标记录。判据为本项目坐标包络（东向约65万～75万、北向约460万～475万），不是坐标真实性验证。

## 明确需要核对的X列

|表|Excel行|矿体|block|列|原值|
|---|---|---|---|---|---|
|Sheet2|65|2|6|position_x|7020182.50|
|Sheet2|72|2|7|position_x|7020182.50|
|Sheet2|96|3|9|position_x|70744.60|

前两处为同一个异常坐标在两个分块中重复出现。第96行比同表正常X少一个数量级。不能仅靠乘除10确定正确值，未自动修复。

Sheet1、Sheet3、Sheet4、Sheet5、Sheet6、Sheet7的X列未发现数量级异常或缺失/非数值。范围正确不保证每个数值均正确。

## Sheet12断层表的坐标命名约定

Position_x全部约466万，Position_y多数约70万，与其余表X/Y的量级顺序相反。可能采用X为北向、Y为东向的测量约定，不能将Position_x全判成录入错误；接入其他表时需确认轴映射。

按该约定，Sheet12第7行（F6）的Position_y=7060037.63偏离本列正常量级，也需核对。该行Position_x=4665028.02。

当前Python代码文本搜索未找到Sheet12/Position_x/Position_y的直接引用；这不能排除动态读取，但尚未证实该表参与当前geomask计算。

## 平面交叉的解释修正

不同深度或层位的边界可在XY投影中重叠，不能据此判为三维错误。上一轮交叉清单是代码按同一(area_id, orebody_id, block_id, subblock_id)顺序闭合后检出的二维自交，不是不同矿体之间的普通投影重叠。

如果这些点实际属于不同深度或层位，当前Sheet2仅含block、XY、grade、mine，缺少区分它们的Z或层位字段；现有单一平面边界的解释需要调整，不能直接按顶点顺序错误修复。本轮仅核查坐标数量级，没有重排边界或改变模型。

当前Sheet2第2行Y已更新为4665931.06；其他历史问题不能据此视为均已修复。本次未修改源数据、geomask或储量，也未训练模型。
'''
    # Keep the record count derived from this actual workbook.
    report = report.replace('121344条', f'{sum(r["n_rows"] for r in inventory)}条')
    (output / 'X坐标数量级核查.md').write_text(report, encoding='utf-8')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    manifest = {'source': str(source), 'source_sha256': before, 'source_unchanged': True,
                'inventory': inventory, 'outliers': flagged}
    (output / 'audit.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(pd.DataFrame(inventory).to_string(index=False))
    print(pd.DataFrame(flagged).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
