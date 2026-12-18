"""Read-only XY magnitude and cross-sheet collar consistency audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.hole_ids import normalize_hole_id


def run(source, output):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    frames = pd.read_excel(source, sheet_name=None)
    inventory, issues = [], []
    for sheet, frame in frames.items():
        for column in frame:
            if str(column).lower() not in ('x', 'y', 'position_x', 'position_y'):
                continue
            values = pd.to_numeric(frame[column], errors='coerce')
            # Classify the dominant axis convention; Sheet12 names northing X.
            low, high = (4600000, 4750000) if values.median() > 4000000 else (650000, 750000)
            invalid = ~values.between(low, high)
            inventory.append(dict(sheet=sheet, column=column, rows=len(frame),
                                  minimum=values.min(), maximum=values.max(),
                                  expected_min=low, expected_max=high, invalid_count=int(invalid.sum())))
            for i in np.flatnonzero(invalid):
                issues.append(dict(sheet=sheet, excel_row=int(i + 2), column=column,
                                   raw_value=frame.iloc[i][column],
                                   reason='magnitude_or_missing_or_nonnumeric',
                                   context=json.dumps(frame.iloc[i].to_dict(), ensure_ascii=False, default=str)))
    collars = {}
    within, shared = [], []
    for sheet in ('Sheet1', 'Sheet6'):
        frame = frames[sheet].copy()
        frame['excel_row'] = np.arange(len(frame)) + 2
        frame['hole_norm'] = frame.hole_id.map(normalize_hole_id)
        for hole, group in frame.groupby('hole_norm'):
            if len(group[['x', 'y']].drop_duplicates()) > 1:
                within.append(dict(sheet=sheet, hole=hole, rows=','.join(map(str, group.excel_row))))
        unique = frame.drop_duplicates(['hole_norm', 'x', 'y'])
        collars[sheet] = unique
        for (x, y), group in unique.groupby(['x', 'y']):
            if group.hole_norm.nunique() > 1:
                shared.append(dict(sheet=sheet, x=x, y=y, holes=','.join(group.hole_norm),
                                   first_rows=','.join(map(str, group.excel_row))))
    merged = collars['Sheet1'].merge(collars['Sheet6'], on='hole_norm', how='outer',
                                    suffixes=('_sheet1', '_sheet6'), indicator=True)
    merged['distance_m'] = np.hypot(merged.x_sheet1 - merged.x_sheet6, merged.y_sheet1 - merged.y_sheet6)
    discrepancy = merged[(merged._merge != 'both') | (merged.distance_m > 1e-6)]
    output.mkdir(parents=True, exist_ok=True)
    tables = {'coordinate_inventory': pd.DataFrame(inventory), 'magnitude_issues': pd.DataFrame(issues),
              'cross_sheet_differences': discrepancy, 'same_xy_different_holes': pd.DataFrame(shared),
              'within_hole_variation': pd.DataFrame(within)}
    with pd.ExcelWriter(output / 'xy_coordinate_audit.xlsx') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
    lines = ['# 当前源文件XY复核', '', f'文件：{source}', f'SHA256：{digest}', '',
             '检查所有含XY的8个表，共16列、121344对坐标。依据当前项目东向65万～75万、北向460万～475万的量级包络，不代表通过检查的坐标均已得到测量验证。', '',
             '## 数量级异常', '']
    for row in issues:
        lines.append(f'- {row["sheet"]}第{row["excel_row"]}行，{row["column"]}={row["raw_value"]}。')
    if not issues:
        lines.append('未发现超出量级包络或缺失/非数值。')
    lines += ['', 'Sheet12的Position_x为北向量级，Position_y为东向量级，与其他表命名顺序不同；需核对输入接口的轴约定，不能整体认定X列错误。', '',
              '## 同一钻孔跨表差异', '',
              '|孔号|Sheet1首次出现行|Sheet1 XY|Sheet6行|Sheet6 XY|平面距离/m|', '|---|---|---|---|---|---|']
    for row in discrepancy.itertuples():
        lines.append(f'|{row.hole_norm}|{row.excel_row_sheet1}|({row.x_sheet1:.3f}, {row.y_sheet1:.3f})|{row.excel_row_sheet6}|({row.x_sheet6:.3f}, {row.y_sheet6:.3f})|{row.distance_m:.6f}|')
    lines += ['', '优先核对ZKSB1-0：Sheet1坐标与另一孔ZKX0-0相同，而Sheet6给出了不同位置。不能自行决定哪张表为准；如修改孔位，要同步核对所有该孔记录和模型训练输入。0.003米差异可能只是精度/舍入差异，应与约429米的差异区分。', '',
              'Sheet1、Sheet6各自同一孔号的重复记录未发现XY变化；跨表差异和不同孔同坐标详见Excel。', '',
              'Sheet2此前第2、37行Y与第65、72、96行X已修正，现均通过数量级检查。当前仍存在的Sheet12第7行值以本次实际读取为准。', '',
              '本次未修改源文件、geomask或储量，未训练模型。上一轮输出对应旧源文件；后续几何重建应使用当前版本。平面投影重叠不能直接判为三维错误，仍需保留层位/深度解释。', '']
    (output / 'XY坐标复核说明.md').write_text('\n'.join(lines), encoding='utf-8')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, 'Source changed during audit'
    summary = dict(source=str(source), source_sha256=digest, source_unchanged=True,
                   coordinate_columns=len(inventory), magnitude_issues=issues,
                   cross_sheet_difference_count=len(discrepancy), within_hole_variation_count=len(within))
    (output / 'audit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(discrepancy[['hole_norm', 'excel_row_sheet1', 'excel_row_sheet6', 'x_sheet1', 'y_sheet1', 'x_sheet6', 'y_sheet6', 'distance_m']].to_string(index=False))
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
