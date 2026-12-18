# 历史说明：`build_drillhole_data.py`（已不在当前仓库）

> **状态：过时的独立脚本说明，不是当前 ACAWLR 的调用说明。**
>
> `build_drillhole_data.py` 和 `data_pipeline.py` 当前均不存在于仓库中，
> `run_example.py` 不调用它们。当前主入口是
> `ACAWLR/run_example.py:load_interval_data()`，底层读取和清洗由
> `ACAWLR/data_utils.py` 完成；当前工作簿品位分支由 `grade_data.py` 和
> `orebody_grade.py` 负责。
>
> 下文保留仅用于追溯旧算法、字段名称和历史审计结论。文中出现的“run_example
> 使用 data_pipeline.py”等描述均已失效，不能作为当前行为依据。

---

## 坐标清洗：clean_coordinates()

### 小数点错误修正：
```python
for col in ['x', 'y']:
    col_median = df[col].median()
    for val in df[col]:
        if val > col_median × 5:       # 多一位数字 → /10
            df[col] = val / 10
        elif val < col_median × 0.05:  # 少一位数字 → ×10
            df[col] = val × 10
```

### X/Y互换检测：
```python
if x_median > y_median:
    # UTM约定: X=Easting(6位), Y=Northing(7位)
    # 如果X中位数>Y中位数，说明列被互换了
    df = df.rename(columns={'x': 'y', 'y': 'x'})
```

---

## 岩性解析：parse_lithology()

**输入格式：** "颜色+粒度" 组合，如 "紫红色粗砂岩"

**解析规则：**
```python
# 1. 特殊岩性优先匹配
if '炭' in rock_type or '碳质泥岩' in rock_type:
    return (rock_type, None)  # 作为整体保留

# 2. 颜色+粒度模式
for color in ['紫红色', '红色', '灰色', '绿色', '褐色', ...]:
    if rock_type.startswith(color):
        grain = rock_type[len(color):]
        return (color, grain)  # ('紫红色', '粗砂岩')

# 3. 回退: 以已知粒度结尾
for grain in ['泥岩', '粉砂岩', '细砂岩', ...]:
    if rock_type.endswith(grain):
        color = rock_type[:-len(grain)]
        return (color, grain)
```

---

## 矿化三方式自动识别：_load_mineralization()

### 核心规则（矿物定位）：
```python
def _resolve_mineralization_position(mf, mt, seg_from, seg_to):
    """矿物长度与岩性段长度比较"""
    min_len = mt - mf
    seg_len = seg_to - seg_from
    if min_len < seg_len:
        # 矿物位于岩性段中间部位
        seg_center = (seg_from + seg_to) / 2
        half_min = max(min_len / 2, depth_interval / 2)
        return (seg_center - half_min, seg_center + half_min)
    else:
        # 整段矿化
        return (seg_from, seg_to)
```

### 三种方式：
- **方式A**: 独立矿化区间CSV (hole_id, depth_from, depth_to, grade)
- **方式B**: 编录表内嵌列 (mineralized_depth_from, mineralized_depth_to)
- **方式C**: mineralized 列 (整段矿化，矿物长度=岩性段长度)

---

## 特征工程：feature_engineering()

此版本的特征工程**以颜色+粒度为主**（与 data_pipeline.py 的版本不同）：

```python
# 颜色 one-hot: lith_color_紫红色, lith_color_灰色, ...
# 粒度 one-hot: lith_grain_粗砂岩, lith_grain_粉砂岩, ...
# 特殊岩性 one-hot: lith_special_炭, lith_special_碳质泥岩
# 矿区 one-hot: area_1, area_2, area_3
# 断层相关: dist_to_fault_3d, dist_to_fault_plane, fault_proximity, on_fault_plane
```
