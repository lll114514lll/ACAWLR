import pandas as pd
import pytest

from ACAWLR.hole_classification import (
    build_classified_holes,
    normalize_hole_class,
    normalize_hole_id,
)


def _source():
    return pd.DataFrame([
        {'hole_id': ' ZK1 ', 'x': 10, 'y': 20, 'mining_area': 1},
        {'hole_id': 'zk1', 'x': 10, 'y': 20, 'mining_area': 1},
        {'hole_id': 2.0, 'x': 30, 'y': 40, 'mining_area': 2},
        {'hole_id': 'zk3', 'x': 50, 'y': 60, 'mining_area': 1},
    ])


def test_sheet9_classification_normalizes_and_keeps_one_row_per_hole():
    classes = pd.DataFrame([
        {'钻孔名': 'zk1', 'hole_class': '工业孔'},
        {'钻孔名': '2', 'hole_class': '异常'},
    ])
    holes = build_classified_holes(_source(), classes)
    assert normalize_hole_id(' 2.0 ') == '2'
    assert normalize_hole_class('工业孔') == '工业'
    assert len(holes) == 3
    assert holes.set_index('_hole_key').loc['zk1', 'hole_class'] == '工业'
    assert holes.set_index('_hole_key').loc['2', 'hole_class'] == '异常'
    assert holes.set_index('_hole_key').loc['zk3', 'hole_class'] == '未分类'
    assert 'target' not in holes.columns


def test_sheet9_conflicting_classes_fail_closed():
    classes = pd.DataFrame([
        {'钻孔名': 'zk1', 'hole_class': '工业'},
        {'钻孔名': ' ZK1 ', 'hole_class': '矿化'},
    ])
    with pytest.raises(ValueError, match='同一钻孔存在多个分类'):
        build_classified_holes(_source(), classes)
