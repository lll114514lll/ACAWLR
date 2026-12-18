import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .style import apply_acawlr_style


def plot_support_prediction_counts(target, probability, observed_mask, support_mask,
                                    directory, threshold=.6):
    target, probability = np.asarray(target), np.asarray(probability)
    observed = np.asarray(observed_mask, dtype=bool)
    support = np.asarray(support_mask, dtype=bool)
    if any(value.shape != probability.shape for value in (target, observed, support)):
        raise ValueError('population arrays must have matching shapes')
    raw_observed = observed.copy()
    raw_support = support.copy()
    finite_probability = np.isfinite(probability)
    finite_target = np.isfinite(target)
    support = raw_support & finite_probability
    observed = raw_observed & support & finite_target
    predicted = probability >= threshold
    groups = (observed & (target <= .5), observed & (target > .5), support & ~observed)
    counts = np.array([[int((group & ~predicted).sum()), int((group & predicted).sum())]
                       for group in groups])
    apply_acawlr_style()
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(counts, cmap='YlOrRd')
    for row in range(3):
        for column in range(2):
            axis.text(column, row, f'{counts[row, column]:,}', ha='center', va='center',
                      fontsize=17, color='white' if counts[row, column] > counts.max() / 2 else 'black')
    axis.set_xticks([0, 1], ['预测非矿化', '预测矿化'])
    axis.set_yticks([0, 1, 2], ['实测非矿化', '实测矿化', '无真实标签（不参与精度评价）'])
    axis.set_title(f'支持域体素去向 | n={counts.sum():,}，阈值={threshold:.2f}\n'
                   f'实测分类={observed.sum():,}；不是全域真实标签混淆矩阵', fontsize=12)
    axis.set_xlabel('原始观测 {:,}；排除 {:,}；未知支持体素不是观测标签'.format(
        int(raw_observed.sum()), int((raw_observed & ~observed).sum())))
    figure.colorbar(image, ax=axis, label='Voxel count', fraction=.04, pad=.06)
    figure.tight_layout()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / 'voxel_support_prediction_counts.png', dpi=160, bbox_inches='tight')
    plt.close(figure)
    audit = {'counts': counts.tolist(), 'support_voxels': int(counts.sum()),
             'observed_voxels': int(observed.sum()), 'unknown_support_voxels': int(counts[2].sum()),
             'raw_observed_voxels': int(raw_observed.sum()),
             'excluded_observed_voxels': int((raw_observed & ~observed).sum()),
             'observed_outside_support_voxels': int((raw_observed & ~raw_support).sum()),
             'observed_nonfinite_probability_voxels': int((raw_observed & ~finite_probability).sum()),
             'observed_nonfinite_target_voxels': int((raw_observed & ~finite_target).sum()),
             'exclusion_reason_counts_may_overlap': True,
             'observation_population': 'supplied_split_observations_not_all_source_holes',
             'support_population': 'finite_supplied_model_support_not_observed_labels',
             'threshold': float(threshold), 'unknown_used_as_negative': False,
             'cause_of_count_difference': 'evaluation_population_not_model_accuracy'}
    (directory / 'voxel_support_population.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit
