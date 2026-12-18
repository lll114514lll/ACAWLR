"""Training-only, whole-hole spatial coordinate search."""

import numpy as np

from .datasets import make_hole_key_series
from .oof_spatial_support import DEFAULT_SUPPORT_CONFIG
from .spatial_training import spatial_hole_folds


SPATIAL_CANDIDATES = {
    'xy_bandwidth_m': (100., 200., 400.),
    'z_bandwidth_m': (5., 20., 40.),
    'nearest_distance_scale_m': (100., 200., 400.),
    'local_radius_m': (250., 500., 1000.),
    'min_local_holes': (2, 3),
}


def select_spatial_parameters(train_df, evaluator, *, config=None, candidates=None,
                              n_splits=3):
    settings = {**DEFAULT_SUPPORT_CONFIG, **(config or {})}
    for name, values in (candidates or SPATIAL_CANDIDATES).items():
        if name not in SPATIAL_CANDIDATES:
            raise ValueError(f'unknown spatial parameter: {name}')
        if not len(values) or not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(f'invalid candidate values for {name}')
        if name == 'min_local_holes' and any(value < 2 or int(value) != value for value in values):
            raise ValueError('local support requires at least two whole holes')
    audit = {'selection_metric': 'mean_inner_whole_hole_AP',
             'uses_outer_query_labels': False, 'trials': [],
             'fit_groups': sorted(set(make_hole_key_series(train_df))),
             'search': 'one_pass_coordinate_search_not_exhaustive',
             'status': 'insufficient_inner_support'}
    try:
        folds = list(spatial_hole_folds(train_df, n_splits=n_splits))
    except ValueError as exc:
        audit['reason'] = str(exc)
        return settings, audit
    if any(train_df.iloc[fit]['target'].nunique() < 2 or
           train_df.iloc[heldout]['target'].nunique() < 2 or
           make_hole_key_series(train_df.iloc[fit]).nunique() < 3
           for fit, heldout, _ in folds):
        audit['reason'] = 'all inner fit/query folds must have two classes; fit needs three holes'
        return settings, audit
    cache = {}

    def score(parameters):
        key = tuple((name, parameters[name]) for name in SPATIAL_CANDIDATES)
        if key not in cache:
            scores = []
            errors = []
            for fit_index, heldout_index, context in folds:
                fit = train_df.iloc[fit_index].copy()
                heldout = train_df.iloc[heldout_index].copy()
                try:
                    metrics = evaluator(fit, heldout, dict(parameters), context['fold'])
                    if not np.isfinite([metrics['ap'], metrics['auc']]).all():
                        raise ValueError('nonfinite inner metrics')
                    scores.append({'ap': float(metrics['ap']), 'auc': float(metrics['auc'])})
                except (ValueError, RuntimeError) as exc:
                    errors.append(str(exc))
            value = (float(np.mean([item['ap'] for item in scores]))
                     if not errors and len(scores) == len(folds) else -np.inf)
            cache[key] = value
            audit['trials'].append({'parameters': dict(parameters), 'fold_scores': scores,
                                    'mean_ap': value if np.isfinite(value) else None,
                                    'errors': errors})
        return cache[key]

    best = score(settings)
    for name, values in (candidates or SPATIAL_CANDIDATES).items():
        if name not in SPATIAL_CANDIDATES:
            raise ValueError(f'unknown spatial parameter: {name}')
        current = dict(settings)
        for value in values:
            trial = {**current, name: value}
            metric = score(trial)
            if metric > best:
                best, settings = metric, trial
    audit['selected_parameters'] = dict(settings)
    audit['status'] = 'selected' if np.isfinite(best) else 'no_finite_inner_score'
    audit['selected_mean_ap'] = float(best) if np.isfinite(best) else None
    return settings, audit
