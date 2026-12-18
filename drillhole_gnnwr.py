#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR v0.9.3 — 钻孔级 GNNWR 前景预测模块

与 per-segment GeologicalGNNWR 不同, 本模块在**钻孔级别**聚合特征:
  - 岩性厚度 (砂/泥/粉)
  - 矿化厚度 (实测)
  - 钻孔地理坐标 (x, y, z)
  - ASPNN 各向异性特征 (继承自体素模型)
  - 氧化还原指标

聚合后每口钻孔 → 一个样本, 训练 GNNWR 进行钻孔级前景预测,
可与 per-segment GNNWR 结果对比评估。

用法:
  from ACAWLR.drillhole_gnnwr import DrillholeGNNWRPipeline
  pipeline = DrillholeGNNWRPipeline(df, feature_cols, spatial_cols, target_col)
  pipeline.build_dataset(bridge=bridge, area_list=area_list)
  results = pipeline.train_and_evaluate()
  pipeline.compare_with_segment_gnnwr(segment_results)
"""

import numpy as np
import pandas as pd
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import warnings

warnings.filterwarnings('ignore')


# ==============================================================================
# 钻孔级特征聚合
# ==============================================================================

def _classify_lith(grain_str):
    """将粒度字符串互斥地归类到三大岩性。"""
    from .thickness_conservation import classify_lithology_grain
    return classify_lithology_grain(grain_str)


# 钻孔级“是否含矿”分类的标签派生字段契约。
# 这些字段可保留在 dh_df 中用于报告/厚度统计，但不能进入模型输入 X。
_LABEL_DERIVED_FEATURE_NAMES = frozenset({
    'has_ore', 'target', 'target_max', 'target_sum',
    'mineralized', 'total_mineralized', 'max_mineralized',
    'mineralized_ratio', 'mineralized_count', 'mineralized_mean',
    'mineralized_max', 'mineralization_thickness',
    'n_mineralization_segments', 'dist_to_mineralization',
    'dist_to_min_center', 'min_continuity_score', 'lateral_connectivity',
    'ore', 'ore_thickness', 'ore_ratio', 'known_ore', 'known_ore_hole',
    'ore_interval', 'ore_intervals',
})
_LABEL_DERIVED_PREFIXES = (
    'target_', 'mineralized_', 'mineralization_', 'ore_', 'known_ore',
    'ore_interval',
)

_ASPNN_EXCLUDED_FIELDS = frozenset({
    'aspnn_prospect', 'aspnn_prior_available',
    'aspnn_prior_fit_group_hash', 'aspnn_prior_model_fingerprint',
    'aspnn_prior_fallback_reason',
})


def _is_label_derived_feature(name, target_column='target'):
    """判断字段是否由 target/mineralized/矿化区间等标签信息派生。"""
    if not isinstance(name, str):
        return False
    normalized = name.strip().lower()
    target_name = str(target_column).strip().lower()
    return (
        normalized == target_name
        or normalized in _LABEL_DERIVED_FEATURE_NAMES
        or normalized.startswith(_LABEL_DERIVED_PREFIXES)
        or 'known_ore' in normalized
        or 'ore_interval' in normalized
        or normalized == 'aspnn_prospect'
    )


def _is_aspnn_numeric_feature(name):
    """Return whether an ASPNN field is an allowed numeric model condition."""
    if not isinstance(name, str) or name in _ASPNN_EXCLUDED_FIELDS:
        return False
    if name in {'aspnn_nearest_distance', 'aspnn_support_count',
                'aspnn_aniso_mag'}:
        return True
    return name.startswith(('aspnn_wpca_', 'aspnn_aniso_',
                            'aspnn_direction_'))


def _select_aspnn_numeric_columns(columns):
    """Apply the same ASPNN field-role contract at every entry point."""
    return [name for name in columns if _is_aspnn_numeric_feature(name)]


def _coerce_numeric_feature(series, column_name):
    """Coerce a candidate feature and reject non-empty invalid source values."""
    source = pd.Series(series)
    numeric = pd.to_numeric(source, errors='coerce').astype(np.float64)
    text = source.astype('string').str.strip()
    nonempty = source.notna() & text.ne('')
    invalid = nonempty & numeric.isna()
    if invalid.any():
        examples = source.loc[invalid].astype(str).drop_duplicates().head(5).tolist()
        raise ValueError(
            f"数值特征 {column_name!r} 含无法转换的非空值: {examples}")
    return numeric.replace([np.inf, -np.inf], np.nan)


def aggregate_drillhole_features(df, feature_columns, spatial_columns,
                                  target_column='target',
                                  aspnn_cols=None):
    """
    将 segment 级 DataFrame 聚合为 drillhole 级特征表。

    参数:
      df: segment 级 DataFrame (load_interval_data 输出)
      feature_columns: 原始特征列名 (不含 ASPNN)
      spatial_columns: ['x', 'y', 'z']
      target_column: 'target'
      aspnn_cols: ASPNN 增强列名列表 (可选)

    返回:
      dh_df: 每口钻孔一行的特征 DataFrame
      dh_target: 每口钻孔的目标 Series (has_ore: 0/1)
      dh_ore_thickness: 每口钻孔的矿化总厚度
      feature_names: 聚合后的特征列名列表
    """
    df = df.copy()

    # ── 基础列：跨矿区时使用 (mining_area, hole_id) 复合身份 ──
    dh_records = []
    group_cols = (['mining_area', 'hole_id']
                  if 'mining_area' in df.columns else ['hole_id'])
    groupby_key = group_cols if len(group_cols) > 1 else group_cols[0]
    hole_groups = list(df.groupby(groupby_key, sort=True))

    # 识别岩性列
    grain_col = 'grain_size' if 'grain_size' in df.columns else (
        'rock_type' if 'rock_type' in df.columns else None)

    # ASPNN 列 — 仅接受明确的数值模型条件字段。
    requested_aspnn = ([c for c in df.columns if str(c).startswith('aspnn_')]
                       if aspnn_cols is None else list(aspnn_cols))
    aspnn_cols = _select_aspnn_numeric_columns(requested_aspnn)
    for col in aspnn_cols:
        if col in df.columns:
            df[col] = _coerce_numeric_feature(df[col], col)
    # Group objects were captured before coercion; rebuild them from the
    # canonical numeric frame so pandas never sees the original object values.
    hole_groups = list(df.groupby(groupby_key, sort=True))

    ordinary_feature_cols = []
    for col in feature_columns:
        if (col in df.columns and col not in spatial_columns
                and not str(col).startswith('aspnn_')
                and not _is_label_derived_feature(col, target_column)
                and not pd.api.types.is_bool_dtype(df[col].dtype)):
            df[col] = _coerce_numeric_feature(df[col], col)
            ordinary_feature_cols.append(col)

    for group_key, hole_df in hole_groups:
        hole_df = hole_df.copy()
        if isinstance(group_key, tuple):
            area, hid = group_key
        else:
            area, hid = None, group_key
        rec = {'hole_id': hid}
        if 'mining_area' in df.columns:
            rec['mining_area'] = area

        # ── 坐标 ──
        for sc in spatial_columns:
            if sc in hole_df.columns:
                rec[sc] = hole_df[sc].median()

        # ── 高程 ──
        if 'elevation' in hole_df.columns:
            rec['elevation'] = hole_df['elevation'].median()
        elif 'z' in hole_df.columns and 'depth_from' in hole_df.columns:
            rec['elevation'] = (hole_df['z'] + hole_df['depth_from']).median()

        # ── 段厚 ──
        if 'seg_thickness' in hole_df.columns:
            rec['total_thickness'] = hole_df['seg_thickness'].sum()
            rec['n_segments'] = len(hole_df)
            rec['mean_seg_thickness'] = hole_df['seg_thickness'].mean()
            rec['max_seg_thickness'] = hole_df['seg_thickness'].max()

        # ── 矿化 ──
        if 'mineralized' in hole_df.columns:
            rec['total_mineralized'] = hole_df['mineralized'].sum()
            rec['max_mineralized'] = hole_df['mineralized'].max()
            rec['mineralized_ratio'] = (
                rec['total_mineralized'] / max(rec.get('total_thickness', 1), 0.01))
        if target_column in hole_df.columns:
            rec['has_ore'] = int((hole_df[target_column] > 0).any())

        # ── 分岩性厚度 ──
        if grain_col and grain_col in hole_df.columns:
            hole_df['_lith_class'] = hole_df[grain_col].apply(_classify_lith)
            for lk in ['sandstone', 'mudstone', 'siltstone']:
                mask = hole_df['_lith_class'] == lk
                thick = hole_df.loc[mask, 'seg_thickness'].sum() if 'seg_thickness' in hole_df.columns else mask.sum()
                rec[f'thick_{lk}'] = thick
            # 砂岩比例
            total = rec.get('total_thickness', 1)
            for lk in ['sandstone', 'mudstone', 'siltstone']:
                rec[f'ratio_{lk}'] = rec.get(f'thick_{lk}', 0) / max(total, 0.01)

        # ── 氧化还原 ──
        if 'redox_index' in hole_df.columns:
            rec['redox_mean'] = hole_df['redox_index'].mean()
            rec['redox_std'] = hole_df['redox_index'].std()
            # 氧化/还原段比例
            oxidized = (hole_df['redox_index'] > 0).sum()
            rec['oxidized_ratio'] = oxidized / max(len(hole_df), 1)

        # ── 连续性特征 ──
        for col in ordinary_feature_cols:
            if col in hole_df.columns:
                # 连续特征取均值, 二值数值特征取均值(=比例)
                rec[f'{col}_mean'] = hole_df[col].mean()

        # ── ASPNN 特征 ──
        for ac in aspnn_cols:
            if ac in hole_df.columns:
                rec[f'{ac}_mean'] = hole_df[ac].mean()
                rec[f'{ac}_max'] = hole_df[ac].max()

        dh_records.append(rec)

    dh_df = pd.DataFrame(dh_records)

    # ── 目标 ──
    dh_target_col = 'has_ore'
    dh_target = dh_df[dh_target_col].astype(int).values if dh_target_col in dh_df.columns else np.zeros(len(dh_df))
    dh_ore_thickness = dh_df['total_mineralized'].values if 'total_mineralized' in dh_df.columns else np.zeros(len(dh_df))

    # ── 特征列: 排除 ID、坐标、bool 和所有标签派生量 ──
    exclude = {'hole_id', 'mining_area', '_lith_class', *spatial_columns}
    feature_names = [c for c in dh_df.columns
                     if c not in exclude
                     and not _is_label_derived_feature(c, target_column)
                     and pd.api.types.is_numeric_dtype(dh_df[c].dtype)
                     and not pd.api.types.is_bool_dtype(dh_df[c].dtype)]

    invalid_features = []
    for col in feature_names:
        if (col in spatial_columns or _is_label_derived_feature(col, target_column)
                or not pd.api.types.is_numeric_dtype(dh_df[col].dtype)
                or pd.api.types.is_bool_dtype(dh_df[col].dtype)):
            invalid_features.append(col)
    aspnn_role_hits = [c for c in feature_names if c.startswith('aspnn_')
                       and not any(c.startswith(f'{allowed}_')
                                   for allowed in aspnn_cols)]
    if invalid_features or aspnn_role_hits:
        raise RuntimeError(
            f'钻孔级特征契约违规: {sorted(set(invalid_features + aspnn_role_hits))}')

    print(f"  钻孔聚合: {len(hole_groups)} 口钻孔, {len(feature_names)} 个特征")
    print(f"    含矿孔: {int(dh_target.sum())}/{len(dh_target)} "
          f"({dh_target.mean()*100:.1f}%)")
    positive_thickness = dh_ore_thickness[dh_ore_thickness > 0]
    mean_positive_thickness = (float(positive_thickness.mean())
                               if len(positive_thickness) else 0.0)
    print(f"    平均矿化厚度: {mean_positive_thickness:.2f}m (含矿孔)")

    return dh_df, dh_target, dh_ore_thickness, feature_names


# ==============================================================================
# 钻孔级 GNNWR 模型
# ==============================================================================

class DrillholeGNNWR(nn.Module):
    """
    钻孔级 GNNWR: 空间可变加权回归。

    输入: 钻孔聚合特征 + 空间坐标
    输出: 钻孔前景概率 [0, 1]
    """

    def __init__(self, n_features, spatial_dim=3, dense_layers=None, drop_out=0.2):
        super(DrillholeGNNWR, self).__init__()
        self.n_features = n_features
        self.spatial_dim = spatial_dim

        from .networks import SpatialWeightNetwork
        self.spatial_weight_net = SpatialWeightNetwork(
            spatial_dim=spatial_dim,
            n_coefficients=n_features + 1,
            dense_layers=dense_layers or [32, 16],
            drop_out=drop_out,
            activate_func=nn.PReLU(init=0.1),
            batch_norm=True,
        )

        # 特征增强: 非线性变换；回归前投影回原始特征维度，
        # 以便与空间权重网络输出的 n_features 个系数逐项相乘。
        encoded_dim = max(32, n_features)
        self.feature_encoder = nn.Sequential(
            nn.Linear(n_features, encoded_dim),
            nn.LayerNorm(encoded_dim),
            nn.PReLU(),
            nn.Dropout(drop_out),
            nn.Linear(encoded_dim, n_features),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    m.bias.data.fill_(0)

    def forward(self, x, spatial_coords, return_logits=False):
        B = x.size(0)
        weights = self.spatial_weight_net(spatial_coords)  # (B, n_features+1)
        w = weights[:, :self.n_features]
        b = weights[:, self.n_features:self.n_features + 1]

        x_enhanced = self.feature_encoder(x)
        logits = (x_enhanced * w).sum(dim=1, keepdim=True) + b

        if return_logits:
            return logits
        return torch.sigmoid(logits)


# ==============================================================================
# 数据集
# ==============================================================================

class DrillholeDataset(Dataset):
    """钻孔级数据集."""

    def __init__(self, dh_df, feature_names, target, spatial_columns,
                 scale_fn='standard_scale', preprocessing=None):
        self.feature_names = list(feature_names)
        self.spatial_columns = list(spatial_columns)
        self.scale_fn = scale_fn

        X = dh_df[feature_names].astype(np.float32).values
        S = dh_df[spatial_columns].astype(np.float32).values
        y = np.asarray(target, dtype=np.float32).reshape(-1, 1)

        # 训练集拟合并冻结缺失值与缩放参数；其他 split 只 transform。
        if preprocessing is None:
            x_fill = np.nanmedian(X, axis=0)
            s_fill = np.nanmedian(S, axis=0)
            x_fill = np.nan_to_num(x_fill, nan=0.0)
            s_fill = np.nan_to_num(s_fill, nan=0.0)
            X = np.where(np.isfinite(X), X, x_fill)
            S = np.where(np.isfinite(S), S, s_fill)
            self.preprocessing = {
                'version': 2, 'fit_source': 'train', 'scale_fn': scale_fn,
                'x_fill': x_fill, 's_fill': s_fill,
            }
            if scale_fn == 'standard_scale':
                self.preprocessing.update({
                    'x_offset': X.mean(axis=0), 'x_scale': X.std(axis=0) + 1e-8,
                    's_offset': S.mean(axis=0), 's_scale': S.std(axis=0) + 1e-8,
                })
            elif scale_fn == 'minmax_scale':
                x_min, x_max = X.min(axis=0), X.max(axis=0)
                s_min, s_max = S.min(axis=0), S.max(axis=0)
                self.preprocessing.update({
                    'x_offset': x_min, 'x_scale': x_max - x_min + 1e-8,
                    's_offset': s_min, 's_scale': s_max - s_min + 1e-8,
                })
            else:
                self.preprocessing.update({
                    'x_offset': np.zeros(X.shape[1]), 'x_scale': np.ones(X.shape[1]),
                    's_offset': np.zeros(S.shape[1]), 's_scale': np.ones(S.shape[1]),
                })
        else:
            self.preprocessing = preprocessing
            X = np.where(np.isfinite(X), X, preprocessing['x_fill'])
            S = np.where(np.isfinite(S), S, preprocessing['s_fill'])

        self.x_mean = np.asarray(self.preprocessing['x_offset'])
        self.x_std = np.asarray(self.preprocessing['x_scale'])
        self.s_mean = np.asarray(self.preprocessing['s_offset'])
        self.s_std = np.asarray(self.preprocessing['s_scale'])
        self.X = (X - self.x_mean) / self.x_std
        self.spatial = (S - self.s_mean) / self.s_std

        self.y = y
        self.n_samples = len(y)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.spatial[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )

    def apply_scale_to_new(self, df):
        """对新数据应用相同缩放."""
        X = df[self.feature_names].astype(np.float32).values
        S = df[self.spatial_columns].astype(np.float32).values
        X = np.where(np.isfinite(X), X, self.preprocessing['x_fill'])
        S = np.where(np.isfinite(S), S, self.preprocessing['s_fill'])
        return ((X - self.x_mean) / self.x_std,
                (S - self.s_mean) / self.s_std)


# ==============================================================================
# 训练器
# ==============================================================================

class DrillholeGNNWRTrainer:
    """钻孔级 GNNWR 训练器."""

    def __init__(self, model, device=None, lr=5e-3, weight_decay=1e-3,
                 model_save_dir='./checkpoints/drillhole_gnnwr'):
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=15, min_lr=1e-5)
        self.criterion = nn.BCEWithLogitsLoss()
        self.model_save_dir = model_save_dir
        os.makedirs(self.model_save_dir, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.best_val_auc = -np.inf
        self.best_epoch = -1
        self.best_state = None

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        for x, s, y in loader:
            x, s, y = x.to(self.device), s.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(x, s, return_logits=True)
            loss = self.criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item() * x.size(0)
        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def validate_epoch(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_preds, all_y = [], []
        for x, s, y in loader:
            x, s, y = x.to(self.device), s.to(self.device), y.to(self.device)
            logits = self.model(x, s, return_logits=True)
            loss = self.criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_y.append(y.cpu().numpy())
        avg_loss = total_loss / len(loader.dataset)
        yv = np.concatenate(all_y).flatten()
        pv = np.concatenate(all_preds).flatten()
        auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
        return avg_loss, auc, pv, yv

    def train(self, train_loader, val_loader, n_epochs=200, early_stop=40, print_freq=20):
        for epoch in range(n_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_auc, _, _ = self.validate_epoch(val_loader)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self.best_epoch = epoch
                self.best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self.model.state_dict().items()
                }
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.best_state,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'best_epoch': self.best_epoch,
                    'best_val_auc': self.best_val_auc,
                }, os.path.join(self.model_save_dir, 'best_model.pt'))

            self.scheduler.step(val_auc)

            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_epoch': self.best_epoch,
                'best_val_auc': self.best_val_auc,
            }, os.path.join(self.model_save_dir, 'last_model.pt'))

            if epoch % print_freq == 0 or epoch == n_epochs - 1:
                print(f"    Epoch {epoch+1}/{n_epochs} | "
                      f"Train={train_loss:.4f} Val={val_loss:.4f} AUC={val_auc:.4f}")

            if epoch - self.best_epoch >= early_stop:
                print(f"    Early stop at epoch {epoch+1}")
                break

        self.restore_best_model()
        return {
            'best_epoch': self.best_epoch,
            'best_epoch_number': self.best_epoch + 1,
            'best_val_auc': self.best_val_auc,
            'best_checkpoint': os.path.join(self.model_save_dir, 'best_model.pt'),
            'last_checkpoint': os.path.join(self.model_save_dir, 'last_model.pt'),
        }

    def restore_best_model(self):
        """恢复 validation AUC 最优 epoch 的内存快照。"""
        if self.best_state is None or self.best_epoch < 0:
            raise RuntimeError('钻孔级 GNNWR 没有可恢复的 validation 最佳模型')
        self.model.load_state_dict(self.best_state)
        self.model.to(self.device)

    @torch.no_grad()
    def predict(self, loader):
        self.model.eval()
        preds = []
        for x, s, _ in loader:
            x, s = x.to(self.device), s.to(self.device)
            preds.append(self.model(x, s).cpu().numpy())
        return np.concatenate(preds).flatten()


# ==============================================================================
# 主流程
# ==============================================================================

class DrillholeGNNWRPipeline:
    """
    钻孔级 GNNWR 完整流程。

    用法:
      pipeline = DrillholeGNNWRPipeline(
          df, feature_columns, spatial_columns, target_column)
      pipeline.build_dataset(bridge=bridge)
      results = pipeline.train_and_evaluate()
      pipeline.print_comparison(segment_results)
    """

    def __init__(self, df, feature_columns, spatial_columns=('x', 'y', 'z'),
                 target_column='target', split_info=None):
        self.df = df
        self.feature_columns = list(feature_columns)
        self.spatial_columns = list(spatial_columns)
        self.target_column = target_column
        self.split_info = split_info
        self.dh_df = None
        self.dh_target = None
        self.dh_ore_thickness = None
        self.dh_feature_names = None
        self.trainer = None
        self.results = {}

    def build_dataset(self, bridge=None, area_list=None):
        """
        聚合钻孔特征, 构建训练/验证/测试集。

        参数:
          bridge: VoxelToTabularBridge (可选, 注入 ASPNN 各向异性)
          area_list: 矿区列表
        """
        # ── ASPNN 增强 ──
        df_work = self.df.copy()
        aspnn_cols = []
        if bridge is not None:
            from .voxel_prediction import VoxelToTabularBridge
            if isinstance(bridge, VoxelToTabularBridge):
                # 对每个矿区采样 ASPNN 特征
                for area_key in (area_list or []):
                    area_mask = df_work.get('mining_area', None) == area_key \
                        if 'mining_area' in df_work.columns else np.ones(len(df_work), dtype=bool)
                    if area_mask.sum() == 0:
                        continue
                    pts = df_work.loc[area_mask,
                                      list(self.spatial_columns)].values.astype(np.float64)
                    aniso = bridge.sample_aniso_at_points(pts, area_key)
                    prosp = bridge.sample_prospect_at_points(pts, area_key)
                    for k, v in aniso.items():
                        df_work.loc[area_mask, k] = v.astype(np.float32)
                    df_work.loc[area_mask, 'aspnn_prospect'] = prosp.astype(np.float32)
                aspnn_cols = _select_aspnn_numeric_columns(df_work.columns)
                print(f"  已注入 {len(aspnn_cols)} 列 ASPNN 数值条件特征")

        # ── 聚合 ──
        self.dh_df, self.dh_target, self.dh_ore_thickness, self.dh_feature_names = \
            aggregate_drillhole_features(
                df_work, self.feature_columns, self.spatial_columns,
                self.target_column, aspnn_cols=aspnn_cols)

        return self

    def train_and_evaluate(self, n_epochs=200, early_stop=40, lr=5e-3, weight_decay=1e-3,
                            dense_layers=None, seed=42):
        """
        训练并评估钻孔级 GNNWR。

        返回:
          dict: 包含模型、指标、预测值
        """
        dh_df = self.dh_df
        split_info = self.split_info

        # ── 划分 ──
        rng = np.random.default_rng(seed)
        hole_ids = dh_df['hole_id'].values
        n = len(hole_ids)
        idx = rng.permutation(n)

        if split_info is not None:
            from .datasets import make_hole_key_series, normalize_split_info
            normalized_split = normalize_split_info(dh_df, split_info)
            hole_keys = make_hole_key_series(dh_df).tolist()
            train_holes = normalized_split['train_holes']
            val_holes = normalized_split['val_holes']
            test_holes = normalized_split['test_holes']
            train_idx = np.array([i for i, key in enumerate(hole_keys)
                                  if key in train_holes])
            val_idx = np.array([i for i, key in enumerate(hole_keys)
                                if key in val_holes])
            test_idx = np.array([i for i, key in enumerate(hole_keys)
                                 if key in test_holes])
        else:
            n_test = max(1, int(0.2 * n))
            n_val = max(1, int(0.1 * n))
            test_idx = idx[:n_test]
            val_idx = idx[n_test:n_test + n_val]
            train_idx = idx[n_test + n_val:]

        train_df = dh_df.iloc[train_idx].reset_index(drop=True)
        val_df = dh_df.iloc[val_idx].reset_index(drop=True)
        test_df = dh_df.iloc[test_idx].reset_index(drop=True)

        if len(val_df) == 0:
            from .datasets import holdout_validation_by_hole_key
            train_df, val_df, heldout = holdout_validation_by_hole_key(
                train_df, valid_ratio=0.2, seed=seed)
            if len(train_df) == 0 or len(val_df) == 0:
                raise RuntimeError('钻孔级 GNNWR 无法建立独立 validation 钻孔')
            validation_origin = 'train_hole_holdout'
            print(f"  验证集为空，从训练集按复合钻孔键留出 {len(heldout)} 孔")
        else:
            validation_origin = 'configured'
        test_available = len(test_df) > 0

        id_cols = [c for c in ('mining_area', 'hole_id') if c in dh_df.columns]
        target_lookup = dh_df[id_cols].copy()
        target_lookup['_target'] = self.dh_target
        merge_cols = id_cols
        train_df = train_df.merge(target_lookup, on=merge_cols, how='left')
        val_df = val_df.merge(target_lookup, on=merge_cols, how='left')
        if test_available:
            test_df = test_df.merge(target_lookup, on=merge_cols, how='left')
        train_y = train_df.pop('_target').to_numpy(dtype=int)
        val_y = val_df.pop('_target').to_numpy(dtype=int)
        test_y = (test_df.pop('_target').to_numpy(dtype=int)
                  if test_available else np.array([], dtype=int))

        spatial_cols = [c for c in self.spatial_columns if c in dh_df.columns]
        if not spatial_cols:
            spatial_cols = ['x', 'y', 'z']

        train_ds = DrillholeDataset(train_df, self.dh_feature_names, train_y, spatial_cols)
        val_ds = DrillholeDataset(
            val_df, self.dh_feature_names, val_y, spatial_cols,
            preprocessing=train_ds.preprocessing)
        test_ds = (DrillholeDataset(
            test_df, self.dh_feature_names, test_y, spatial_cols,
            preprocessing=train_ds.preprocessing)
                   if test_available else None)

        # 对 val/test 应用训练集缩放
        vX, vS = train_ds.apply_scale_to_new(val_df)
        val_ds.X, val_ds.spatial = vX, vS
        if test_available:
            tX, tS = train_ds.apply_scale_to_new(test_df)
            test_ds.X, test_ds.spatial = tX, tS

        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
        test_loader = (DataLoader(test_ds, batch_size=32, shuffle=False)
                       if test_available else None)

        # ── 模型 ──
        spatial_dim = len(spatial_cols)
        model = DrillholeGNNWR(
            n_features=len(self.dh_feature_names),
            spatial_dim=spatial_dim,
            dense_layers=dense_layers,
        )

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.trainer = DrillholeGNNWRTrainer(
            model, device=device, lr=lr, weight_decay=weight_decay)

        print(f"\n  === 钻孔级 GNNWR 训练 ===")
        print(f"    训练: {len(train_ds)} 孔, 验证: {len(val_ds)} 孔, "
              f"测试: {len(test_ds) if test_ds is not None else 0} 孔")
        print(f"    特征: {len(self.dh_feature_names)}, 空间: {spatial_dim}D")
        test_rate = f'{test_y.mean():.1%}' if test_available else 'N/A'
        print(f"    正样本率 — 训练: {train_y.mean():.1%}, "
              f"验证: {val_y.mean():.1%}, 测试: {test_rate}")

        history = self.trainer.train(train_loader, val_loader,
                                      n_epochs=n_epochs, early_stop=early_stop)

        # ── validation 阈值校准；test 仅使用冻结阈值评价 ──
        val_preds = self.trainer.predict(val_loader)
        best_t, best_val_f1 = 0.5, 0.0
        threshold_status = 'uncalibrated_validation'
        if len(np.unique(val_y)) > 1:
            for t in np.arange(0.1, 0.91, 0.02):
                f1 = f1_score(
                    val_y, (val_preds >= t).astype(int), zero_division=0)
                if f1 > best_val_f1:
                    best_val_f1, best_t = f1, float(t)
            threshold_status = 'calibrated'

        test_preds = (self.trainer.predict(test_loader)
                      if test_available else np.array([], dtype=np.float32))
        test_auc = (roc_auc_score(test_y, test_preds)
                    if test_available and len(np.unique(test_y)) > 1 else np.nan)
        if test_available:
            yb = (test_preds >= best_t).astype(int)
            test_f1 = f1_score(test_y, yb, zero_division=0)
            precision = precision_score(test_y, yb, zero_division=0)
            recall = recall_score(test_y, yb, zero_division=0)
        else:
            test_f1 = precision = recall = np.nan

        from .datasets import make_hole_key_series
        val_hole_keys = make_hole_key_series(val_df).tolist()
        test_hole_keys = (make_hole_key_series(test_df).tolist()
                          if test_available else [])
        self.results = {
            'model': model,
            'trainer': self.trainer,
            'history': history,
            'best_epoch': history['best_epoch'],
            'best_epoch_number': history['best_epoch_number'],
            'validation_preds': val_preds,
            'validation_y': val_y,
            'validation_hole_keys': val_hole_keys,
            'validation_origin': validation_origin,
            'calibrated_threshold': best_t,
            'threshold_selection_split': 'validation',
            'threshold_status': threshold_status,
            'test_available': test_available,
            'evaluation_split': 'test' if test_available else None,
            'test_auc': test_auc if test_available else None,
            'test_f1': test_f1 if test_available else None,
            'test_precision': precision if test_available else None,
            'test_recall': recall if test_available else None,
            'best_threshold': best_t,
            'test_preds': test_preds if test_available else None,
            'test_y': test_y if test_available else None,
            'test_hole_ids': (test_df['hole_id'].values
                              if test_available else np.array([], dtype=object)),
            'test_mining_areas': ((test_df['mining_area'].values
                                   if 'mining_area' in test_df.columns
                                   else np.array([None] * len(test_df)))
                                  if test_available else np.array([], dtype=object)),
            'test_hole_keys': test_hole_keys,
            'dh_feature_names': self.dh_feature_names,
            'spatial_columns': spatial_cols,
            'preprocessing': train_ds.preprocessing,
            'test_df': test_df.copy() if test_available else None,
        }

        print(f"\n  === 钻孔级 GNNWR 结果 ===")
        print(f"    validation阈值={best_t:.2f} ({threshold_status}), "
              f"best_epoch={history['best_epoch_number']}")
        if test_available:
            print(f"    独立测试 AUC={test_auc:.4f} F1={test_f1:.4f} "
                  f"Prec={precision:.4f} Rec={recall:.4f}")
        else:
            print("    无独立测试集，不报告 test metrics")

        # 按矿区分开评估
        if test_available and 'mining_area' in test_df.columns:
            for area in sorted(test_df['mining_area'].dropna().unique()):
                a_mask = test_df['mining_area'] == area
                a_idx = np.where(a_mask.values)[0]
                if len(a_idx) < 2:
                    continue
                ay = test_y[a_idx]
                ap = test_preds[a_idx]
                a_auc = roc_auc_score(ay, ap) if len(np.unique(ay)) > 1 else 0.5
                ayb = (ap >= best_t).astype(int)
                a_f1 = f1_score(ay, ayb, zero_division=0)
                print(f"      矿区{area}: AUC={a_auc:.4f} F1={a_f1:.4f} "
                      f"({int(ay.sum())}/{len(ay)} 含矿)")

        return self.results

    def compare_with_segment_gnnwr(self, segment_results, save_dir='./figure/drillhole_gnnwr'):
        """
        与 per-segment GNNWR 结果对比。

        参数:
          segment_results: run_final_training_and_viz 返回的 all_area_results
          save_dir: 对比图保存目录
        """
        os.makedirs(save_dir, exist_ok=True)

        print(f"\n  === 钻孔级 vs Segment级 GNNWR 对比 ===")

        # 聚合 segment 预测到钻孔级
        for area_key, r in segment_results.items():
            if r.get('skipped'):
                continue
            test_df_viz = r.get('test_df_viz')
            if test_df_viz is None:
                continue

            # segment 预测 → 钻孔级均值
            if 'hole_id' in test_df_viz.columns and 'prediction' in test_df_viz.columns:
                group_cols = (['mining_area', 'hole_id']
                              if 'mining_area' in test_df_viz.columns
                              else ['hole_id'])
                seg_dh = test_df_viz.groupby(group_cols)['prediction'].mean()
                seg_dh_max = test_df_viz.groupby(group_cols)['prediction'].max()

                if 'target' in test_df_viz.columns or self.target_column in test_df_viz.columns:
                    tcol = self.target_column if self.target_column in test_df_viz.columns else 'target'
                    seg_dh_target = test_df_viz.groupby(group_cols)[tcol].max()
                    if len(group_cols) == 1:
                        seg_dh.index = [(None, h) for h in seg_dh.index]
                        seg_dh_target.index = [(None, h) for h in seg_dh_target.index]

                    result_keys = self.results['test_hole_keys']
                    common_holes = set(seg_dh.index) & set(result_keys)
                    if len(common_holes) < 3:
                        continue

                    ch = sorted(common_holes)
                    seg_p = np.array([seg_dh[h] for h in ch])
                    seg_ym = np.array([seg_dh_target[h] for h in ch])
                    result_index = {key: i for i, key in enumerate(result_keys)}
                    dh_p = np.array([
                        self.results['test_preds'][result_index[h]]
                        for h in ch])
                    dh_y = np.array([
                        self.results['test_y'][result_index[h]]
                        for h in ch])

                    seg_auc = roc_auc_score(seg_ym, seg_p) if len(np.unique(seg_ym)) > 1 else 0.5
                    dh_auc = roc_auc_score(dh_y, dh_p) if len(np.unique(dh_y)) > 1 else 0.5

                    print(f"\n    矿区{area_key} ({len(ch)} 孔共有):")
                    print(f"      Segment-GNNWR drillhole AUC: {seg_auc:.4f}")
                    print(f"      Drillhole-GNNWR AUC:         {dh_auc:.4f}")
                    print(f"      差异: {dh_auc - seg_auc:+.4f}")

        return self

    def generate_figures(self, save_dir='./figure/drillhole_gnnwr',
                           segment_results=None):
        """
        生成钻孔级 GNNWR 可视化图表。

        输出:
          - prediction_map.png: 钻孔空间分布 (预测 vs 真值)
          - prediction_scatter.png: 预测概率 vs 真值散点
          - roc_curve.png: ROC 曲线
          - feature_importance.png: 特征权重空间分布
          - segment_comparison.png: 与 segment 级对比 (需提供 segment_results)
        """
        os.makedirs(save_dir, exist_ok=True)
        r = self.results
        if not r.get('test_available', False):
            print("  无独立测试集，跳过钻孔级正式测试图")
            return save_dir
        test_preds = r['test_preds']
        test_y = r['test_y']
        hole_ids = r['test_hole_ids']
        hole_keys = r['test_hole_keys']

        # 获取坐标
        key_to_row = {}
        for _, row in self.dh_df.iterrows():
            key = (row.get('mining_area', None), row['hole_id'])
            key_to_row[key] = row
        xs = np.array([key_to_row[key]['x'] if key in key_to_row else 0
                       for key in hole_keys])
        ys = np.array([key_to_row[key]['y'] if key in key_to_row else 0
                       for key in hole_keys])
        area_labels = None
        if 'mining_area' in self.dh_df.columns:
            area_labels = np.array([key[0] for key in hole_keys])

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
        from sklearn.metrics import roc_curve, auc

        # ── 图1: 预测概率空间分布 ──
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        # 左: 真值
        sc0 = axes[0].scatter(xs, ys, c=test_y, cmap='RdYlGn', s=80,
                               edgecolors='black', linewidth=0.5, vmin=0, vmax=1)
        axes[0].set_title('True Ore Status', fontsize=13)
        axes[0].set_xlabel('X'); axes[0].set_ylabel('Y')
        axes[0].ticklabel_format(style='plain', axis='both', useOffset=False)
        axes[0].set_aspect('equal')
        cbar0 = plt.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04)
        cbar0.set_label('Has Ore', fontsize=10)
        # 右: 预测
        sc1 = axes[1].scatter(xs, ys, c=test_preds, cmap='YlOrRd', s=80,
                               edgecolors='black', linewidth=0.5, vmin=0, vmax=1)
        _auc_val = r['test_auc']
        axes[1].set_title(f'Drillhole GNNWR Prediction (AUC={_auc_val:.3f})',
                          fontsize=13)
        axes[1].set_xlabel('X'); axes[1].set_ylabel('Y')
        axes[1].ticklabel_format(style='plain', axis='both', useOffset=False)
        axes[1].set_aspect('equal')
        cbar1 = plt.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)
        cbar1.set_label('Probability', fontsize=10)
        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, 'prediction_map.png'), dpi=150)
        plt.close(fig)

        # ── 图2: 预测 vs 真值散点 ──
        fig, ax = plt.subplots(figsize=(8, 7))
        colors = ['#2ecc71' if y == 0 else '#e74c3c' for y in test_y]
        ax.scatter(range(len(test_y)), test_preds, c=colors, s=60,
                   edgecolors='black', linewidth=0.3, alpha=0.85)
        ax.axhline(y=r['best_threshold'], color='orange', linestyle='--', linewidth=1.5,
                    label=f"Best threshold = {r['best_threshold']:.2f}")
        for i, (y, p) in enumerate(zip(test_y, test_preds)):
            if (y == 1 and p < r['best_threshold']) or (y == 0 and p >= r['best_threshold']):
                ax.annotate(hole_ids[i], (i, p), fontsize=5, rotation=45,
                            textcoords="offset points", xytext=(0, 8), ha='center')
        ax.set_xlabel('Drillhole Index', fontsize=12)
        ax.set_ylabel('Predicted Probability', fontsize=12)
        ax.set_title(f'Drillhole GNNWR Predictions\n'
                     f'AUC={r["test_auc"]:.4f} F1={r["test_f1"]:.4f} '
                     f'Prec={r["test_precision"]:.4f} Rec={r["test_recall"]:.4f}',
                     fontsize=13)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, 'prediction_scatter.png'), dpi=150)
        plt.close(fig)

        # ── 图3: ROC 曲线 ──
        fig, ax = plt.subplots(figsize=(7, 7))
        if len(np.unique(test_y)) > 1:
            fpr, tpr, _ = roc_curve(test_y, test_preds)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'DH-GNNWR (AUC={roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve — Drillhole GNNWR', fontsize=13)
        ax.legend(fontsize=11)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=150)
        plt.close(fig)

        # ── 图4: held-out permutation importance ──
        try:
            test_df = r.get('test_df')
            preprocessing = r.get('preprocessing')
            if test_df is None or preprocessing is None or len(np.unique(test_y)) < 2:
                raise ValueError('无独立双类别 test split，跳过 permutation importance')
            model = r['model']
            spatial_cols = r['spatial_columns']
            ds_tmp = DrillholeDataset(
                test_df, self.dh_feature_names, test_y, spatial_cols,
                preprocessing=preprocessing)
            device = next(model.parameters()).device
            X = np.asarray(ds_tmp.X, dtype=np.float32)
            S = torch.tensor(ds_tmp.spatial, dtype=torch.float32, device=device)
            model.eval()

            def _predict_from_x(x_values):
                with torch.no_grad():
                    x_tensor = torch.tensor(
                        x_values, dtype=torch.float32, device=device)
                    return model(x_tensor, S).detach().cpu().numpy().reshape(-1)

            baseline_auc = roc_auc_score(test_y, _predict_from_x(X))
            rng = np.random.RandomState(42)
            n_repeats = 5
            importances = np.zeros(len(self.dh_feature_names), dtype=np.float64)
            for feature_idx in range(len(self.dh_feature_names)):
                drops = []
                for _ in range(n_repeats):
                    permuted = X.copy()
                    permuted[:, feature_idx] = rng.permutation(permuted[:, feature_idx])
                    drops.append(baseline_auc - roc_auc_score(
                        test_y, _predict_from_x(permuted)))
                importances[feature_idx] = np.mean(drops)

            top_n = min(15, len(importances))
            top_idx = np.argsort(-importances)[:top_n]
            top_names = [self.dh_feature_names[i] for i in top_idx]
            top_vals = importances[top_idx]
            r['permutation_importance'] = {
                'split': 'test', 'metric': 'auc_drop', 'n_repeats': n_repeats,
                'baseline_auc': float(baseline_auc),
                'feature_names': list(self.dh_feature_names),
                'values': importances,
            }

            fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.35)))
            ax.barh(range(top_n), top_vals[::-1], color='#2563EB',
                    edgecolor='white', linewidth=2)
            ax.set_yticks(range(top_n))
            ax.set_yticklabels(top_names[::-1], fontsize=9)
            ax.set_xlabel('Mean held-out AUC decrease', fontsize=11)
            ax.set_title('Drillhole GNNWR — Test Permutation Importance', fontsize=13)
            ax.axvline(x=0.0, color='#64748B', linewidth=1)
            ax.grid(axis='x', alpha=0.18)
            plt.tight_layout()
            fig.savefig(os.path.join(save_dir, 'feature_importance.png'), dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"  permutation importance 图跳过: {e}")

        # ── 图5: 与 segment GNNWR 对比 ──
        if segment_results is not None:
            self._plot_comparison(segment_results, save_dir)

        print(f"  钻孔级 GNNWR 图表 → {save_dir}/")
        return save_dir

    def _plot_comparison(self, segment_results, save_dir):
        """绘制钻孔级 vs segment 级对比图."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        area_aucs_dh, area_aucs_seg, area_labels_plot = [], [], []

        for area_key, r in segment_results.items():
            if r.get('skipped'):
                continue
            test_df_viz = r.get('test_df_viz')
            if test_df_viz is None or 'hole_id' not in test_df_viz.columns:
                continue
            if 'prediction' not in test_df_viz.columns:
                continue

            tcol = self.target_column if self.target_column in test_df_viz.columns else 'target'
            if tcol not in test_df_viz.columns:
                continue

            group_cols = (['mining_area', 'hole_id']
                          if 'mining_area' in test_df_viz.columns
                          else ['hole_id'])
            seg_dh = test_df_viz.groupby(group_cols)['prediction'].mean()
            seg_dh_target = test_df_viz.groupby(group_cols)[tcol].max()
            if len(group_cols) == 1:
                seg_dh.index = [(None, h) for h in seg_dh.index]
                seg_dh_target.index = [(None, h) for h in seg_dh_target.index]

            common = set(seg_dh.index) & set(self.results['test_hole_keys'])
            if len(common) < 3:
                continue

            ch = sorted(common)
            seg_p = np.array([seg_dh[h] for h in ch])
            seg_y = np.array([seg_dh_target[h] for h in ch])
            idx_map = {key: i for i, key in enumerate(self.results['test_hole_keys'])}
            dh_p = np.array([self.results['test_preds'][idx_map[h]] for h in ch])
            dh_y = np.array([self.results['test_y'][idx_map[h]] for h in ch])

            # 散点: segment vs drillhole
            axes[0].scatter(seg_p, dh_p, alpha=0.7, s=40,
                            edgecolors='black', linewidth=0.3,
                            label=f'Area {area_key} (n={len(ch)})')
            axes[0].plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.4)

            seg_auc = roc_auc_score(seg_y, seg_p) if len(np.unique(seg_y)) > 1 else 0.5
            dh_auc = roc_auc_score(dh_y, dh_p) if len(np.unique(dh_y)) > 1 else 0.5
            area_aucs_seg.append(seg_auc)
            area_aucs_dh.append(dh_auc)
            area_labels_plot.append(f'A{area_key}')

        axes[0].set_xlabel('Segment-GNNWR Probability', fontsize=11)
        axes[0].set_ylabel('Drillhole-GNNWR Probability', fontsize=11)
        axes[0].set_title('Per-Hole Prediction Comparison', fontsize=12)
        axes[0].legend(fontsize=8)
        axes[0].set_xlim(-0.02, 1.02); axes[0].set_ylim(-0.02, 1.02)
        axes[0].set_aspect('equal')
        axes[0].grid(True, alpha=0.3)

        # 柱状图: AUC 对比
        if area_labels_plot:
            x = np.arange(len(area_labels_plot))
            w = 0.35
            axes[1].bar(x - w/2, area_aucs_seg, w, label='Segment-GNNWR',
                         color='#3498db', edgecolor='black', linewidth=0.3)
            axes[1].bar(x + w/2, area_aucs_dh, w, label='Drillhole-GNNWR',
                         color='#e74c3c', edgecolor='black', linewidth=0.3)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(area_labels_plot)
            axes[1].set_ylabel('AUC', fontsize=11)
            axes[1].set_title('AUC Comparison by Area', fontsize=12)
            axes[1].legend(fontsize=9)
            axes[1].set_ylim(0, 1.05)
            axes[1].grid(True, alpha=0.3, axis='y')

            # 差异柱状图
            diffs = [d - s for d, s in zip(area_aucs_dh, area_aucs_seg)]
            colors_bar = ['#27ae60' if d >= 0 else '#e74c3c' for d in diffs]
            axes[2].bar(area_labels_plot, diffs, color=colors_bar,
                         edgecolor='black', linewidth=0.3)
            axes[2].axhline(y=0, color='black', linewidth=0.8)
            axes[2].set_ylabel('AUC Difference (DH - Seg)', fontsize=11)
            axes[2].set_title('AUC Difference by Area', fontsize=12)
            axes[2].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, 'segment_comparison.png'), dpi=150)
        plt.close(fig)

    def export_results(self, save_path='./figure/drillhole_gnnwr_results.csv'):
        """导出钻孔级预测结果."""
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        export = pd.DataFrame({
            'mining_area': self.results['test_mining_areas'],
            'hole_id': self.results['test_hole_ids'],
            'drillhole_gnnwr_prob': (self.results['test_preds']
                                     if self.results['test_preds'] is not None
                                     else np.array([], dtype=np.float32)),
            'true_has_ore': (self.results['test_y']
                             if self.results['test_y'] is not None
                             else np.array([], dtype=np.float32)),
        })
        export['calibrated_threshold'] = self.results['calibrated_threshold']
        export['threshold_selection_split'] = 'validation'
        export['evaluation_split'] = self.results['evaluation_split']
        export['test_available'] = self.results['test_available']
        export.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"  钻孔级预测已导出: {save_path}")
        return save_path


# ==============================================================================
# 便捷入口
# ==============================================================================

def run_drillhole_gnnwr(df, feature_columns, spatial_columns=('x', 'y', 'z'),
                         target_column='target', split_info=None, bridge=None,
                         area_list=None, save_dir='./figure/drillhole_gnnwr'):
    """
    一键运行钻孔级 GNNWR 完整流程 (用于与 segment 级对比)。

    返回:
      results: dict
    """
    if os.environ.get('ACAWLR_OPTIONAL_DIAGNOSTICS', '0').strip().lower() not in {'1', 'true', 'yes'}:
        print("  [DrillholeGNNWR] optional diagnostics disabled; skip")
        return {}, None
    pipeline = DrillholeGNNWRPipeline(
        df, feature_columns, spatial_columns, target_column, split_info=split_info)
    pipeline.build_dataset(bridge=bridge, area_list=area_list)
    results = pipeline.train_and_evaluate()
    pipeline.generate_figures(save_dir=save_dir)
    pipeline.export_results(os.path.join(save_dir, 'drillhole_gnnwr_results.csv'))
    return results, pipeline
