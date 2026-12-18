"""Archive only explicitly superseded display products, never source data."""

import json
import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4


SUPERSEDED_FIGURES = (
    'prospect_2d_geology_constrained.png',
    'prospect_2d_geology_prediction_overlay.png',
    'prospect_2d_prediction_candidates.png',
    'prospect_2d_voxel_component_id.png',
    'prospect_2d_voxel_connected_area_weighted.png',
    'prospect_2d_voxel_full_domain_exploratory.png',
    'prospect_2d_voxel_holes.png',
    'prospect_2d_voxel_peak_depth.png',
    'prospect_2d_voxel_valid_max.png',
    'orebody_isosurface_3d.png',
    'orebody_isosurface_3d_exploratory.png',
    'orebody_isosurface_prediction_candidates.png',
    'voxel_geology_constrained_3d.png',
)


def archive_superseded_figures(directory):
    directory = Path(directory).resolve()
    sources = [directory / name for name in SUPERSEDED_FIGURES
               if (directory / name).is_file() and not (directory / name).is_symlink()]
    if not sources:
        return []
    destination = (directory.parent / '_superseded_figures' / directory.name /
                   (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]))
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for source in sources:
        if source.resolve().parent != directory:
            raise ValueError('Figure archive source must remain within the requested directory')
        backup = destination / source.name
        shutil.copy2(source, backup)
        records.append({'source': str(source), 'backup': str(backup)})
    (destination / 'archive_manifest.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    for source in sources:
        source.unlink()
    return records
