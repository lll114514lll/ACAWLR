"""Back up and publish an independently verified source-mask rebuild bundle."""
import argparse
import json
import shutil
from pathlib import Path

from ACAWLR.standalone.rebuild_current_source_masks import digest


def publish(output, archive, project, backup_name='current_masks_backup_20261120'):
    output, archive, project = [Path(p).resolve() for p in (output, archive, project)]
    manifest = json.loads((output/'rebuild_manifest.json').read_text(encoding='utf-8'))
    verification = json.loads((output/'verification.json').read_text(encoding='utf-8'))
    assert all(a['all_observations_covered'] for a in verification['areas'])
    for path, sha in manifest['inputs']['original_hashes'].items():
        assert digest(path)==sha, f'Input changed before publication: {path}'
    source_files = [Path('ACAWLR/geo_modeling/current_geo_mask.py'),
        Path('ACAWLR/standalone/rebuild_current_source_masks.py'),
        Path('ACAWLR/standalone/finish_current_source_masks.py'), Path(__file__),
        Path('ACAWLR/tests/test_current_source_masks.py'), Path('ACAWLR/tests/test_geology_products.py'),
        Path('ACAWLR/geo_modeling/sheet1_lateral.py'), Path('ACAWLR/voxel_prediction_config.py'),
        Path('ACAWLR/tests/test_sheet1_lateral.py')]
    for source in source_files:
        target = output/'code_snapshot'/source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in ('tests', 'full', 'finish', 'source_grade'):
        source = output.parent/(output.name+f'_{name}.log')
        shutil.copy2(source, output/(name+'.log'))
    # Historical grade input tables were copied to support source-surface
    # sampling; they must never overwrite canonical prediction data.
    products = [p for sub in ('voxel','uranium') for p in (output/sub).rglob('*')
                if p.is_file() and p.name!='predicted_grade.xlsx']
    assert not any('asppn_probability' in p.name for p in products)
    records = []
    for root in (project, archive):
        for source in products:
            relative = source.relative_to(output)
            target = root/relative
            backup = root/backup_name/relative
            old_hash = digest(target) if target.exists() else None
            if target.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                if backup.exists():
                    assert digest(backup)==old_hash, f'Existing backup differs: {backup}'
                else:
                    shutil.copy2(target, backup)
                assert digest(backup)==old_hash
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            new_hash = digest(source)
            assert digest(target)==new_hash
            records.append(dict(target=str(target), bundle_relative=str(relative), sha256=new_hash,
                old_sha256=old_hash, backup=str(backup) if old_hash else None))
    # Confirm training data and authoritative workbook remain byte-identical.
    preserved = {}
    for path, sha in manifest['inputs']['original_hashes'].items():
        if path.endswith(('asppn_probability_inference_raw.npz','predicted_grade.xlsx')) or path==manifest['inputs']['source']:
            assert digest(path)==sha
            preserved[path]=sha
    delivery = dict(canonical_updates=len(records), products_per_destination=len(products),
        backups=backup_name, preserved_inputs=preserved, files=records)
    (output/'delivery_manifest.json').write_text(json.dumps(delivery, ensure_ascii=False, indent=2), encoding='utf-8')
    destination = archive/output.name
    copies=[]
    for source in output.rglob('*'):
        if not source.is_file():
            continue
        target = destination/source.relative_to(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source,target)
        assert digest(source)==digest(target)
        copies.append(dict(relative=str(source.relative_to(output)),sha256=digest(source)))
    text=json.dumps(dict(bundle_files=len(copies),copies=copies,all_copy_hashes_verified=True),ensure_ascii=False,indent=2)
    (output/'archive_copy_verification.json').write_text(text,encoding='utf-8')
    (destination/'archive_copy_verification.json').write_text(text,encoding='utf-8')
    print(json.dumps(dict(canonical_updates=len(records),bundle_files=len(copies)+1,archive=str(destination)),ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--project',type=Path,default=Path('ACAWLR/figure'))
    p.add_argument('--backup-name',default='current_masks_backup_20261120')
    a=p.parse_args()
    publish(a.output,a.archive,a.project,a.backup_name)
