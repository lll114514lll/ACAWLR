import argparse
import hashlib
import json
from pathlib import Path

from docx import Document
import numpy as np
import pandas as pd


def verify(output, chapter, document_output=None):
    output, chapter = Path(output).resolve(), Path(chapter).resolve()
    report = json.loads((output / 'audit.json').read_text(encoding='utf-8'))
    chapter_sha = hashlib.sha256(chapter.read_bytes()).hexdigest()
    if chapter_sha != '7e87bd1c1bbecb989189719fc94e77ddf8f46de58fd642dfa94c77fcb2868505':
        raise ValueError('Original chapter does not match its preexisting fingerprint')
    for source in report['inputs'] + report['archived_inputs_verified']:
        if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Source fingerprint changed: {}'.format(source['path']))
    table = pd.read_csv(output / 'per_orebody.csv')
    ledger = pd.read_csv(output / 'area1/production_voxels.csv')
    with np.load(output / 'area1/continuity_allocation.npz') as saved:
        selected, ids = saved['production_mask'], saved['reporting_group_id']
        indices = np.argwhere(selected)
        assert int(selected.sum()) == len(ledger) == 1410
        np.testing.assert_array_equal(ledger.orebody_id, ids[selected])
        np.testing.assert_array_equal(ledger.group_id, ids[selected])
        np.testing.assert_array_equal(ledger.ambiguous, saved['ambiguous'][selected])
        for position, axis in enumerate('zyx'):
            np.testing.assert_allclose(ledger[axis], saved[axis + '_coords'][indices[:, position]])
        assert int(saved['unanchored'].sum()) == 1
        assert int(saved['unresolved'].sum()) == 2
        assert not np.any(saved['unanchored'] & saved['unresolved'])
        assert not np.any(selected & ~saved['morphology_p060'])
        assert not np.any((ids != 0) & ~selected)
        source_ids = np.unique(saved['morphology_component'][selected & (ids > 0)])
        assert not np.isin(saved['morphology_component'][saved['unanchored']], source_ids).any()
    np.testing.assert_allclose(ledger.metal_t, ledger.predicted_grade_pct / 100 * 2.1 * ledger.cell_volume_m3,
                               rtol=1e-10)
    assert ledger[['x', 'y', 'z']].drop_duplicates().shape[0] == 1410
    assert (ledger.probability >= .82).all()
    for row in table.loc[table.area.eq(1)].itertuples():
        own = ledger.loc[ledger.orebody_id.eq(row.orebody_id)]
        assert len(own) == int(row.production_cells)
        np.testing.assert_allclose(own.metal_t.sum(), row.contained_metal_t, atol=1e-9)
    totals = table.groupby('area').contained_metal_t.sum()
    np.testing.assert_allclose(totals, [5295.724280120339, 220.231938663348], rtol=0, atol=1e-8)
    area2 = table.loc[table.area.eq(2)].sort_values('orebody_id')
    np.testing.assert_allclose(area2.contained_metal_t, [48.60227031548285, 113.3825036379543, 58.24716470991081],
                               rtol=0, atol=1e-9)
    assert area2.production_cells.isna().all()
    document_path = next(output.glob('*.docx'))
    document = Document(document_path)
    assert len(document.tables) == 2
    for area, word_table in enumerate(document.tables, start=1):
        expected = table.loc[table.area.eq(area)].contained_metal_t.tolist() + [totals.loc[area]]
        actual = [float(row.cells[-1].text) for row in word_table.rows[1:]]
        np.testing.assert_allclose(actual, [float('{:.2f}'.format(value)) for value in expected], atol=1e-9)
    if document_output is not None:
        destination = Path(document_output).resolve()
        if destination == chapter or destination.exists():
            raise FileExistsError('Publish to a new document, never overwrite the original chapter')
        destination.write_bytes(document_path.read_bytes())
        assert destination.read_bytes() == document_path.read_bytes()
    else:
        destination = None
    verification = {'status': 'complete', 'area1_cells': 1410, 'area1_total_t': float(totals.loc[1]),
                    'area2_total_t': float(totals.loc[2]), 'all_input_hashes_unchanged': True,
                    'original_chapter_sha256': chapter_sha, 'all_groups_conserve_metal': True,
                    'word_table_values_verified': True, 'word_page_visual_rendering_performed': False,
                    'external_new_document': str(destination) if destination else None}
    (output / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(verification, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chapter', type=Path, required=True)
    parser.add_argument('--document-output', type=Path)
    args = parser.parse_args()
    verify(args.output, args.chapter, args.document_output)


if __name__ == '__main__':
    main()
