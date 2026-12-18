import argparse
import hashlib
import json
from pathlib import Path

from docx import Document
import numpy as np
import pandas as pd

from ACAWLR.standalone.correct_orebody_reporting import verify_sources


def verify(output, chapter, document_output=None):
    output, chapter = Path(output).resolve(), Path(chapter).resolve()
    report = json.loads((output / 'audit.json').read_text(encoding='utf-8'))
    chapter_sha = hashlib.sha256(chapter.read_bytes()).hexdigest()
    if chapter_sha != '7e87bd1c1bbecb989189719fc94e77ddf8f46de58fd642dfa94c77fcb2868505':
        raise ValueError('Original chapter changed from its preexisting fingerprint')
    for source in report['inputs']:
        if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Input changed: {}'.format(source['path']))
    archived_audit = next(source['path'] for source in report['inputs']
                          if source['path'].endswith('archived_orebody_retrace_20261125\\audit.json'))
    archive = json.loads(Path(archived_audit).read_text(encoding='utf-8'))
    verified_archive_sources = verify_sources(archive)
    ledger = pd.read_csv(output / 'segment_ledger.csv')
    segments = pd.read_csv(output / 'segment_audit.csv')
    logs = pd.read_csv(output / 'source_log_records.csv')
    caps = pd.read_csv(output / 'logged_caps.csv')
    summary = pd.read_csv(output / 'summary.csv')
    per_body = pd.read_csv(output / 'per_body.csv')
    area2 = pd.read_csv(output / 'area2_unchanged.csv')
    np.testing.assert_allclose(area2.contained_metal_t.sum(), 220.231938663348, rtol=0, atol=1e-8)
    assert (ledger.fill > 0).all() and (ledger.fill <= 1 + 1e-10).all()
    assert (ledger.top > ledger.bottom).all()
    assert not ledger.duplicated(['threshold', 'row', 'column', 'layer', 'bottom', 'top']).any()
    with np.load(output / 'mineralized_partial_volumes.npz', allow_pickle=False) as saved:
        dx, dy, dz = saved['spacing']
        np.testing.assert_allclose(ledger.volume_m3, (ledger.top - ledger.bottom) * ledger.fill * dx * dy, rtol=1e-10)
        np.testing.assert_allclose(ledger.metal_t, ledger.volume_m3 * 2.1 * ledger.grade_pct / 100, rtol=1e-10)
        assert (ledger.bottom >= saved['z_coords'][ledger.layer] - dz / 2 - 1e-7).all()
        assert (ledger.top <= saved['z_coords'][ledger.layer] + dz / 2 + 1e-7).all()
        for threshold in (.82, .60):
            key = 'p{:03d}'.format(round(threshold * 1000))
            all_rows = ledger.loc[ledger.threshold.eq(threshold)]
            own = all_rows.loc[all_rows.included_in_primary_volume]
            assert (own.probability >= threshold).all()
            shape = saved['fill_' + key].shape
            reconstructed_fill = np.zeros(shape)
            reconstructed_metal = np.zeros(shape)
            indices = tuple(own[name].to_numpy(int) for name in ('layer', 'row', 'column'))
            np.add.at(reconstructed_fill, indices, own.volume_m3.to_numpy() / (dx * dy * dz))
            np.add.at(reconstructed_metal, indices, own.metal_t.to_numpy())
            np.testing.assert_allclose(saved['fill_' + key], reconstructed_fill, atol=1e-12)
            np.testing.assert_allclose(saved['metal_' + key], reconstructed_metal, atol=1e-12)
            assert reconstructed_fill.max() <= 1 + 1e-8
            assert not np.any((reconstructed_fill > 0) & saved['excluded'])
            assert not np.any((reconstructed_fill > 0) & ~saved['selected_' + key])
            row = summary.loc[summary.threshold.eq(threshold)].iloc[0]
            np.testing.assert_allclose([own.volume_m3.sum(), own.metal_t.sum()],
                                       [row.accounted_mineralized_volume_m3, row.metal_t], atol=1e-8)
            np.testing.assert_allclose(row.broad_thin_model_metal_t,
                                       row.metal_t + row.unconstrained_extrapolation_not_in_primary_t, atol=1e-8)
            np.testing.assert_allclose(row.metal_t,
                                       row.logged_column_model_metal_t + row.inferred_between_hole_model_metal_t, atol=1e-8)
            np.testing.assert_allclose(per_body.loc[per_body.threshold.eq(threshold)].metal_t.sum(), row.metal_t, atol=1e-8)
            for body in per_body.loc[per_body.threshold.eq(threshold)].itertuples():
                np.testing.assert_allclose(own.loc[own.orebody_id.eq(body.orebody_id)].metal_t.sum(), body.metal_t, atol=1e-8)
        assert (saved['fill_p820'] <= saved['fill_p600'] + 1e-10).all()
        assert (saved['metal_p820'] <= saved['metal_p600'] + 1e-10).all()
    for (row, column), group in segments.groupby(['row', 'column']):
        ordered = group.sort_values(['bottom', 'top'])
        assert (ordered.bottom.to_numpy()[1:] >= ordered.top.to_numpy()[:-1] - 1e-7).all()
        source = logs.loc[logs.row.eq(row) & logs.column.eq(column)]
        if source.empty:
            continue
        for segment in ordered.loc[ordered.fill.gt(0)].itertuples():
            midpoint = (segment.bottom + segment.top) / 2
            covering = source.loc[source.bottom.lt(midpoint) & source.top.gt(midpoint)]
            assert not covering.empty
            assert covering.status.eq('valid').all()
            assert covering.mineralized.gt(0).all()
        for record in source.loc[source.status.eq('valid') & source.mineralized.gt(0)].itertuples():
            overlap = np.maximum(0., np.minimum(ordered.top, record.top) - np.maximum(ordered.bottom, record.bottom))
            assert float((overlap * ordered.fill).sum()) <= record.mineralized + 1e-7
    assert (caps.accounted_thickness_m <= caps.capacity_m + 1e-7).all()
    quarantined = logs.loc[logs.status.ne('valid')]
    assert len(quarantined) == len(report['source_anomalies'])
    document_path = next(output.glob('*.docx'))
    document = Document(document_path)
    assert len(document.tables) == 2
    for threshold, table in zip((.82, .60), document.tables):
        expected = per_body.loc[per_body.threshold.eq(threshold)].metal_t.tolist()
        expected.append(float(summary.loc[summary.threshold.eq(threshold), 'metal_t'].iloc[0]))
        actual = [float(row.cells[-1].text) for row in table.rows[1:]]
        np.testing.assert_allclose(actual, [float('{:.2f}'.format(value)) for value in expected], atol=1e-9)
    destination = None
    if document_output:
        destination = Path(document_output).resolve()
        if destination == chapter or destination.exists():
            raise FileExistsError('Use a NEW document path; original chapter cannot be overwritten')
        destination.write_bytes(document_path.read_bytes())
        assert destination.read_bytes() == document_path.read_bytes()
    result = {'status': 'complete', 'all_input_hashes_unchanged': True,
              'archive_source_hashes_verified': len(verified_archive_sources),
              'segment_overlap_capacity_and_negative_veto_verified': True,
              'both_thresholds_fill_and_metal_grids_reconstructed': True,
              'threshold_monotonicity_verified': True, 'each_body_sum_verified': True,
              'word_tables_verified': True, 'word_visual_page_rendering_performed': False,
              'original_chapter_sha256': chapter_sha,
              'external_new_document': str(destination) if destination else None,
              'summary': summary.to_dict('records')}
    (output / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(summary[['threshold', 'metal_t', 'broad_thin_model_metal_t',
                   'unconstrained_extrapolation_not_in_primary_t']].to_string(index=False))
    print('Partial volume, logging constraints, source hashes and Word tables verified')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chapter', type=Path, required=True)
    parser.add_argument('--document-output', type=Path)
    args = parser.parse_args()
    verify(args.output, args.chapter, args.document_output)


if __name__ == '__main__':
    main()
