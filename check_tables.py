"""Check the manuscript tables and the joint-feature contrast from supplied aggregate results.

Use Python 3.11+ without optimization. No third-party packages required.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import csv
import json
import re
from zipfile import ZipFile
from statistics import mean

panels = ['davis', 'kiba', 'metz']
settings = ['warm', 'cold_drug', 'cold_target', 'cold_both']
fields = ['mse', 'mae', 'ci', 'r2']
studies = ['bindingdb_kd_folds', 'bindingdb_kd_to_davis', 'davis_to_bindingdb_kd']
near = 'NEAR-DTA'


def word_rows(filename):
    ns = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    with ZipFile(filename) as pkg:
        xml = ET.fromstring(pkg.read('word/document.xml'))
    for table in xml.iter(ns+'tbl'):
        yield [[''.join(t.text or '' for t in col.iter(ns+'t')).strip().replace('−', '-')
                for col in row.findall(ns+'tc')] for row in table.findall(ns+'tr')]


def check(folder, manuscript=None):
    if not __debug__:
        raise RuntimeError('Use Python without -O to run the verification.')

    def data(name):
        with (folder/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    comp = data('comparisons')
    meta = {(r['dataset'], r['split'], r['model']): r for r in comp}
    assert len(meta) == len(comp) == 192
    assert sum(r['inventory'] == 'primary' and r['model'] != near for r in comp) == 164
    assert sum(r['inventory'] == 'later' for r in comp) == 8
    recovered = {(r['dataset'],r['split'],r['model']) for r in comp if r['inventory'] == 'recovered'}
    assert recovered == {(p,s,'KANPM-DTA') for p in ('kiba','metz') for s in settings}
    wins = {k: 0 for k in fields+['all_four']}
    trees = data('tree_only')
    assert len(trees) == 216
    joint = {}
    for panel in panels:
        for split in settings:
            rows = [r for (d, s, m), r in meta.items() if (d, s) == (panel, split)]
            assert len(set(r['n'] for r in rows)) == 1
            main = [r for r in rows if r['inventory'] == 'primary']
            won = []
            for k in fields:
                best = min if k in ['mse', 'mae'] else max
                won.append(float(meta[panel, split, near][k]) == best(float(r[k]) for r in main))
                wins[k] += int(won[-1])
            wins['all_four'] += int(all(won))
        def values(arm, name):
            group = [r for r in trees if (r['dataset'], r['split'], r['arm']) == (panel, 'cold_both', arm)]
            assert len(group) == len(set(x['seed'] for x in group)) == 3
            return mean(float(r[name]) for r in group)
        joint[panel] = {k: 100 * (values('joint', k) / values('intact', k) - 1)
                        for k in ('tree_mse', 'final_mse')}
    summary = {'primary_first_places': wins, 'cold_both_joint_removal_pct_from_mean_MSE': joint,
               'rows': len(meta), 'checked_docx': manuscript is not None}
    if manuscript is None:
        return summary
    tables = list(word_rows(manuscript))
    assert len(tables) == 6, 'Expected six manuscript tables'
    features, tables = tables[0], tables[1:]
    expected = [
        ('Statistics & anchors', 'Drug statistics', '3'),
        ('', 'Kinase statistics', '3'),
        ('', 'Drug anchors', '16'),
        ('', 'Kinase anchors', '16'),
        ('Same drug', 'Pocket neighbors', '14'),
        ('', 'Domain neighbors', '14'),
        ('', 'Hybrid kinase neighbors', '14'),
        ('Same kinase', 'Drug neighbors', '14'),
        ('', 'Hybrid drug neighbors', '14'),
        ('Joint neighbors', 'Drug–kinase pairs', '4'),
        ('Total', '', '112'),
    ]
    assert features[0] == ['Source', 'Feature group', 'Representation', 'Count'], features[0]
    assert len(features) == len(expected) + 1 and all(len(row) == 4 for row in features)
    blocks = {}
    source = None
    for row, target in zip(features[1:], expected):
        block, name, representation, size = (' '.join(item.split()) for item in row)
        assert (block, name, size) == target, (row, target)
        if block == 'Total':
            assert sum(blocks.values()) == int(size) == 112
            continue
        if block:
            source = block
            assert source not in blocks
            blocks[source] = 0
        assert representation and source
        blocks[source] += int(size)
    assert blocks == {'Statistics & anchors': 38, 'Same drug': 42, 'Same kinase': 28, 'Joint neighbors': 4}
    summary['table_1_feature_groups'] = len(features)-2
    summary['table_1_feature_counts'] = blocks
    summary['table_1_total_features'] = sum(blocks.values())
    seen = set()
    for panel, table in zip(panels, tables[:3]):
        for j, split in enumerate(settings):
            n = int(re.search(r'n\s*=\s*([\d,]+)', table[0][1+j])[1].replace(',', ''))
            for row in table[2:]:
                key = panel, split, row[0]
                scores = row[j*4+1:j*4+5]
                if key not in meta:
                    assert scores == ['—'] * 4
                    continue
                r = meta[key]
                assert n == int(r['n'])
                want = [format(float(r[k]), '.5f') for k in fields]
                if r['inventory'] in ('later', 'recovered'):
                    want[0] += '†'
                assert scores == want, (key, scores, want)
                assert key not in seen, key
                seen.add(key)
    assert seen == set(meta)
    summary['tables_2_4_scores'] = len(seen)*4
    stages = {(r['dataset'], r['split'], r['stage']): r for r in data('stages')}
    assert len(tables[3]) == len(tables[4]) == 13
    for j, row in enumerate(tables[3][1:]):
        panel, split = panels[j//4], settings[j%4]
        assert row[1] == split.replace('_', '-')
        for k, idx in [('B', 3), ('Z', 5), ('NEAR', 6)]:
            r = stages[panel, split, k]
            assert int(row[2].replace(',', '')) == int(r['n'])
            assert row[idx] == ' / '.join(format(float(r[t]), '.4f') for t in fields[:2])
    summary['table_5_error_values'] = 72
    ext = data('external')
    scores = 0
    for j, row in enumerate(tables[4][1:]):
        study, split = studies[j//4], settings[j%4]
        assert row[1] == split.replace('_', '-')
        rows = {r['model']: r for r in ext if (r['study'], r['split']) == (study, split)}
        assert set(int(r['n']) for r in rows.values()) == {int(row[2].replace(',', ''))}
        if near not in rows:
            assert rows['']['status'] == 'no_eligible_pairs' and row[3:] == ['N/A'] * 7
            continue
        r = rows.pop(near)
        leader = min(rows.values(), key=lambda x: float(x['mse']))
        assert row[3:7] == [format(float(r[t]), '.4f') for t in fields]
        assert row[7] == leader['model']
        assert row[8:] == [format(float(leader[t]), '.4f') for t in fields[:2]]
        scores += 6
    assert scores == 66
    summary['table_6_scores'] = scores
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory containing comparisons, tree_only, stages and external CSV files')
    parser.add_argument('--docx', type=Path, help='Optional NEAR-DTA Word file with six tables')
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.docx), indent=2))
