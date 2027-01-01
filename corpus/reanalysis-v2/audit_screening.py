"""Recalculate agreement and speedup from saved CPU and L4 measurements."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'screening-timing-l4-v1'
CPU = ROOT.parent / 'screening-timing-v4'
CONTROL = ROOT.parent / 'screening-fp32-control-v1'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def trials(folder):
    records = rows(folder / 'runs.csv')
    index = {(r['binary'], int(r['repetition'])): r for r in records}
    assert len(index) == len(records) == 60
    return index


def signature(record):
    return [(x['address'], [h['endpoint_id'] for h in x['hits']]) for x in record['results']]


def main():
    config = json.loads((ROOT / 'configuration.json').read_text())
    for name, digest in config['software']['source_sha256'].items():
        assert hashlib.sha256((ROOT / 'runner' / name).read_bytes()).hexdigest() == digest, name
    local, gpu = trials(CPU), trials(ROOT)
    cpu_scores = json.loads((ROOT / 'cpu-scores.json').read_text())
    gpu_scores = json.loads((ROOT / 'gpu-scores.json').read_text())
    for records, scores in [(local, cpu_scores), (gpu, gpu_scores)]:
        assert len(scores) == 60
        assert set(scores) == {r['run_directory'] for r in records.values()}
    assert local.keys() == gpu.keys()
    assert len(rows(ROOT / 'pilot.csv')) == 12
    totals = [0, 0]
    exact = shared = top = membership = ordered = 0
    affected = set()
    gaps = []
    for binary in config['binaries']:
        signatures = {}
        for run in range(1, 6):
            pair = []
            for folder, records in [(CPU, local), (ROOT, gpu)]:
                trial = records[binary, run]
                result = (cpu_scores if folder == CPU else gpu_scores)[trial['run_directory']]
                assert result['binary_sha256'] == config['binaries'][binary]['sha256']
                assert result['gallery_manifest_sha256'] == config['gallery_manifest_sha256']
                key = signature(result)
                assert signatures.setdefault(folder, key) == key
                pair.append(result)
            if signature(pair[0]) == signature(pair[1]):
                exact += 1
            else:
                affected.add(binary)
            a, b = [{x['address']: x for x in r['results']
                     if x['evidence'] == 'Embedding similarity'} for r in pair]
            for addr in a.keys() & b.keys():
                x, y = [{h['endpoint_id']: h['cosine_similarity'] for h in r[addr]['hits']}
                        for r in (a, b)]
                assert len(x) == len(y) == 5
                shared += 1
                top += next(iter(x)) == next(iter(y))
                membership += x.keys() == y.keys()
                ordered += list(x) == list(y)
                gaps.extend(abs(x[k]-y[k]) for k in x.keys() & y.keys())
        for i, records in enumerate((local, gpu)):
            totals[i] += statistics.median(float(records[binary, j]['end_to_end']) for j in range(1, 6))
    controls = rows(CONTROL / 'fp32-comparison.csv')
    fp32 = json.loads((CONTROL / 'fp32-results.json').read_text())
    cfg = json.loads((CONTROL / 'configuration.json').read_text())
    assert cfg['precision'] == 'fp32, TF32 disabled'
    assert len(controls) == len(fp32) == 3
    assert {r['binary'] for r in controls} == affected == set(fp32)
    for row in controls:
        binary = row['binary']
        result = fp32[binary]
        assert result['binary_sha256'] == cfg['binaries'][binary]['sha256'] == config['binaries'][binary]['sha256']
        assert result['gallery_manifest_sha256'] == cfg['gallery_manifest_sha256'] == config['gallery_manifest_sha256']
        original = signature(cpu_scores[local[binary, 1]['run_directory']])
        mixed = signature(gpu_scores[gpu[binary, 1]['run_directory']])
        actual = signature(result)
        expected, observed = dict(original), dict(actual)
        common = expected.keys() & observed.keys()
        assert row == dict(
            binary=binary, matches_cpu=str(actual == original),
            matches_mixed=str(actual == mixed),
            same_shortlist_as_cpu=str(list(expected) == list(observed)),
            changed_top1=str(sum(expected[a][0] != observed[a][0] for a in common)),
            changed_rankings=str(sum(expected[a] != observed[a] for a in common)))
    print(json.dumps(dict(cpu_seconds=totals[0], l4_seconds=totals[1], speedup=totals[0]/totals[1],
                          exact_trials=exact, shared=shared, top1=top, membership=membership,
                          ordered=ordered, compared_scores=len(gaps), mean_gap=statistics.mean(gaps),
                          max_gap=max(gaps), controls=sorted(affected)), indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable validation.')
    main()
