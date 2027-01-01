"""Freeze the multi-library vector index experiment before encoding."""
import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from DatasetBuilder.build_pairs import anonymize_identifiers

SEED = 46083035
ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / 'corpus'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(row):
    return row['binary_sha256'], row['address']


def prepare(dest):
    rng = random.Random(SEED)
    v2 = CORPUS/'reanalysis-v2'
    v5 = v2/'pairs-cross-arch-v5'
    sources = {}

    def load(path):
        data = path.read_bytes()
        sources[str(path.relative_to(CORPUS))] = sha(data)
        return data.decode()

    catalog = {}
    blocked = set()
    for folder in [v5, CORPUS/'reanalysis-v1/pairs-v1', v2/'pairs-multibuild-v4',
                   v2/'pairs-expanded-v3', v2/'pairs-priority-v2']:
        entries = [json.loads(line) for line in load(folder/'endpoints.jsonl').splitlines()]
        if folder == v5:
            by_id = {x['endpoint_id']: x for x in entries}
            for split in ['train','validation']:
                for line in load(v5/f'{split}_pairs.jsonl').splitlines():
                    pair = json.loads(line)
                    for side in ['left_endpoint_id','right_endpoint_id']:
                        blocked.add(by_id[pair[side]]['canonical_id'])
        for x in entries:
            catalog.setdefault(key(x), x)

    # Choose one query build per family on coverage alone. No model scores.
    builds = defaultdict(list)
    identities = defaultdict(set)
    for (binary,_), x in catalog.items():
        builds[binary].append(x)
        identities[x['canonical_id']].add(binary)
    families = sorted({x['family'] for x in catalog.values()})
    held = set()
    candidates = {}
    for family in families:
        options = {}
        for binary, records in builds.items():
            if records[0]['family'] != family:
                continue
            eligible = {}
            for x in records:
                cid = x['canonical_id']
                if cid not in blocked and len(identities[cid])>1:
                    eligible.setdefault(cid,x)
            options[binary] = eligible
        # Prefer smaller builds once 64 queries are available.
        best = min(options,key=lambda b:(-min(64,len(options[b])),len(builds[b]),b))
        held.add(best)
        candidates[family] = list(options[best].values())
    refs = [x for x in catalog.values() if x['binary_sha256'] not in held]
    codes = {x['decompiled_code'] for x in refs}
    queries = []
    for family in families:
        options = candidates[family]
        rng.shuffle(options)
        options.sort(key=lambda x:x['decompiled_code'] in codes)
        queries.extend(options[:64])
    assert not blocked.intersection(r['canonical_id'] for r in queries)
    rng.shuffle(refs)
    by_identity = {x['canonical_id']:x for x in refs}
    anchors = [by_identity[q['canonical_id']] for q in queries]
    anchor_keys = set(map(key,anchors))
    refs = anchors + [r for r in refs if key(r) not in anchor_keys]
    assert len(anchor_keys)==len(queries)
    assert len(refs)>=25000, len(refs)
    labeled = len(refs)
    print('Queries',Counter(x['family'] for x in queries),'labeled pool',labeled,flush=True)

    paths = {}
    for path in sorted(v2.glob('ghidra-*/analysis-manifest-v2.csv')):
        for row in csv.DictReader(load(path).splitlines()):
            if row['status']=='completed':
                paths[row['binary_sha256']] = Path(row['output_json'])
    for row in csv.DictReader(load(CORPUS/'reanalysis-v1/reanalysis-v1.csv').splitlines()):
        if row['status']=='ghidra_complete':
            paths[row['binary_sha256']] = CORPUS.parent/row['pseudo_output_path']
    extra = []
    for binary,path in sorted(paths.items()):
        if binary in held:
            continue
        for address,item in json.loads(load(path)).items():
            code = (item.get('decompiled_code') or '').strip()
            if (binary,address) in catalog or not code or '{' not in code or '}' not in code:
                continue
            extra.append(dict(binary_sha256=binary,address=address,
                              decompiled_code=anonymize_identifiers(code,'function_names')))
    rng.shuffle(extra)
    refs.extend(extra[:max(0,100000-labeled)])
    assert len(set(map(key,refs)))==len(refs)
    assert not held.intersection(r['binary_sha256'] for r in refs)
    all_codes = {}
    def compact(x):
        code = x['decompiled_code']
        return dict(binary=x['binary_sha256'],address=x['address'],family=x.get('family'),
                    identity=x.get('canonical_id'),text=all_codes.setdefault(code,len(all_codes)))
    packed = dict(queries=list(map(compact,queries)),references=list(map(compact,refs)))
    plan = dict(seed=SEED,query_count=len(queries),labeled=labeled,total=len(refs),
                unique_texts=len(all_codes),sources=sources,held_out=sorted(held),
                blocked_v5_identities=len(blocked),script=sha(Path(__file__).read_bytes()),
                normalization_script=sha((ROOT/'DatasetBuilder/build_pairs.py').read_bytes()))
    dest.mkdir(parents=True,exist_ok=False)
    for name, payload in [('records',packed),('texts',list(all_codes))]:
        raw=json.dumps(payload,separators=(',',':')).encode()
        plan[name+'_sha256']=sha(raw)
        (dest/f'{name}.json.gz').write_bytes(gzip.compress(raw,compresslevel=4,mtime=0))
    (dest/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Pool',len(refs),'unique texts',len(all_codes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    prepare(parser.parse_args().dest)
