"""Replay the reported ratios with full precision before rounding."""
import hashlib
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
def med(runs):
    if len(runs)!=3:
        raise ValueError(list(runs))
    return list(map(median,zip(*runs.values())))

def replay(row):
    tag,name,cells,base,want=row
    if tag=='IV':
        (a,f),(b,g)=map(med,cells['10'])
        (cu,pt),half=base
        return [a,f/a,cu/a,pt/a,half['cuvs16']/a,min(v for n,v in half.items() if n.startswith('rf'))/a,b,g/b,cu/b]
    if tag=='V':
        return [f/a for mode in (0,1) for pair in cells.values() for a,f in [med(pair[mode])]]
    a,m,s=med(next(iter(cells.values())))
    return [a,m,s,m/a,s/a] if tag=='VI' else [m/a,s/a][:len(want)]

def main():
    import argparse
    import csv
    import runpy
    parser=argparse.ArgumentParser()
    parser.add_argument('--strict',action='store_true',help='Also verify every saved audit row against the replay')
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    engine=root/'anchork'
    h=hashlib.sha256()
    for f in sorted(engine.glob('*/*')):
        if f.parent.name in ('twinflat','tieemu') and f.suffix in ('.py','.cu'):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    if h.hexdigest()[:16]!='9a90bac8811e53d5':
        raise ValueError('Unexpected engine')
    pins=runpy.run_path(str(engine/'twinflat/_pins.py'))
    result=pins['check']([p for p in pins['PINS'] if not p.endswith('.so')])
    if not result['ok'] or result['files']!=14:
        raise ValueError(result)
    data=json.loads((root/'reference/measurements.json').read_text())
    records=[]
    def compare(tag,name,cols,got,want):
        for col,v,t in zip(cols,got,want,strict=True):
            out=format(v,'.%df'%len(t.partition('.')[2]))
            records.append([tag,name,col,t,out,v])
    for row in data:
        tag,name,cells,_,want=row
        if tag=='IV':
            cols='ms FAISS cuVS PyTorch fp16 rerank canonical_ms canonical_FAISS canonical_cuVS'.split()
        elif tag=='V':
            cols=[f'{mode}_K{k}' for mode in ('compatible','canonical') for k in cells]
        else:
            name+=' K'+next(iter(cells))
            cols='seconds matched_s sharded_s matched_gain sharded_gain'.split()
            if tag=='extra':
                cols=cols[3:3+len(want)]
        compare(tag,name,cols,replay(row),want)
    for name,(pairs,want) in json.loads((root/'reference/ablations.json').read_text()).items():
        a,b=map(median,zip(*pairs))
        compare('VII',name,['with','without','ratio'][:len(want)],[a,b,b/a] if a else [a,b],want)
    if args.csv:
        with args.csv.open('x',newline='') as out:
            writer=csv.writer(out)
            writer.writerow(['table','row','column','paper_or_note','replay','unrounded'])
            writer.writerows(records)
    diff=[x[:5] for x in records if x[3]!=x[4]]
    print(f'Engine and source pins verified. {len(records)-len(diff)}/{len(records)} match at printed precision.')
    for line in diff:
        print(' | '.join(line))
    from collections import Counter
    expected={'IV':72,'V':56,'VI':70,'VII':22,'extra':2}
    if Counter(r[0] for r in records)!=expected or len({tuple(r[:3]) for r in records})!=222 or diff:
        raise SystemExit(1)
    if args.strict:
        with (root/'reference/audit.csv').open(newline='') as f:
            archived=list(csv.reader(f))[1:]
        if archived != [list(map(str,row)) for row in records]:
            raise SystemExit('Saved audit differs from replay')
        print('Strict audit passed for all 222 unique entries.')

if __name__=='__main__':
    main()
