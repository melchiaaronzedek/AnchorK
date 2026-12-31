"""Rebuild the small reference archive from a private paper workspace."""
import hashlib, ast, json, re, sys
from pathlib import Path
from statistics import median

home = Path(sys.argv[1])
src = home/'code/experimental/anchork_v2'
rs = home/'results/anchork_v2'
tex = (home/'pdp27/cr_v14/paper.tex').read_text()
summary = (home/'results/pdp_v21/refine/summary_229883.txt').read_text()
code = ast.parse((src/'r9/rerun/summ9.py').read_text())
base, br = [ast.literal_eval(x.value) for x in code.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','') in ('BASE','BR')]
H = '086f766fb0d148d7'
if not __debug__:
    raise RuntimeError('Run without -O')
assert hashlib.sha256((home/'pdp27/cr_v14/AnchorK_PDP2027_cr_v14.pdf').read_bytes()).hexdigest()=='02f58d5e32f189ded670ac70b13ca3fe19d6c866b028f6bffee512a932d3c22f'
assert hashlib.sha256(tex.encode()).hexdigest()=='f5d0b7c5cae2a6ddd02212d124a4c2f44ebb47e216186ddcc7942185630f6bcc'
paragraph=next(line for line in tex.splitlines() if line.startswith('On DataComp with eight GPUs'))
gains={int(k):value for value,k in re.findall(r'(\d+\.\d+)\$\\times\$ (?:faster than matched FAISS )?at \$K=(\d+)\$',paragraph)}
assert set(gains)=={10,100}
data = []
def read(f):
    return json.loads(f.read_text())
def rows(tag):
    part = tex.split('label{tab:'+tag+'}')[1].split('\\end{tabular')[0]
    return [line.split('\\\\')[0].split(' & ') for line in part.splitlines() if re.match(r'.+? & \d+\.*\d* & \d',line) and not line.startswith('Collection')]
def single(c,s,k,b):
    q = 512 if b else 10000
    runs = {}
    for d in sorted((rs/'r4/runs').glob(('time9_breadth_' if b else 'time9_byk_')+'*/'+f'{c}_q{q}_k{k}')):
        v,f,ch = [read(d/(x+'.json')) for x in ('v2','faiss','check')]
        assert v['status']==f['status']=='ok' and ch['all_ok'] and v['engine_hash']==H and H in (d.parent/'hashes.txt').read_text()
        runs[d.parent.name.split('_')[-1]]=[v['timed_median_ms'],f['timed_median_ms']]
    canon = {}
    for d in sorted((rs/'certex_r6/runs').glob('canon9_'+('br_' if b else 'byk_')+s+'_j*_*')):
        v,f = [read(d/(x+'.json')) for x in ('v2canon','faiss')]
        assert v['engine_info']['engine_hash']==H
        pair=[x['cells'][str(k)] for x in (v,f)]
        assert all(x['contract_ok'] and x['status']=='ok' for x in pair)
        canon[d.name.split('_')[-1]]=[x['median_ms'] for x in pair]
    return [runs,canon]
names='deep10m deep50m deep100m t2i50m laion20m dc12m big10m big50m'.split()
for s,(c,name,*_) in zip(names,br):
    key = name.split()[0].lower()+('_l2' if s.startswith('big') else '_ip')+'_n'+c.split('_n')[1]+'_q512_k10'
    block = summary.split(key)[1].split('\n\n')[0]
    half = dict((n,float(t)) for n,t in re.findall(r'^\s*(cuvs16|rfcuvs_c[128])\s+([\d.]+) ms',block,re.M))
    assert len(half)==4
    data.append(['IV',name,dict([('10',single(c,s,10,True))]),[base[c],half],dict((x[0],x[1:]) for x in rows('breadth'))[name]])
    if s!='t2i50m':
        data.append(['V',name,{str(k):single(c,s,k,False) for k in (1,10,100,1000)},[],dict((x[0],x[1:]) for x in rows('byk'))[name]])
table = iter(rows('sg'))
for label,jobs in [('Deep 1x8',[306913,306914,306916]),('Deep 2x4',[307354,307372,307390]),('Deep 3x4',[306398,306403,306405]),('Deep canonical 1x8',[307329,307330,307331]),('BIGANN 2x4',[307361,307381,307395]),('DataComp 1x8',[306912,306915,306917])]:
    canon='canonical' in label
    for k in ([10,100] if canon or label.startswith('Data') else [10,100,1000]):
        runs={}
        for j in jobs:
            log=next((rs/'multinode/logs').glob(f'*_{j}.log')).read_text()
            assert 'complete ok' in log and not re.search('checks failed: [1-9]',log)
            runs[j]=[]
            for role in ('twinc_v2' if canon else 'twinb_v2','faissb','ref'):
                v=read(next((rs/'multinode').glob(f'*_j{j}_{role}.json')))
                if role.startswith('twin'):
                    assert v['engine_hash']==H
                cell=next(x for x in v['cells'] if x['k']==k)
                if role.startswith('twin'):
                    harness='best1b_v22n.py' if canon else 'best1b_v22.py'
                    assert hashlib.md5((src/'multinode'/harness).read_bytes()).hexdigest()==v['harness']['md5']
                    key='repeat_rows_identical_to_first' if canon else 'vs_faissb_all'
                    assert cell[key]==[10000]*(6 if canon else 7),(j,k,cell[key])
                    if label.startswith('Data'):
                        assert set(cell['tie_rows'])=={1248 if k==10 else 10000}
                times=cell['e2e']
                assert len(times['all_s'])==7 and median(times['all_s'])==times['median_s']
                runs[j].append(times['median_s'])
        if label.startswith('Data'):
            expected=[gains[k]]
            tag='extra'
        else:
            layout,kk,*expected=next(table)
            assert int(kk)==k and layout.replace(r'{\times}','x').strip('$')==label.split()[-1]
            tag='VI'
        data.append([tag,label,{str(k):runs},[],expected])
Path('reference/measurements.json').write_text(json.dumps(data,indent=2)+'\n')

abl = {}
def add(name,values):
    line=next(l for l in tex.splitlines() if l.startswith(name+' & '))
    want=[re.match(r'[\d.,]+',x)[0].replace(',','') for x in line.split(' & ')[2:] if x[0].isdigit()]
    abl[name]=[values,want]

log=next((rs/'r9/logs').glob('*tensor_304610.log')).read_text()
add('Tensor cores',[[float(re.search(fr'{role}: outputs .*timed median ms ([\d.]+)',log)[1]) for role in ['fused16','fused32']]])
def warm(mode):
    calls=read(rs/f'r4/stale/prof_304609/deep_k100_q4096_{mode}.json')['cells'][0]['warm'][-3:]
    assert all(x['same'] for x in calls)
    return [x['ms'] for x in calls]
add('CUDA graph',list(zip(warm('default'),warm('nograph'))))
probe=read(next((rs/'r4/runs/stale9_tierep_304607').glob('*/v2.json')))['call_stats'][0]['tdtr_probe'][0]
assert probe['rows']==2048
add('Batched rebuilding',[[probe['tdtr_s']*1000,probe['faiss_s']*1000]])
def cell(job,role):
    v=read(next((rs/'multinode').glob(f'*_j{job}_{role}.json')))
    assert v['engine_hash']==H
    if role.endswith('noil2h'):
        assert hashlib.md5((src/'multinode/best1b_v21.py').read_bytes()).hexdigest()==v['harness']['md5']
    return next(c for c in v['cells'] if c['k']==100)
add('Emulator, no int8 lists',[[c['e2e']['median_s'],c['route_policy']['rejected']['rows/scores/faiss']] for c in [cell(j,'twinb_v2_noil2h') for j in (305315,305318,305741)]])
add("FAISS's tie order",[[cell(j,r)['e2e']['median_s'] for r in ('twinb_v2','twinc_v2')] for j in (307329,307330,307331)])
stress=read(rs/'r4/stale/stress_304612/stress_v2.json')['aggregate']
for name,key in [('Margin','fused_m0'),('Certified cut','naive_c8')]:
    add(name,[[stress[a]['rows_missing'] for a in ('anchork',key)]])
exchange=[]
for j in (307354,307372,307390):
    c=cell(j,'twinb_v2')
    assert set(c['tie_rows'])=={373}
    gb=c['bytes_cross_node_per_call']/1e9
    exchange.append([gb,gb*10000/373])
add('Tied-row exchange',exchange)
Path('reference/ablations.json').write_text(json.dumps(abl,indent=2)+'\n')
