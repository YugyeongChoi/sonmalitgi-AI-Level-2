"""Extract verified AI Hub word intervals; never load reserved test landmarks."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,collections,os
import numpy as np
ROOT=Path(__file__).resolve().parent
WS=Path(os.environ.get("SONMAL_WORKSPACE",str(ROOT.parents[2])))
EXPECTED={'SEN0012':['가다','빨리'],'SEN0013':['시간','급하다'],'SEN0017':['약속','늦다']}
archives=[Path.home()/'Downloads/수어 영상/1.Training/[라벨]01_real_sen_morpheme.zip',Path.home()/'Downloads/004.수어영상/2.Validation/라벨링데이터_231204_add/01_real_sen_morpheme.zip']
annotations={}
for p in archives:
 with ZipFile(p) as z:
  for n in z.namelist():
   if n.endswith('_morpheme.json') and any(s+'_' in n for s in EXPECTED):
    annotations[Path(n).name.removesuffix('_morpheme.json')]=json.loads(z.read(n))
rows=[];audit=[];excluded=[]
(ROOT/'clips').mkdir(exist_ok=True)
for source,allowed in [(WS/'output/unit5_lstm_real01_to_real12/data',{f'REAL{i:02}' for i in range(1,13)}),(WS/'output/unit5_eval',{'REAL13','REAL17'})]:
 for r in csv.DictReader((source/'manifest.csv').open()):
  if r['signer'] not in allowed or r['word_id'] not in EXPECTED:continue
  assert r['split']==('val' if r['signer'] in {'REAL13','REAL17'} else 'train')
  d=annotations[r['clip_id']];words=[s['attributes'][0]['name'] for s in d['data']]
  if words!=EXPECTED[r['word_id']]:
   excluded.append({'clip':r['clip_id'],'actual':words,'expected':EXPECTED[r['word_id']]});continue
  a=np.load(source/r['path']);fps=len(a)/float(d['metaData']['duration'])
  for seg,word in zip(d['data'],words):
   start,end=[round(float(seg[k])*fps) for k in ['start','end']]
   assert 0<=start<end<=len(a)
   path=f"clips/{r['clip_id']}_{word}.npy";np.save(ROOT/path,a[start:end])
   rows.append(dict(path=path,word_id=word,label=word,split=r['split'],signer=r['signer']))
   audit.append(dict(clip=r['clip_id'],word=word,start=start,end=end,fps=fps,split=r['split']))
with (ROOT/'manifest.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['path','word_id','label','split','signer']);w.writeheader();w.writerows(rows)
report=dict(counts={s:dict(collections.Counter(r['label'] for r in rows if r['split']==s)) for s in ['train','val']},excluded=excluded,final_test_opened=False,segments=audit)
(ROOT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(report['counts']);print('excluded',excluded)
