"""Held-out REAL13/17 only; production window/stride/ordered state machine replay."""
from pathlib import Path
import sys,csv,json,collections,os
import numpy as np,torch
ROOT=Path(__file__).resolve().parent;WS=Path(os.environ.get("SONMAL_WORKSPACE",str(ROOT.parents[2])));AI=Path(os.environ.get("SONMAL_AI_REPO",str(ROOT.parents[1])))
sys.path[:0]=[str(AI/'deployment'),str(AI)]
from web_adapter import HandsWordAdapter
from hands_dataset import make_features
from ai_server.sequence import WordSequence,EXTRA_SEQUENCES
from ai_server.model import Prediction
torch.set_num_threads(2)
model=HandsWordAdapter(ROOT/'run/best.pt');cache={}
rows=[r for r in csv.DictReader((WS/'output/unit5_eval/manifest.csv').open()) if r['split']=='val' and r['word_id'] in EXTRA_SEQUENCES]
assert len(rows)==30 and {r['signer'] for r in rows}=={'REAL13','REAL17'}
audit=json.loads((ROOT/'audit.json').read_text());fps={r['clip']:r['fps'] for r in audit['segments']}
results=[]
for row in rows:
 a=np.load(WS/'output/unit5_eval'/row['path']); indices=np.unique(np.round(np.arange(0,len(a),fps[row['clip_id']]/8)).astype(int));indices=indices[indices<len(a)]
 for target in EXTRA_SEQUENCES:
  seq=WordSequence(target);frames=collections.deque(maxlen=12);history=[]
  for count,idx in enumerate(indices,1):
   frames.append(int(idx))
   if len(frames)<8 or (count-8)%2:continue
   ix=tuple(list(frames)[-seq.window:]);key=(row['clip_id'],ix)
   if key not in cache:
    x=make_features(a[list(ix)],model.cfg)
    with torch.inference_mode():p=model.model(torch.from_numpy(x)[None]).softmax(-1)[0]
    i=int(p.argmax());cache[key]=Prediction(model.supported_ids[i],float(p[i]),True,False)
   out=seq.update(cache[key],frames);history.append(out)
   if out['result']=='PASS':break
  passed=bool(history and history[-1]['result']=='PASS')
  results.append(dict(clip=row['clip_id'],expected=row['word_id'],target=target,passed=passed,first_recognized=bool(seq.stage)))
correct=[r for r in results if r['target']==r['expected']];wrong=[r for r in results if r['target']!=r['expected']]
report=dict(correct_passes=sum(r['passed'] for r in correct),correct_attempts=len(correct),wrong_passes=sum(r['passed'] for r in wrong),wrong_attempts=len(wrong),by_target={t:sum(r['passed'] for r in correct if r['target']==t) for t in EXTRA_SEQUENCES},final_test_opened=False,results=results)
(ROOT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print({k:v for k,v in report.items() if k!='results'})
