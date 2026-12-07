"""Fixed 40 epochs; equal original clip weight, 8fps window augmentation. No test access."""
from pathlib import Path
import sys,csv,random,copy,os
import numpy as np,torch
ROOT=Path(__file__).resolve().parent;AI=Path(os.environ.get("SONMAL_AI_REPO",str(ROOT.parents[1])));sys.path.insert(0,str(AI))
from hands_dataset import Config,make_features
from train_word_lstm import WordLSTM
random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(2)
ck=torch.load(ROOT/'run/best.pt',map_location='cpu',weights_only=False);net=WordLSTM(len(ck['classes']),**ck['arch']);net.load_state_dict(ck['model']);net.train()
rows=[r for r in csv.DictReader((ROOT/'manifest.csv').open()) if r['split']=='train'];arrays=[np.load(ROOT/r['path']) for r in rows];targets=[ck['classes'].index(r['word_id']) for r in rows]
cfg=Config(**ck['cfg']);cfg.augment=True;rng=np.random.default_rng(0)
# All sources are approximately 30fps; exact fps from their original time annotations.
import json
fps={r['clip']+'_'+r['word']:r['fps'] for r in json.loads((ROOT/'audit.json').read_text())['segments']}
opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.0001)
for ep in range(40):
 for step in range(12):
  batch=[];ys=[]
  for j in rng.integers(0,len(rows),32):
   a=arrays[j];key=Path(rows[j]['path']).stem
   ix=np.unique(np.round(np.arange(float(rng.uniform(0,fps[key]/8)),len(a),fps[key]/8)).astype(int));ix=ix[ix<len(a)];a=a[ix] if len(ix)>1 else a
   w=int(rng.choice([8,12]));start=int(rng.integers(0,max(1,len(a)-w+1)))
   # Retain whole-word examples as well as live-window examples.
   if rng.random()<.75:a=a[start:start+w]
   batch.append(make_features(a,cfg,rng));ys.append(targets[j])
  x=torch.from_numpy(np.stack(batch));y=torch.tensor(ys);opt.zero_grad();loss=torch.nn.functional.cross_entropy(net(x),y);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
ck['model']=net.state_dict();ck['epoch']=140;ck['training_note']='100 full-clip epochs + fixed 40 live-window epochs; validation REAL13/17; no test access'
(ROOT/'full_clip.pt').write_bytes((ROOT/'run/best.pt').read_bytes());torch.save(ck,ROOT/'run/best.pt');print('window finetuning complete',flush=True)
