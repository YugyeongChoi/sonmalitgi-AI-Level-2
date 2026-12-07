"""Single-word validation clips must not complete any two-word sentence."""
exec(open(__file__.replace('check_isolated.py','validate.py')).read().split('results=[]')[0])
neg=[];word_correct=0
for r in csv.DictReader((ROOT/'manifest.csv').open()):
 if r['split']!='val':continue
 a=np.load(ROOT/r['path']);x=make_features(a,model.cfg)
 with torch.inference_mode():p=model.model(torch.from_numpy(x)[None]).softmax(-1)[0]
 word_correct+=model.supported_ids[int(p.argmax())]==r['word_id']
 key=Path(r['path']).stem;clip=key.rsplit('_',1)[0];ix=np.unique(np.round(np.arange(0,len(a),fps[clip]/8)).astype(int));ix=ix[ix<len(a)]
 for target in EXTRA_SEQUENCES:
  s=WordSequence(target);f=collections.deque(maxlen=12);passed=False
  for count,idx in enumerate(ix,1):
   f.append(int(idx))
   if len(f)<8 or (count-8)%2:continue
   x=make_features(a[list(f)[-s.window:]],model.cfg)
   with torch.inference_mode():p=model.model(torch.from_numpy(x)[None]).softmax(-1)[0]
   pred=Prediction(model.supported_ids[int(p.argmax())],float(p.max()),True,False)
   if s.update(pred,f)['result']=='PASS':passed=True;break
  neg.append(dict(word=r['word_id'],target=target,passed=passed))
report=dict(word_accuracy_correct=int(word_correct),word_accuracy_total=60,isolated_false_passes=sum(r['passed'] for r in neg),isolated_attempts=len(neg),final_test_opened=False)
(ROOT/'isolated_validation.json').write_text(json.dumps(report,indent=2));print(report)
