"""Ordered word recognition, deployment capability and WebSocket routing regressions."""
import sys
from pathlib import Path
from collections import deque
from types import SimpleNamespace
from uuid import uuid4
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'deployment'),str(ROOT)]
from ai_server.sequence import WordSequence, EXTRA_SEQUENCES, sequence_model
from ai_server.model import Prediction

@pytest.mark.parametrize('target,words',list(EXTRA_SEQUENCES.items()))
def test_order_and_each_word_requires_three(target,words):
 first,second=words;s=WordSequence(target);frames=deque(range(12))
 # Wrong order cannot skip first word, even at high confidence.
 for _ in range(4):assert s.update(Prediction(second,.999,True),frames)['recognized_words']==[]
 for i in range(3):
  r=s.update(Prediction(first,.999,True),frames)
  assert r['result']=='RETRY'
  assert s.stage==(1 if i==2 else 0)
 assert r['recognized_words']==[first] and r['stable_target']==second and len(frames)==2
 assert first in r['feedback'] and second in r['feedback']
 s.update(Prediction(second,.999,True),frames)
 s.update(Prediction(first,.999,True),frames)  # interruption resets second confirmation
 for _ in range(2):assert s.update(Prediction(second,.999,True),frames)['result']=='RETRY'
 r=s.update(Prediction(second,.999,True),frames)
 assert r['result']=='PASS' and r['predicted_id']==target and r['recognized_words']==list(words)

def test_capability_does_not_reuse_driving_model_for_new_words():
 old=SimpleNamespace(supported_ids=['운전','천천히','빨리'])
 state=SimpleNamespace(unit5_words=old,unit5_extra_words=None)
 assert sequence_model(state,'SEN0009') is old
 for target in EXTRA_SEQUENCES:assert sequence_model(state,target) is None
 state.unit5_extra_words=SimpleNamespace(supported_ids=['가다'])
 assert sequence_model(state,'SEN0012') is None

@pytest.mark.parametrize('target,words',list(EXTRA_SEQUENCES.items()))
def test_websocket_routes_to_extra_word_model(target,words):
 from fastapi.testclient import TestClient
 from ai_server.main import app
 class Sentence:
  mode='test';supported_ids=list(EXTRA_SEQUENCES)
  def predict_landmarks(self,frames):raise AssertionError('whole-sentence model must not infer')
 class Words:
  mode='test';supported_ids=sorted({w for pair in EXTRA_SEQUENCES.values() for w in pair})
  calls=0
  def predict_landmarks(self,frames):
   self.calls+=1;return Prediction(words[((self.calls-1)//3)%2],.999,True)
 with TestClient(app) as client:
  app.state.unit5_model=Sentence();app.state.unit5_extra_words=Words()
  with client.websocket_connect('/ws/v1/word/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
   ws.send_json(dict(type='start',attempt_id=str(uuid4()),target_id=target,input_mode='landmarks'))
   ready=ws.receive_json();assert ready['sequence_words']==list(words)
   assert ready['repetition_required']==3 and ready['evaluation_policy']=='advanced-three-sentences-v1' and ready['max_seconds']==90
   last=None
   for i in range(1,140):
    ws.send_json(dict(type='landmarks',schema='mediapipe-hands-v1',timestamp_ms=i*125,image_width=640,image_height=480,left_hand=[],right_hand=[dict(x=.5,y=.5,z=0)]*21))
    r=ws.receive_json()
    if r['type']=='prediction':
     last=r;next_msg=ws.receive_json()
     if r['result']=='PASS':
      assert next_msg['type']=='final' and next_msg['recognized_words']==list(words);break
     assert next_msg['type']=='ack'
    else:assert r['type']=='ack'
   assert last['result']=='PASS' and last['sentence_count']==3

@pytest.mark.parametrize('target,words',list(EXTRA_SEQUENCES.items()))
def test_auto_policy_accepts_085_without_rest_or_restart(target,words):
 s=WordSequence(target);frames=deque(range(12))
 for _ in range(3):r=s.update(Prediction(words[0],.85,True),frames)
 assert s.stage==1 and r['recognized_words']==[words[0]]
 for _ in range(3):r=s.update(Prediction(words[1],.85,True),frames)
 assert r['result']=='PASS'
 s=WordSequence(target)
 for _ in range(10):r=s.update(Prediction(words[0],.849,True),deque(range(12)))
 assert s.stage==0 and r['stable_count']==0
