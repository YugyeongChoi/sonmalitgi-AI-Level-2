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
   self.calls+=1;return Prediction(words[0] if self.calls<=9 else words[1],.999,True)
 with TestClient(app) as client:
  app.state.unit5_model=Sentence();app.state.unit5_extra_words=Words()
  with client.websocket_connect('/ws/v1/word/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
   ws.send_json(dict(type='start',attempt_id=str(uuid4()),target_id=target,input_mode='landmarks'))
   ready=ws.receive_json();assert ready['sequence_words']==list(words)
   assert ready['repetition_required']==3 and ready['max_seconds']==90
   last=None;timestamp=0
   def send(y):
    nonlocal timestamp,last
    timestamp+=125
    ws.send_json(dict(type='landmarks',schema='mediapipe-hands-v1',timestamp_ms=timestamp,image_width=640,image_height=480,left_hand=[],right_hand=[dict(x=.5,y=y,z=0)]*21))
    r=ws.receive_json()
    if r['type']=='prediction':
     last=r;next_msg=ws.receive_json()
     if r['result']=='PASS':assert next_msg['type']=='final'
     else:assert next_msg['type']=='ack'
    else:assert r['type']=='ack'
    return r
   for stage in range(2):
    for repetition in range(3):
     for _ in range(18):
      r=send(.5)
      if r['type']=='prediction' and (r.get('waiting_for_reset') or r.get('repetition_target')!=words[stage] or r.get('result')=='PASS'):break
     if stage==1 and repetition==2:break
     if repetition<2:
      assert last['success_count']==repetition+1 and last['waiting_for_reset']
      # A long hold cannot produce another performance or trigger inference.
      calls=app.state.unit5_extra_words.calls
      for _ in range(16):send(.5)
      assert last['success_count']==repetition+1 and app.state.unit5_extra_words.calls==calls
      for _ in range(6):send(.9)
      assert last['waiting_for_reset']  # still waiting for the hand to rise
      # Staying in the resting pose does not count either.
      for _ in range(8):send(.9)
      assert app.state.unit5_extra_words.calls==calls
      send(.5)  # raised hand arms a fresh buffer
     else:assert last['recognized_words']==[words[0]] and last['success_count']==0
   assert last['result']=='PASS' and last['recognized_words']==list(words) and last['success_count']==3
