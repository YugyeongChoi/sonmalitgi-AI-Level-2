from test_word_policy import steering_frames
from ai_server.sequence import RepeatedWordSequence,SEQUENCES
from ai_server.model import Prediction
from collections import deque
import pytest


def frame(t,y=.9):
 return dict(timestamp_ms=t,left_hand=[dict(x=.4,y=y,z=0)]*21,right_hand=[dict(x=.6,y=y,z=0)]*21)

@pytest.mark.parametrize('target',list(SEQUENCES))
def test_one_hold_never_becomes_three_and_both_words_need_three(target):
 s=RepeatedWordSequence(target);timestamp=0
 for stage,word in enumerate(SEQUENCES[target]):
  for rep in range(3):
   frames=deque(steering_frames())
   for _ in range(3):r=s.update(Prediction(word,.99,True,False),frames)
   if rep<2:
    assert r['success_count']==rep+1 and r['waiting_for_reset'] and not frames
    for _ in range(30):assert s.update(Prediction(word,.999,True),deque(steering_frames()))['success_count']==rep+1
    # Detection loss never acts as a rest.
    for _ in range(8):
     timestamp+=125;s.observe_frame(dict(timestamp_ms=timestamp,left_hand=[],right_hand=[]))
    assert s.waiting_for_reset
    for _ in range(6):timestamp+=125;s.observe_frame(frame(timestamp))
    assert not s.waiting_for_reset and s.needs_raise
    for _ in range(20):assert s.update(Prediction(word,.999,True),deque(steering_frames()))['success_count']==rep+1
    timestamp+=125;s.observe_frame(frame(timestamp,.5));assert not s.needs_raise
   elif stage==0:
    assert s.stage==1 and r['success_count']==0 and r['recognized_words']==[word]
   else:assert r['result']=='PASS' and r['success_count']==3 and r['recognized_words']==list(SEQUENCES[target])

def test_rest_requires_visible_hands_and_contiguous_timestamps():
 s=RepeatedWordSequence('SEN0012');frames=deque(steering_frames())
 for _ in range(3):s.update(Prediction('가다',.99,True),frames)
 for t in [100,225,350,1500]:s.observe_frame(frame(t))
 assert s.waiting_for_reset
 for t in [1625,1750,1875,2000,2125]:s.observe_frame(frame(t))
 assert s.needs_raise


def test_relative_rest_works_in_upper_camera_area_with_slower_deliveries():
 s=RepeatedWordSequence('SEN0012');frames=deque([frame(i*125,.4) for i in range(8)])
 for _ in range(3):s.update(Prediction('가다',.99,True),frames)
 assert s.waiting_for_reset
 # No need to reach y=.8; no reset just because delivery intervals exceed 300ms.
 s.observe_frame(frame(1000,.55));s.observe_frame(frame(1500,.55))
 assert s.needs_raise and s.progress()['waiting_for_reset']
 s.observe_frame(frame(1625,.42));assert not s.needs_raise


def test_explicit_restart_never_adds_a_success_or_reuses_old_confirmation():
 s=RepeatedWordSequence('SEN0012');frames=deque([frame(i*125,.4) for i in range(8)])
 for _ in range(3):s.update(Prediction('가다',.99,True),frames)
 assert s.success_count==1 and not frames
 assert s.prepare_next() and s.success_count==1 and not s.judge.history
 assert not s.prepare_next()
 for _ in range(2):
  assert s.update(Prediction('가다',.99,True),deque([frame(0,.4)]*8))['success_count']==1
 assert s.update(Prediction('가다',.99,True),deque([frame(0,.4)]*8))['success_count']==2


def test_websocket_restart_keeps_count_but_requires_new_frames():
 from fastapi.testclient import TestClient
 from ai_server.main import app
 from uuid import uuid4
 class Fake:
  mode='test';supported_ids=['SEN0012','가다','빨리']
  def predict_landmarks(self,frames):return Prediction('가다',.99,True)
 with TestClient(app) as client:
  app.state.unit5_model=Fake();app.state.unit5_extra_words=Fake()
  with client.websocket_connect('/ws/v1/word/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
   ws.send_json(dict(type='start',attempt_id=str(uuid4()),target_id='SEN0012',input_mode='landmarks'));ws.receive_json()
   def send(i):
    ws.send_json(dict(frame(i*125,.4),type='landmarks',schema='mediapipe-hands-v1',image_width=640,image_height=480))
    r=ws.receive_json()
    if r['type']=='prediction':assert ws.receive_json()['type']=='ack'
    return r
   for i in range(1,13):r=send(i)
   assert r['success_count']==1 and r['waiting_for_reset']
   ws.send_json(dict(type='next_repetition'));r=ws.receive_json()
   assert r['type']=='repetition_ready' and r['success_count']==1 and not r['waiting_for_reset']
   # Seven fresh frames are not enough; the previous accepted window is gone.
   for i in range(13,20):assert send(i)['type']=='ack'
   for i in range(20,25):r=send(i)
   assert r['success_count']==2 and r['waiting_for_reset']
   ws.send_json(dict(type='stop'));assert ws.receive_json()['result']!='PASS'
