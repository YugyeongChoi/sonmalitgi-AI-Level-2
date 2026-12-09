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
