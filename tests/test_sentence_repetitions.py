from test_word_policy import steering_frames
from ai_server.sequence import SentenceRepetitions,SEQUENCES
from ai_server.model import Prediction
from collections import deque
import pytest

@pytest.mark.parametrize('target,words',list(SEQUENCES.items()))
def test_three_complete_sentences_without_rest_or_button(target,words):
 s=SentenceRepetitions(target)
 for completed in range(1,4):
  frames=deque(steering_frames())
  for _ in range(3):r=s.update(Prediction(words[0],.85,True),frames)
  assert r['sentence_count']==completed-1 and s.stage==1
  for _ in range(3):r=s.update(Prediction(words[1],.85,True),frames)
  assert r['sentence_count']==completed
  assert r['result']==('PASS' if completed==3 else 'RETRY')
  if completed<3:
   assert s.stage==0 and not frames and r['stable_target']==words[0]
   # Holding the final word cannot complete another sentence.
   for _ in range(20):
    r=s.update(Prediction(words[1],.999,True),deque(steering_frames()))
    assert r['sentence_count']==completed and r['result']=='RETRY'
 assert r['sentence_required']==3

@pytest.mark.parametrize('word',['가다','빨리'])
def test_one_word_alone_never_completes_a_sentence(word):
 s=SentenceRepetitions('SEN0012')
 for _ in range(30):r=s.update(Prediction(word,.999,True),deque(steering_frames()))
 assert r['sentence_count']==0 and r['result']!='PASS'
