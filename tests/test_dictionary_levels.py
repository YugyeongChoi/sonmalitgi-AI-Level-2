import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'deployment'),str(ROOT)]
from fastapi.testclient import TestClient
from ai_server.main import app
from ai_server.model import Prediction

@pytest.mark.parametrize('scope,schema,minimum,identifier',[
 ('beginner','mediapipe-hands-mirror-v1',8,'NUM0011'),
 ('intermediate','mediapipe-body-hands-v1',16,'WORD1290'),
 ('advanced','mediapipe-hands-v1',8,'운전'),
 ('unit5','mediapipe-hands-v1',8,'운전'),
])
def test_target_free_dictionary_levels(scope,schema,minimum,identifier):
 class Fake:
  mode='dictionary-test';input_schema=schema;supported_ids=[identifier]
  def predict_landmarks(self,frames):return Prediction(identifier,.99,True)
 with TestClient(app) as client:
  slot='beginner_model' if scope=='beginner' else 'word_model' if scope=='intermediate' else 'unit5_words'
  setattr(app.state,slot,Fake())
  with client.websocket_connect('/ws/v1/dictionary/recognize',headers={'origin':'http://localhost:5173'}) as ws:
   ws.send_json({'type':'start','scope':scope})
   ready=ws.receive_json();assert ready['type']=='ready' and ready['input_schema']==schema
   assert ready['supported_ids']==[identifier]
   def send(i,right=True):
    points=[{'x':.4,'y':.5,'z':0}]*21
    frame=dict(type='landmarks',schema=schema,timestamp_ms=i*125,left_hand=[],right_hand=points if right else [])
    if scope=='intermediate':frame['pose']=[]
    ws.send_json(frame)
    message=ws.receive_json()
    if message['type']=='prediction':
     assert 'result' not in message and 'target_id' not in message
     assert ws.receive_json()['type']=='ack'
     return message
    assert message['type']=='ack'
   result=None
   for i in range(1,minimum+3):result=send(i) or result
   assert result['stable'] and result['predicted_id']==identifier
   reset=send(minimum+3,right=False);assert reset['predicted_id'] is None and not reset['stable']
   assert send(minimum+4) is None
   ws.send_json({'type':'stop'})

def test_actual_beginner_dictionary_matches_evaluation_classification():
 import torch
 from beginner_v4.runtime import BeginnerModel,IDS
 from test_beginner_v4 import frame
 torch.set_num_threads(2)
 model=BeginnerModel();frames=[frame(i) for i in range(1,9)]
 expected=model.analyze(frames,IDS[0])
 pred=model.predict_landmarks(frames)
 assert (pred.predicted_id,pred.confidence,pred.capture_ok)==expected[:3]
 frames[-1]['right_hand']=[]
 assert model.predict_landmarks(frames).capture_ok is False

def test_dictionary_rejects_unknown_level():
 with TestClient(app) as client:
  with client.websocket_connect('/ws/v1/dictionary/recognize',headers={'origin':'http://localhost:5173'}) as ws:
   ws.send_json({'type':'start','scope':'unknown'});assert ws.receive_json()['type']=='error'
