from test_beginner_v4 import frame,IDS
from ai_server.beginner import number_ten_contact
from ai_server.main import app
from fastapi.testclient import TestClient
from uuid import uuid4


def hand_frame(i,closed):
 f=frame(i);h=f['right_hand']
 h[0]=dict(x=.5,y=.8,z=0);h[9]=dict(x=.5,y=.5,z=0)
 h[4]=dict(x=.4,y=.5,z=0);h[8]=dict(x=.42 if closed else .7,y=.5,z=0)
 return f


def test_contact_requires_recent_closed_frames_and_real_palm_scale():
 closed=[hand_frame(i,True) for i in range(1,4)]
 assert number_ten_contact(closed)
 assert not number_ten_contact(closed[:2])
 assert not number_ten_contact([*closed,hand_frame(4,False)])
 closed[-1]['right_hand']=[];assert not number_ten_contact(closed)
 zero=hand_frame(1,True);zero['right_hand'][9]=dict(zero['right_hand'][0])
 assert not number_ten_contact([zero]*3)


def test_high_model_score_cannot_pass_ten_until_fingertips_join():
 class Fake:
  mode='contact-test';supported_ids=IDS
  def analyze(self,frames,target):return 'FS0810',.99,True,{'status':'within_reference','feedback':[]}
 with TestClient(app) as client:
  app.state.beginner_model=Fake()
  with client.websocket_connect('/ws/v1/beginner/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
   ws.send_json(dict(type='start',input_mode='landmarks',attempt_id=str(uuid4()),target_id='FS0810'))
   assert ws.receive_json()['contact_required']
   def send(i,closed):
    ws.send_json(hand_frame(i,closed));r=ws.receive_json()
    if r['type']=='prediction':
     next_msg=ws.receive_json()
     assert next_msg['type']==('final' if r['result']=='PASS' else 'ack')
    else:assert r['type']=='ack'
    return r
   for i in range(1,21):
    r=send(i,False)
    if r['type']=='prediction':
     assert r['stable_count']==0 and r['result']=='RETRY'
     assert r['posture']['feedback']==['엄지와 검지의 끝을 붙여 주세요.']
   for i in range(21,27):r=send(i,True)
   assert r['stable_count']==2 and r['result']!='PASS'
   # A single separated frame between inference intervals must reset history.
   send(27,False)
   r=send(28,True);assert r['stable_count']==0
   for i in range(29,35):r=send(i,True)
   assert r['result']=='PASS' and r['stable_count']==3
