import sys
from pathlib import Path
import uuid
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'deployment'),str(ROOT)]
from beginner_v4.runtime import BeginnerModel, NumberNetwork, IDS

def frame(i=1):
    rng=np.random.default_rng(9)
    points=[dict(zip(('x','y','z'),p)) for p in rng.uniform(.1,.7,(21,3)).tolist()]
    return dict(type='landmarks',schema='mediapipe-hands-mirror-v1',timestamp_ms=i*125,left_hand=[],right_hand=points)

def test_actual_checkpoint_feedback_and_capture_gate():
    torch.set_num_threads(2)
    model=BeginnerModel()
    pred,score,capture,posture=model.analyze([frame(i) for i in range(1,9)],IDS[0])
    assert capture and pred in IDS and 0<=score<=1
    assert posture['target']==1 and posture['valid_frames']==8
    assert posture['checked_features']>0 and len(posture['feedback'])==1
    frames=[frame(i) for i in range(1,9)];frames[-1]['right_hand']=[]
    assert model.analyze(frames,IDS[0])[:3]==(None,0.,False)
    assert model.analyze([frame()]*7,IDS[0])[2] is False

def test_missing_hand_zeros_and_independent_number_ids():
    raw=BeginnerModel.raw_frames([frame()])
    assert raw.shape==(1,128) and not raw[0,:63].any()
    assert list(raw[0,126:])==[0,1]
    assert IDS[-2:]==['NUM0011','NUM0012']

def test_beginner_ws_requires_mirror_and_reports_feedback(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv('BEGINNER_ENABLED','1')
    from ai_server.main import app
    with TestClient(app) as client:
        assert len(client.get('/health').json()['beginner_supported_ids'])==12
        with client.websocket_connect('/ws/v1/beginner/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
            ws.send_json(dict(type='start',input_mode='landmarks',attempt_id=str(uuid.uuid4()),target_id=IDS[0]))
            assert ws.receive_json()['type']=='ready'
            for i in range(1,9):
                ws.send_json(frame(i))
                message=ws.receive_json()
                if i==8:
                    assert message['type']=='prediction' and message['posture']['target']==1
                    assert 'feedback' in message['posture']
                    message=ws.receive_json()
                assert message['type']=='ack'
            bad=frame(9);bad['schema']='mediapipe-hands-v1';ws.send_json(bad)
            assert ws.receive_json()['type']=='error'
        with client.websocket_connect('/ws/v1/beginner/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
            ws.send_json(dict(type='start',input_mode='landmarks',attempt_id=str(uuid.uuid4()),target_id='FS0822'))
            assert ws.receive_json()['code']=='UNSUPPORTED_TARGET'

import pytest

@pytest.mark.parametrize('target,score,predicted,passes',[
    (IDS[0],.85,IDS[0],True),(IDS[0],.849,IDS[0],False),(IDS[0],.8,IDS[0],False),(IDS[0],.99,IDS[1],False),
    ('FS0807',.75,'FS0807',True),('FS0807',.8,'FS0807',True),('FS0807',.749,'FS0807',False),('FS0807',.99,'FS0808',False),
])
def test_beginner_threshold_and_target_over_websocket(monkeypatch,target,score,predicted,passes):
    from fastapi.testclient import TestClient
    from ai_server.main import app
    class FakeModel:
        mode='beginner-policy-test'
        supported_ids=IDS
        def analyze(self,frames,target):
            return predicted,score,True,{'status':'within_reference','feedback':[]}
    with TestClient(app) as client:
        app.state.beginner_model=FakeModel()
        with client.websocket_connect('/ws/v1/beginner/evaluate',headers={'origin':'http://localhost:5173'}) as ws:
            ws.send_json(dict(type='start',input_mode='landmarks',attempt_id=str(uuid.uuid4()),target_id=target))
            ready=ws.receive_json()
            assert ready['confidence_threshold']==(.75 if target=='FS0807' else .85) and ready['stable_required']==3
            counts=[]
            for i in range(1,13):
                ws.send_json(frame(i))
                msg=ws.receive_json()
                if msg['type']=='prediction':
                    counts.append(msg['stable_count'])
                    if msg['result']=='PASS':
                        assert passes and i==12
                        assert ws.receive_json()['type']=='final'
                        break
                    msg=ws.receive_json()
                assert msg['type']=='ack'
            assert counts==([1,2,3] if passes else [0,0,0])
            if not passes:
                ws.send_json({'type':'stop'})
                assert ws.receive_json()['result']!='PASS'

def test_beginner_low_score_resets_three_consecutive_predictions():
    from ai_server.beginner import BEGINNER_THRESHOLD,BEGINNER_STABLE_COUNT
    from ai_server.evaluation import Evaluator
    from ai_server.model import Prediction
    judge=Evaluator(IDS[0],threshold=BEGINNER_THRESHOLD,stable=BEGINNER_STABLE_COUNT,require_calibrated=False)
    results=[judge.update(Prediction(IDS[0],s,True)) for s in [.86,.84,.85,.85,.85]]
    assert [r['stable_count'] for r in results]==[1,0,1,2,3]
    assert [r['result']=='PASS' for r in results]==[False,False,False,False,True]
