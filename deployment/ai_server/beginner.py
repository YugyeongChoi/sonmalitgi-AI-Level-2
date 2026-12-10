"""초급 숫자 전용: mirror 입력과 원본 v4 자세 피드백을 다른 레벨에서 격리한다."""
import asyncio
from collections import deque
import json
import os
import time
from uuid import UUID
from fastapi import WebSocketDisconnect
from .landmarks import decode_landmarks
from .evaluation import Evaluator
from .model import Prediction

BEGINNER_THRESHOLD = .85
BEGINNER_STABLE_COUNT = 3
# 숫자 7은 정답 분류 시 더 낮은 점수도 연습 판정에 반영한다.
BEGINNER_TARGET_THRESHOLDS = {"FS0807": .75}

async def evaluate_beginner(ws, app, origins):
    if ws.headers.get('origin') not in origins:
        await ws.close(code=1008); return
    await ws.accept()
    try:
        config=json.loads(await asyncio.wait_for(ws.receive_text(),10))
        if not isinstance(config,dict) or config.get('type')!='start' or config.get('input_mode')!='landmarks':
            raise ValueError('start required')
        attempt_id=str(UUID(config['attempt_id']))
        model=app.state.beginner_model
        target=config['target_id']
        if model is None or target not in model.supported_ids:
            await ws.send_json({'type':'error','code':'UNSUPPORTED_TARGET','message':'초급 모델은 숫자 1~12를 지원합니다. 인원 수 표현은 지원하지 않습니다.'}); return
        threshold=BEGINNER_TARGET_THRESHOLDS.get(target,BEGINNER_THRESHOLD)
        judge=Evaluator(target,threshold=threshold,stable=BEGINNER_STABLE_COUNT,require_calibrated=False)
        frames=deque(maxlen=48)
        count=0; timestamp=-1; began=time.monotonic()
        latest=dict(result='CAPTURE_ERROR',predicted_id=None,confidence=0,feedback='오른손 전체가 보이도록 숫자를 표현해 주세요.')
        await ws.send_json(dict(type='ready',attempt_id=attempt_id,model_mode=model.mode,input_mode='landmarks',fps=8,window=8,stride=2,feedback_policy='seven-flexion-v1' if target=='FS0807' else 'v4',confidence_threshold=threshold,stable_required=BEGINNER_STABLE_COUNT,server_revision=os.getenv('RAILWAY_GIT_COMMIT_SHA','local')))
        while True:
            raw=await asyncio.wait_for(ws.receive_text(),10)
            if len(raw.encode())>150000: raise ValueError('too large')
            message=json.loads(raw)
            if not isinstance(message,dict): raise ValueError('Object required')
            if message.get('type')=='stop' or time.monotonic()-began>=30:
                await ws.send_json(dict(type='final',attempt_id=attempt_id,target_id=target,model_mode=model.mode,**latest)); break
            if message.get('schema')!='mediapipe-hands-mirror-v1': raise ValueError('Mirrored camera landmarks required')
            frame=decode_landmarks(message,timestamp); timestamp=frame['timestamp_ms']
            # 손이 사라지거나 촬영이 끊기면 이전 동작/교정 결과를 재사용하지 않는다.
            if not frame['right_hand'] or (frames and timestamp-frames[-1]['timestamp_ms']>500):
                frames.clear(); judge.history.clear()
                latest=dict(result='CAPTURE_ERROR',predicted_id=None,confidence=0,stable_count=0,stable_required=BEGINNER_STABLE_COUNT,
                            feedback='오른손 전체가 카메라에 보이도록 해 주세요.',posture=None)
                await ws.send_json(dict(type='prediction',attempt_id=attempt_id,target_id=target,model_mode=model.mode,**latest))
            frames.append(frame); count+=1
            if len(frames)>=8 and count%2==0:
                async with app.state.model_lock:
                    predicted,confidence,capture,posture=await asyncio.to_thread(model.analyze,list(frames),target)
                latest=judge.update(Prediction(predicted,confidence,capture))
                latest['posture']=posture
                await ws.send_json(dict(type='prediction',attempt_id=attempt_id,target_id=target,model_mode=model.mode,**latest))
                if latest['result']=='PASS':
                    await ws.send_json(dict(type='final',attempt_id=attempt_id,target_id=target,model_mode=model.mode,**latest)); break
            await ws.send_json(dict(type='ack',frame_count=count))
    except WebSocketDisconnect:
        pass
    except (ValueError,KeyError,TypeError,asyncio.TimeoutError):
        await ws.send_json({'type':'error','message':'초급 평가 입력 또는 연결 상태를 확인해 주세요.'})
    except Exception:
        import logging
        logging.exception('Beginner evaluation failed')
        await ws.send_json({'type':'error','message':'초급 모델 분석에 실패했습니다. 다시 시도해 주세요.'})
    finally:
        if ws.client_state.name!='DISCONNECTED':
            try: await ws.close()
            except RuntimeError: pass
