"""고정된 Keras 체크포인트의 추론을 PyTorch에서 실행한다. 재학습하지 않는다."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .preprocessing import preprocess_video, RIGHT_MASK
from .feedback_engine import FeedbackEngine

BASE = Path(__file__).resolve().parent
SOURCE_REVISION = '8d7b9f3f5dcba40febabec219db448e3bda32da4'
IDS = [f'FS08{i:02}' if i <= 10 else f'NUM{i:04}' for i in range(1, 13)]

class NumberNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.LSTM(128,128,batch_first=True)
        self.bn1 = nn.BatchNorm1d(128,eps=.001)
        self.second = nn.LSTM(128,64,batch_first=True)
        self.bn2 = nn.BatchNorm1d(64,eps=.001)
        self.output = nn.Linear(64,12)
        with np.load(BASE/'weights.npz',allow_pickle=False) as data:
            with torch.no_grad():
                for module,name in [(self.first,'lstm'),(self.second,'lstm_1')]:
                    module.weight_ih_l0.copy_(torch.from_numpy(data[name+'_0'].T.copy()))
                    module.weight_hh_l0.copy_(torch.from_numpy(data[name+'_1'].T.copy()))
                    module.bias_ih_l0.copy_(torch.from_numpy(data[name+'_2']))
                    module.bias_hh_l0.zero_()
                for module,name in [(self.bn1,'batch_normalization'),(self.bn2,'batch_normalization_1')]:
                    for value,index in [(module.weight,0),(module.bias,1),(module.running_mean,2),(module.running_var,3)]:
                        value.copy_(torch.from_numpy(data[f'{name}_{index}']))
                self.output.weight.copy_(torch.from_numpy(data['dense_0'].T.copy()))
                self.output.bias.copy_(torch.from_numpy(data['dense_1']))
        self.eval()

    def forward(self,x):
        x,_=self.first(x)
        x=self.bn1(x.transpose(1,2)).transpose(1,2)
        x,_=self.second(x)
        return torch.softmax(self.output(self.bn2(x[:,-1])),dim=-1)

class BeginnerModel:
    mode='beginner-v9-feedback-v4'
    supported_ids=IDS
    input_schema='mediapipe-hands-mirror-v1'
    def __init__(self):
        self.network=NumberNetwork()
        self.feedback_engine=FeedbackEngine()
        with np.load(BASE/'normalization.npz',allow_pickle=False) as d:
            self.mean=d['mean'].reshape(-1)
            self.std=d['std'].reshape(-1)
        if self.mean.shape!=(126,) or self.std.shape!=(126,) or not np.all(self.std>0):
            raise ValueError('Invalid beginner normalization')

    @staticmethod
    def raw_frames(frames):
        raw=np.zeros((len(frames),128),dtype=np.float32)
        for i,frame in enumerate(frames):
            for key,offset,mask in [('left_hand',0,126),('right_hand',63,127)]:
                points=frame[key]
                if points:
                    raw[i,offset:offset+63]=[p[k] for p in points for k in ('x','y','z')]
                    raw[i,mask]=1
        return raw

    def _predict_raw(self,raw):
        valid=int(np.count_nonzero(raw[:,127]))
        capture_ok=bool(len(raw) >= 8 and raw[-1,127] and valid>=8 and valid/len(raw)>=.8)
        if not capture_ok:
            return None,0.,False,'오른손 전체가 카메라에 보이도록 해 주세요.'
        x,_,_=preprocess_video(raw,self.mean,self.std,crop_mask=RIGHT_MASK)
        if not np.any(x[:,:,127]>.5):
            return None,0.,False,'손가락 관절이 잘 보이도록 위치를 조정해 주세요.'
        with torch.inference_mode():
            probabilities=self.network(torch.from_numpy(x)).numpy().mean(axis=0)
        if not np.isfinite(probabilities).all(): raise ValueError('Invalid beginner prediction')
        idx=int(np.argmax(probabilities))
        return IDS[idx],float(probabilities[idx]),True,''

    def predict_landmarks(self,frames):
        # 사전은 목표 숫자나 자세 교정 기준을 지정하지 않고 분류만 수행한다.
        from ai_server.model import Prediction
        predicted,score,capture,diagnostic=self._predict_raw(self.raw_frames(frames))
        return Prediction(predicted,score,capture,False,diagnostic)

    def analyze(self,frames,target):
        raw=self.raw_frames(frames)
        posture=self.feedback_engine.analyze(raw[-8:],IDS.index(target)+1)
        predicted,score,capture,diagnostic=self._predict_raw(raw)
        if not capture:
            posture={'status':'insufficient_landmarks','feedback':[diagnostic]}
        return predicted,score,capture,posture
