from pathlib import Path
import numpy as np
import tensorflow as tf
import argparse
parser=argparse.ArgumentParser(description='고정된 초급 Keras 가중치를 재학습 없이 변환')
parser.add_argument('source',type=Path,help='v9_medium_mirror 디렉터리')
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'beginner_v4/weights.npz')
args=parser.parse_args()
p=args.source
m=tf.keras.models.load_model(p/'lstm_1to12_v9_medium_mirror.keras',compile=False)
weights={f'{layer.name}_{i}':v for layer in m.layers for i,v in enumerate(layer.get_weights())}
np.savez_compressed(args.output,**weights)
rng=np.random.default_rng(27)
x=rng.normal(size=(6,64,128)).astype('float32'); x[:,:,126:]=rng.integers(0,2,(6,64,2))
np.savez(args.output.with_name('parity.npz'),x=x,expected=m(x,training=False).numpy())
print('Exported fixed weights and 6 deterministic inference parity cases')
