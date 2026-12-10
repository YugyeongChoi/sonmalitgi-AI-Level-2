"""Exercise the actual angle extraction and number-7 feedback rules."""
import math
import numpy as np
import pytest
from beginner_v4.feedback_engine import FeedbackEngine


def seven_raw(ring=30,pinky=38):
 hand=np.zeros((21,3),dtype=np.float32)
 for base,x,angle in [(2,.5,140),(5,.2,176),(9,0,172),(13,-.2,ring),(17,-.4,pinky)]:
  a=math.radians(angle)
  hand[base]=[x,1,0];hand[base+1]=[x,2,0]
  hand[base+2]=[x+math.sin(a),2-math.cos(a),0]
  if base!=2:hand[base+3]=hand[base+2]+[.05,.05,0]
 # Keep all coordinates inside the camera; uniform scale preserves angles.
 hand=hand*.15+[.4,.15,0]
 raw=np.zeros((8,128),np.float32);raw[:,63:126]=hand.reshape(-1);raw[:,127]=1
 return raw

@pytest.mark.parametrize('ring,pinky,finger',[(130,38,'약지'),(30,130,'새끼')])
def test_partly_open_required_fingers_get_correction(ring,pinky,finger):
 r=FeedbackEngine().analyze(seven_raw(ring,pinky),7)
 assert r['status']=='correction_needed' and finger in r['feedback'][0]
 assert '구부리세요' in r['feedback'][0]
 assert r['details'][0]['max']==110


def test_folded_seven_fingers_do_not_get_false_corrections():
 r=FeedbackEngine().analyze(seven_raw(30,38),7)
 assert r['status']=='within_reference'


def test_other_numbers_keep_existing_folded_limit():
 r=FeedbackEngine().analyze(seven_raw(130,130),1)
 assert not any(v['feature'] in ('ring_angle','pinky_angle') for v in r['all_violations'])
