from .fist_gate import driving_fists_visible, driving_motion_visible
from .evaluation import Evaluator

DRIVING_SEQUENCES = {"SEN0009": ("운전", "천천히"), "SEN0011": ("운전", "빨리")}
EXTRA_SEQUENCES = {"SEN0012": ("가다", "빨리"), "SEN0013": ("시간", "급하다"),
                   "SEN0017": ("약속", "늦다")}
SEQUENCES = {**DRIVING_SEQUENCES, **EXTRA_SEQUENCES}


def sequence_model(state, target):
    """A sentence is sequential only when its model supports both real word labels."""
    slot = "unit5_words" if target in DRIVING_SEQUENCES else "unit5_extra_words"
    model = getattr(state, slot, None)
    words = SEQUENCES.get(target)
    return model if words and model is not None and set(words) <= set(model.supported_ids) else None


class WordSequence:
    def __init__(self, target):
        self.target = target
        self.first, self.second = SEQUENCES[target]
        self.stage = 0
        self.judge = self._judge(self.first)

    @staticmethod
    def _judge(word):
        return Evaluator(word, threshold=.9, stable=3, require_calibrated=False)

    @property
    def window(self):
        return 12 if self.stage else 8

    def update(self, prediction, frames):
        if self.stage == 0 and self.first == "운전" and not driving_fists_visible(frames):
            self.judge.history.clear()
            return dict(result="RETRY", predicted_id=prediction.predicted_id,
                        confidence=prediction.confidence, recognized_words=[],
                        stable_count=0, stable_required=self.judge.history.maxlen,
                        stable_target=self.first,
                        feedback="운전은 두 손을 주먹 모양으로 표현해 주세요. 손가락을 굽히고 양손이 잘 보이도록 해 주세요.")
        if self.stage == 0 and self.first == "운전" and not driving_motion_visible(frames):
            self.judge.history.clear()
            return dict(result="RETRY", predicted_id=prediction.predicted_id,
                        confidence=prediction.confidence, recognized_words=[],
                        stable_count=0, stable_required=self.judge.history.maxlen,
                        stable_target=self.first,
                        feedback="양손 주먹을 유지하고, 운전 기준 영상처럼 핸들을 좌우로 돌리는 동작을 이어가세요.")
        result = self.judge.update(prediction)
        result["recognized_words"] = [self.first] if self.stage else []
        if result["result"] == "PASS":
            if self.stage:
                return dict(result, predicted_id=self.target,
                            recognized_words=[self.first, self.second])
            self.stage = 1
            self.judge = self._judge(self.second)
            # Keep the tail where a naturally connected second sign may have started.
            while len(frames) > 2:
                frames.popleft()
            return dict(result, result="RETRY", recognized_words=[self.first],
                        stable_count=0, stable_required=self.judge.history.maxlen,
                        stable_target=self.second,
                        feedback=f"‘{self.first}’를 인식했어요. 이어서 ‘{self.second}’를 표현해 주세요.")
        expected = self.second if self.stage else self.first
        if result["result"] != "CAPTURE_ERROR":
            result.update(result="RETRY", feedback=f"‘{expected}’를 표현해 주세요.")
        return result


class RepeatedWordSequence(WordSequence):
    """Each word needs three separate attempts, separated by rest or explicit restart.

    Three overlapping model confirmations establish ONE performance. Holding a
    matching pose, dropping detections, or sending repeated messages cannot rearm.
    """
    def __init__(self, target):
        super().__init__(target)
        self.success_count = 0
        self.success_required = 3
        self.waiting_for_reset = False
        self.rest_since = None
        self.rest_last = None
        self.required_hands = ()
        self.last_prediction = None
        self.finished = False
        self.needs_raise = False
        self.accepted_wrists = {}

    def prepare_next(self):
        """Explicit new attempt, like intermediate practice; never awards a count."""
        if not self.waiting_for_reset and not self.needs_raise:
            return False
        self.waiting_for_reset = self.needs_raise = False
        self.rest_since = self.rest_last = None
        self.judge.history.clear()
        return True

    def progress(self):
        return dict(result='PASS' if self.finished else 'RETRY',
                    predicted_id=self.target if self.finished else getattr(self.last_prediction, 'predicted_id', None),
                    confidence=getattr(self.last_prediction, 'confidence', 0),
                    count_mode='performances', evaluation_policy='advanced-three-per-word-v2', success_count=self.success_count,
                    success_required=self.success_required,
                    repetition_target=self.second if self.stage else self.first,
                    waiting_for_reset=self.waiting_for_reset or self.needs_raise,
                    preparation_stage="raise" if self.needs_raise else "lower" if self.waiting_for_reset else None,
                    recognized_words=[self.first, self.second] if self.finished else [self.first] if self.stage else [],
                    feedback='손을 잠시 내리거나 ‘다음 동작 시작’을 눌러 주세요.' if self.waiting_for_reset else '')

    def observe_frame(self, frame):
        if self.needs_raise:
            hands = [frame.get(key, []) for key in self.required_hands]
            if hands and all(len(p) == 21 for p in hands) and any(p[0]['y'] <= self.accepted_wrists.get(key, .68) + .04 for key, p in zip(self.required_hands, hands)):
                self.needs_raise = False
                return True
            return False
        if not self.waiting_for_reset:
            return False
        import math
        timestamp = frame.get('timestamp_ms')
        visible_rest = bool(self.required_hands)
        for key in self.required_hands:
            points = frame.get(key, [])
            visible_rest = visible_rest and len(points) == 21 and points[0]['y'] >= self.accepted_wrists.get(key, .7) + .10
        if (not visible_rest or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)):
            self.rest_since = self.rest_last = None
            return False
        if self.rest_last is None or not 0 < timestamp - self.rest_last <= 750:
            self.rest_since = timestamp
        self.rest_last = timestamp
        if timestamp - self.rest_since < 350:
            return False
        self.waiting_for_reset = False
        self.needs_raise = True
        self.rest_since = self.rest_last = None
        self.judge.history.clear()
        return True

    def update(self, prediction, frames):
        self.last_prediction = prediction
        if self.waiting_for_reset or self.needs_raise or self.finished:
            return self.progress()
        stage = self.stage
        hands = tuple(k for k in ('left_hand', 'right_hand')
                      if frames and len(frames[-1].get(k, [])) == 21)
        from statistics import median
        wrists = {key: median(f[key][0]['y'] for f in frames if len(f.get(key, [])) == 21) for key in hands}
        result = super().update(prediction, frames)
        confirmed = self.stage != stage or result['result'] == 'PASS'
        if confirmed:
            self.success_count += 1
            frames.clear()  # no samples from the accepted performance are reused
            if self.success_count < self.success_required:
                self.stage = stage
                self.judge = self._judge(self.second if stage else self.first)
                self.required_hands = hands
                self.accepted_wrists = wrists
                self.waiting_for_reset = True
                self.rest_since = self.rest_last = None
            elif stage == 0:
                self.success_count = 0
                self.judge = self._judge(self.second)
            else:
                self.finished = True
        progress = self.progress()
        # Stable confirmations are internal and never displayed as repetitions.
        progress['feedback'] = progress['feedback'] or result.get('feedback', '')
        return progress
