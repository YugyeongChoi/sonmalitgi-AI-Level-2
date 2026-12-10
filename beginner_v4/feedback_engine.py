from pathlib import Path
import json

import numpy as np

from .geometry import (
    FEATURE_NAMES,
    extract_sequence_features,
)


BASE_DIR = Path(__file__).resolve().parent
PROFILE_PATH = BASE_DIR / "reference_profiles.json"

MIN_VALID_FRAMES = 8
MAX_FEEDBACK = 1

EXTENDED_MEDIAN = 155.0
FLEXED_MEDIAN = 110.0

ANGLE_MARGIN = 15.0
DISTANCE_MARGIN = 0.15

CLASS_1_INDEX_MIN = 174.0
THUMB_INDEX_MAX = 0.220

MIN_FLEXED_UPPER = 140.0
# 7의 약지·새끼손가락은 부분적으로 펴진 상태도 교정한다.
CLASS_7_FLEXED_UPPER = 110.0

FINGER_NAMES = {
    "index_angle": "검지 손가락",
    "middle_angle": "중지 손가락",
    "ring_angle": "약지 손가락",
    "pinky_angle": "새끼손가락",
}


class FeedbackEngine:

    def __init__(self, profile_path=PROFILE_PATH):

        with open(profile_path, encoding="utf-8") as f:
            self.profiles = json.load(f)


    def analyze(self, landmark_sequence, target):

        target = int(target)

        if str(target) not in self.profiles:
            raise ValueError("Target must be 1-12")

        features = extract_sequence_features(
            landmark_sequence
        )

        valid_frames = len(features)

        if valid_frames < MIN_VALID_FRAMES:

            return {
                "target": target,
                "status": "insufficient_landmarks",
                "valid_frames": valid_frames,
                "checked_features": 0,
                "feedback": [
                    "손이 카메라에 잘 보이도록 해주세요."
                ],
                "details": [],
            }


        # 중앙 50% 구간의 Median
        start = valid_frames // 4
        end = valid_frames - start

        representative = np.median(
            features[start:end],
            axis=0,
        )

        values = {
            name: float(representative[i])
            for i, name in enumerate(FEATURE_NAMES)
        }

        rules = self.profiles[str(target)]["rules"]

        violations = []
        checked_features = 0


        # ==========================================
        # Joint Angle Feedback
        # ==========================================

        for name, finger in FINGER_NAMES.items():

            rule = rules[name]

            if not rule["enabled"]:
                continue

            value = values[name]
            median = rule["median"]

            # 펴야 하는 손가락
            if median >= EXTENDED_MEDIAN:

                lower = max(
                    140.0,
                    rule["min"] - ANGLE_MARGIN,
                )

                # Class-specific threshold
                if target == 1 and name == "index_angle":
                    lower = CLASS_1_INDEX_MIN

                upper = 180.0

                checked_features += 1

                if value >= lower:
                    continue

                deviation = lower - value

                message = f"{finger}을 더 펴세요."

                direction = "low"


            # 구부려야 하는 손가락
            elif median <= FLEXED_MEDIAN:

                lower = 0.0

                upper = min(
                    180.0,
                    max(
                        MIN_FLEXED_UPPER,
                        rule["max"] + ANGLE_MARGIN,
                    ),
                )

                if target == 7 and name in ("ring_angle", "pinky_angle"):
                    upper = CLASS_7_FLEXED_UPPER

                checked_features += 1

                if value <= upper:
                    continue

                deviation = value - upper

                message = f"{finger}을 더 구부리세요."

                direction = "high"

            else:
                continue


            violations.append({
                "feature": name,
                "value": value,
                "min": lower,
                "max": upper,
                "direction": direction,
                "deviation": float(deviation),
                "severity": float(
                    deviation / ANGLE_MARGIN
                ),
                "message": message,
            })


        # ==========================================
        # Finger Distance Feedback
        # 숫자 10의 엄지-검지 거리만 사용
        # ==========================================

        if target == 10:

            name = "thumb_index_distance"
            rule = rules[name]

            if rule["enabled"]:

                value = values[name]

                upper = (
                    THUMB_INDEX_MAX
                )

                checked_features += 1

                if value > upper:

                    deviation = value - upper

                    violations.append({
                        "feature": name,
                        "value": value,
                        "min": 0.0,
                        "max": upper,
                        "direction": "high",
                        "deviation": float(deviation),
                        "severity": float(
                            deviation / DISTANCE_MARGIN
                        ),
                        "message": (
                            "엄지와 검지를 더 가까이 붙이세요."
                        ),
                    })


        # ==========================================
        # Feedback Priority
        # ==========================================

        violations.sort(
            key=lambda item: (
                not item["feature"].endswith("_angle"),
                -item["severity"],
            )
        )

        selected = violations[:MAX_FEEDBACK]

        if selected:

            status = "correction_needed"

            feedback = [
                item["message"]
                for item in selected
            ]

        elif checked_features == 0:

            status = "not_evaluated"

            feedback = [
                "평가 가능한 자세 교정 기준이 부족합니다."
            ]

        else:

            status = "within_reference"

            feedback = [
                "뚜렷한 손 모양 교정 사항이 없습니다."
            ]


        return {
            "target": target,
            "status": status,
            "valid_frames": valid_frames,
            "checked_features": checked_features,
            "feedback": feedback,
            "details": selected,
            "all_violations": violations,
            "features": values,
        }
