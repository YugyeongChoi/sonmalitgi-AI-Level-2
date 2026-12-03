import numpy as np


EPS = 1e-6

LEFT_SLICE = slice(0, 63)
RIGHT_SLICE = slice(63, 126)

LEFT_MASK = 126
RIGHT_MASK = 127


ANGLE_JOINTS = {
    "thumb_angle":  (2, 3, 4),
    "index_angle":  (5, 6, 7),
    "middle_angle": (9, 10, 11),
    "ring_angle":   (13, 14, 15),
    "pinky_angle":  (17, 18, 19),
}


DISTANCE_PAIRS = {
    "thumb_index_distance":  (4, 8),
    "index_middle_distance": (8, 12),
    "middle_ring_distance":  (12, 16),
    "ring_pinky_distance":   (16, 20),
}


FEATURE_NAMES = (
    list(ANGLE_JOINTS)
    + list(DISTANCE_PAIRS)
)


def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if denominator < EPS:
        return np.nan

    cosine = np.dot(ba, bc) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    return float(
        np.degrees(np.arccos(cosine))
    )


def extract_hand_features(hand):

    hand = np.asarray(
        hand, dtype=np.float32
    ).reshape(21, 3)

    hand_scale = np.linalg.norm(
        hand[9] - hand[0]
    )

    if hand_scale < EPS:
        return None

    features = []

    for a, b, c in ANGLE_JOINTS.values():

        angle = calculate_angle(
            hand[a], hand[b], hand[c]
        )

        features.append(angle)

    for a, b in DISTANCE_PAIRS.values():

        distance = (
            np.linalg.norm(hand[a] - hand[b])
            / hand_scale
        )

        features.append(distance)

    features = np.asarray(
        features, dtype=np.float32
    )

    if not np.isfinite(features).all():
        return None

    return features


def extract_sequence_features(sequence):

    sequence = np.asarray(
        sequence, dtype=np.float32
    )

    if sequence.ndim != 2 or sequence.shape[1] != 128:
        raise ValueError("Expected shape: (T, 128)")

    features = []

    for frame in sequence:

        if frame[RIGHT_MASK] <= 0.5:
            continue

        hand = frame[RIGHT_SLICE].reshape(21, 3)

        result = extract_hand_features(hand)

        if result is not None:
            features.append(result)

    if not features:
        return np.empty(
            (0, len(FEATURE_NAMES)),
            dtype=np.float32
        )

    return np.stack(features)
