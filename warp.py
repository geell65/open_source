import cv2
import numpy as np


def overlay_clothes(frame, clothes_png, anchors, body_points):
    """
    신체 좌표(body_points)에 맞춰 투명 배경 의류 이미지(clothes_png)를
    투시 변환(Perspective Transform)한 뒤 알파 블렌딩으로 합성합니다.
    반환값: 옷이 합성된 frame
    """
    if frame is None or clothes_png is None or body_points is None:
        return frame

    if clothes_png.ndim != 3 or clothes_png.shape[2] != 4:
        raise ValueError("옷 이미지는 투명 배경 PNG여야 합니다.")

    h, w = frame.shape[:2]
    ch, cw = clothes_png.shape[:2]

    # 옷 이미지의 기준 좌표
    if anchors is None:
        src_pts = np.float32([
            [0, 0],
            [cw - 1, 0],
            [cw - 1, ch - 1],
            [0, ch - 1]
        ])
    else:
        src_pts = np.float32([
            anchors["l_shoulder"],
            anchors["r_shoulder"],
            anchors["r_hip"],
            anchors["l_hip"]
        ])

    # 사람의 어깨와 골반 좌표 추출
    ls = np.array(body_points["l_shoulder"], dtype=np.float32)
    rs = np.array(body_points["r_shoulder"], dtype=np.float32)
    lh = np.array(body_points["l_hip"], dtype=np.float32)
    rh = np.array(body_points["r_hip"], dtype=np.float32)

    # 화면 기준 왼쪽(x가 작은 쪽)과 오른쪽(x가 큰 쪽) 정렬
    if ls[0] <= rs[0]:
        left_s, right_s = ls, rs
        left_h, right_h = lh, rh
    else:
        left_s, right_s = rs, ls
        left_h, right_h = rh, lh

    # 어깨 벡터와 수직 방향(위쪽) 벡터 계산 -> 몸이 기울어도 옷 각도가 따라감
    shoulder_vec = right_s - left_s
    shoulder_w = np.linalg.norm(shoulder_vec) + 1e-6
    shoulder_unit = shoulder_vec / shoulder_w

    # 화면 좌표계(y 아래 방향) 기준 '위쪽' 방향 벡터
    up_unit = np.array([shoulder_unit[1], -shoulder_unit[0]], dtype=np.float32)
    if up_unit[1] > 0:
        up_unit = -up_unit

    torso_h = (left_h[1] + right_h[1]) * 0.5 - (left_s[1] + right_s[1]) * 0.5
    torso_h = max(torso_h, shoulder_w * 0.8)

    # 어깨 바깥/소매 쪽은 넓히고, 위·아래 비율은 티셔츠와 후드티 균형에 맞게 설정
    side_expand = shoulder_w * 0.42
    up_lift = torso_h * 0.10
    bottom_drop = torso_h * 0.12
    hem_side_expand = shoulder_w * 0.30

    dst_left_s = left_s - shoulder_unit * side_expand + up_unit * up_lift
    dst_right_s = right_s + shoulder_unit * side_expand + up_unit * up_lift

    left_hip_x = min(left_h[0], left_s[0]) - hem_side_expand
    right_hip_x = max(right_h[0], right_s[0]) + hem_side_expand
    hip_y = max(left_h[1], right_h[1]) + bottom_drop

    dst_left_h = [left_hip_x, hip_y]
    dst_right_h = [right_hip_x, hip_y]

    dst_pts = np.float32([
        dst_left_s,
        dst_right_s,
        dst_right_h,
        dst_left_h
    ])

    # 원근 변환 행렬 계산
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # 옷 이미지 색상 채널 변형
    warped_color = cv2.warpPerspective(
        clothes_png[:, :, :3],
        matrix,
        (w, h)
    )

    # 옷 이미지 투명도 채널 변형
    warped_alpha = cv2.warpPerspective(
        clothes_png[:, :, 3],
        matrix,
        (w, h)
    )

    # 알파 블렌딩
    alpha = warped_alpha.astype(np.float32) / 255.0
    alpha = np.expand_dims(alpha, axis=2)

    background = frame.astype(np.float32)
    foreground = warped_color.astype(np.float32)

    result = foreground * alpha + background * (1 - alpha)

    return np.clip(result, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    bg_frame = np.full((600, 800, 3), 220, dtype=np.uint8)

    clothes = cv2.imread(
        "assets/clothes/shirt1.png",
        cv2.IMREAD_UNCHANGED
    )

    sample_anchors = {
        "l_shoulder": [57, 9],
        "r_shoulder": [1440, 9],
        "l_hip": [57, 1055],
        "r_hip": [1440, 1055],
    }

    fixed_body_points = {
        "l_shoulder": (280, 150),
        "r_shoulder": (520, 160),
        "l_hip": (300, 450),
        "r_hip": (500, 450),
    }

    result = overlay_clothes(
        bg_frame,
        clothes,
        sample_anchors,
        fixed_body_points
    )

    cv2.imshow("Warping Test", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()