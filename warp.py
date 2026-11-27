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

    # 사람의 어깨와 골반 좌표
    dst_pts = np.float32([
        body_points["l_shoulder"],
        body_points["r_shoulder"],
        body_points["r_hip"],
        body_points["l_hip"]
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
        "l_hip": [57, 1063],
        "r_hip": [1440, 1063],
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