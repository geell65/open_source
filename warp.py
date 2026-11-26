import cv2
import numpy as np


def overlay_clothes(frame, clothes_png, anchors, body_points):
    """
    신체 좌표(body_points)에 맞춰 투명 배경 의류 이미지(clothes_png)를
    투시 변환(Perspective Transform)한 뒤 알파 블렌딩으로 합성합니다.
    반환값: 옷이 합성된 frame
    """
    if body_points is None or clothes_png is None:
        return frame

    h, w, _ = frame.shape

    # TODO1: src_pts, dst_pts를 np.float32로 구성 ([l_shoulder, r_shoulder, l_hip, r_hip])
    # TODO2: cv2.getPerspectiveTransform, cv2.warpPerspective로 옷 변형
    # TODO3: 알파 채널(0~255 -> 0.0~1.0)을 이용한 알파 블렌딩
    # TODO4: 신체 비율에 맞게 어깨 너비/기장 오프셋 조정
    # TODO5 (선택): 팔 가림 완화를 위한 세그멘테이션 마스크 적용

    return frame


if __name__ == "__main__":
    bg_frame = np.full((600, 800, 3), 220, dtype=np.uint8)
    clothes = cv2.imread("assets/clothes/shirt1.png", cv2.IMREAD_UNCHANGED)

    sample_anchors = {
        "l_shoulder": [100, 80],
        "r_shoulder": [400, 80],
        "l_hip": [120, 450],
        "r_hip": [380, 450],
    }
    fixed_body_points = {
        "l_shoulder": (280, 150),
        "r_shoulder": (520, 160),
        "l_hip": (300, 450),
        "r_hip": (500, 450),
    }

    result = overlay_clothes(bg_frame, clothes, sample_anchors, fixed_body_points)
    cv2.imshow("Warping Test", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()