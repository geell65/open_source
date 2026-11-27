
import json
import os
import time
import cv2
from pose import get_body_points
from ui import draw_panel, mouse_callback
from warp import overlay_clothes


def load_clothes_assets(json_path="assets/clothes/anchors.json"):
    """
    anchors.json을 읽고 투명 채널(Alpha)을 유지한 채 옷 PNG 이미지들을 불러옵니다.
    """
    clothes_images = []
    anchors_list = []

    # TODO1: json_path 열기 -> 각 항목의 file 경로에서 cv2.imread(..., cv2.IMREAD_UNCHANGED) 로드
    # TODO2: 로드한 이미지와 anchors를 clothes_images, anchors_list에 추가

    return clothes_images, anchors_list


def main():
    window_name = "Virtual Try-On"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    clothes_images, anchors_list = load_clothes_assets()

    # Windows에서는 필요 시 cv2.VideoCapture(0, cv2.CAP_DSHOW) 사용
    cap = cv2.VideoCapture(0)
    prev_time = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 1. 신체 좌표 추출 (pose.py)
        body_points = get_body_points(frame)

        # 2. 우측 UI 패널 + 선택된 옷 번호 (ui.py)
        selected_idx = draw_panel(frame, clothes_images)

        # 3. 선택된 옷을 신체 좌표에 합성 (warp.py)
        if clothes_images and body_points is not None:
            selected_cloth = clothes_images[selected_idx]
            selected_anchors = anchors_list[selected_idx]
            frame = overlay_clothes(frame, selected_cloth, selected_anchors, body_points)

        # TODO3: 'd' 키로 빨간 점 표시 on/off

        # 4. FPS 표시 (목표: 15fps 이상)
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()