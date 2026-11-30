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
    if not os.path.exists(json_path):
        print(f"[경고] 파일을 찾을 수 없습니다: {json_path}")
        return clothes_images, anchors_list

    base_dir = os.path.dirname(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data if isinstance(data, list) else data.get("clothes", data.get("items", []))

    for item in items:
        rel_path = item.get("file") or item.get("path") or item.get("image")
        anchors = item.get("anchors", {})
        if not rel_path:
            continue

        img_path = rel_path if os.path.exists(rel_path) else os.path.join(base_dir, rel_path)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[경고] 이미지를 불러올 수 없습니다: {img_path}")
            continue

        # TODO2: 로드한 이미지와 anchors를 clothes_images, anchors_list에 추가
        clothes_images.append(img)
        anchors_list.append(anchors)

    return clothes_images, anchors_list


def main():
    window_name = "Virtual Try-On"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    clothes_images, anchors_list = load_clothes_assets()

    # Windows에서는 필요 시 cv2.VideoCapture(0, cv2.CAP_DSHOW) 사용
    cap = cv2.VideoCapture(0)
    prev_time = 0
    show_debug = False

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
        if show_debug and body_points is not None:
            points = body_points.values() if isinstance(body_points, dict) else body_points
            for pt in points:
                if pt is not None and len(pt) >= 2:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)

        # 4. FPS 표시 (목표: 15fps 이상)
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            show_debug = not show_debug

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
