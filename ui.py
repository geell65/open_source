import cv2
import numpy as np

_selected_idx = 0
_thumbnail_boxes = []  # [(x1, y1, x2, y2, idx), ...]


def mouse_callback(event, x, y, flags, param):
    """
    마우스 왼쪽 버튼 클릭 시 우측 패널의 어떤 옷 썸네일을 눌렀는지 판별합니다.
    """
    global _selected_idx
    if event == cv2.EVENT_LBUTTONDOWN:
        for x1, y1, x2, y2, idx in _thumbnail_boxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                _selected_idx = idx
                break


def _overlay_rgba(bg, fg, x, y):
    """bg(BGR)의 (x, y) 위치에 fg(BGRA 또는 BGR) 이미지를 합성합니다."""
    fh, fw = fg.shape[:2]
    bh, bw = bg.shape[:2]

    if x >= bw or y >= bh or x + fw <= 0 or y + fh <= 0:
        return

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + fw, bw), min(y + fh, bh)
    fg_crop = fg[y1 - y : y2 - y, x1 - x : x2 - x]
    roi = bg[y1:y2, x1:x2]

    if fg_crop.shape[2] == 4:
        alpha = fg_crop[:, :, 3:4].astype(np.float32) / 255.0
        fg_bgr = fg_crop[:, :, :3].astype(np.float32)
        blended = alpha * fg_bgr + (1.0 - alpha) * roi.astype(np.float32)
        bg[y1:y2, x1:x2] = blended.astype(np.uint8)
    else:
        bg[y1:y2, x1:x2] = fg_crop[:, :, :3]


def draw_panel(frame, clothes_list):
    """
    화면 오른쪽에 옷 썸네일 목록을 그리고, 현재 선택된 옷의 인덱스 번호를 반환합니다.
    """
    global _thumbnail_boxes
    _thumbnail_boxes = []

    if not clothes_list:
        return 0

    h, w, _ = frame.shape

    # TODO1: 화면 우측에 반투명 배경 패널 그리기
    panel_w = 130
    panel_x1 = max(0, w - panel_w)
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, 0), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # TODO2: 썸네일 리사이즈 및 세로 배치, _thumbnail_boxes 기록, 선택 항목 강조
    thumb_size = 80
    margin = 16
    start_y = 20

    for idx, cloth in enumerate(clothes_list):
        if cloth is None:
            continue

        x1 = panel_x1 + (panel_w - thumb_size) // 2
        y1 = start_y + idx * (thumb_size + margin)
        x2 = x1 + thumb_size
        y2 = y1 + thumb_size

        if y2 > h - 10:
            break

        thumb = cv2.resize(cloth, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
        _overlay_rgba(frame, thumb, x1, y1)
        _thumbnail_boxes.append((x1, y1, x2, y2, idx))

        if idx == _selected_idx:
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 0), 3)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)

    # TODO3 (선택): '내 옷 추가' 버튼 및 rembg 연동 시
    # clothes_list에 이미지를 추가할 때 main.py의 anchors_list에도 기본 앵커 좌표를 함께 추가해야 IndexError가 발생하지 않습니다.

    return _selected_idx


if __name__ == "__main__":
    window_name = "UI Panel Test"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    dummy_clothes = [
        np.full((200, 200, 4), (255, 100, 100, 255), dtype=np.uint8),
        np.full((200, 200, 4), (100, 255, 100, 255), dtype=np.uint8),
        np.full((200, 200, 4), (100, 100, 255, 255), dtype=np.uint8),
    ]

    while True:
        canvas = np.full((600, 800, 3), 50, dtype=np.uint8)
        selected = draw_panel(canvas, dummy_clothes)

        cv2.putText(canvas, f"Selected Cloth Index: {selected}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow(window_name, canvas)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
