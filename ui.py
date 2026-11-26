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
    # TODO2: 썸네일 리사이즈 및 세로 배치, _thumbnail_boxes 기록, 선택 항목 강조
    # TODO3 (선택): '내 옷 추가' 버튼 및 rembg 연동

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