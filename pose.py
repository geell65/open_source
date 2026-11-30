from collections import deque
import time

import cv2
import mediapipe as mp


# MediaPipe Pose 초기화
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# 최근 5프레임의 좌표를 저장하는 큐
history = {
    "l_shoulder": deque(maxlen=5),
    "r_shoulder": deque(maxlen=5),
    "l_hip": deque(maxlen=5),
    "r_hip": deque(maxlen=5),
}

# 랜드마크 번호와 반환 딕셔너리의 키 연결
BODY_LANDMARKS = {
    "l_shoulder": 11,
    "r_shoulder": 12,
    "l_hip": 23,
    "r_hip": 24,
}

VISIBILITY_THRESHOLD = 0.5


def get_body_points(frame):
    """
    프레임에서 양쪽 어깨와 양쪽 골반의 픽셀 좌표를 추출하고
    최근 5프레임 이동평균으로 부드럽게 보정한다.

    반환:
        {
            'l_shoulder': (x, y),
            'r_shoulder': (x, y),
            'l_hip': (x, y),
            'r_hip': (x, y)
        }
        인식 실패 시 None
    """
    h, w, _ = frame.shape

    # OpenCV 프레임은 BGR이므로 MediaPipe 입력용 RGB로 변환
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    # 사람이 검출되지 않으면 이전 좌표가 남지 않도록 큐 초기화
    if not results.pose_landmarks:
        for points_queue in history.values():
            points_queue.clear()
        return None

    landmarks = results.pose_landmarks.landmark
    smoothed_points = {}

    for name, landmark_index in BODY_LANDMARKS.items():
        landmark = landmarks[landmark_index]

        # 가시성이 충분한 좌표만 새 표본으로 사용
        if landmark.visibility >= VISIBILITY_THRESHOLD:
            x = int(landmark.x * w)
            y = int(landmark.y * h)

            # 화면 밖으로 크게 벗어난 좌표가 그려지지 않도록 제한
            x = max(0, min(w - 1, x))
            y = max(0, min(h - 1, y))

            history[name].append((x, y))

        # 가시성이 낮으면 새 좌표를 반영하지 않고 기존 평균값 사용
        # 아직 유효한 기록이 한 번도 없다면 이번 프레임은 반환하지 않음
        if not history[name]:
            return None

        avg_x = int(sum(point[0] for point in history[name]) / len(history[name]))
        avg_y = int(sum(point[1] for point in history[name]) / len(history[name]))
        smoothed_points[name] = (avg_x, avg_y)

    return smoothed_points


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("웹캠을 열 수 없습니다. 카메라 연결과 권한을 확인하세요.")
    else:
        prev_time = 0.0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("웹캠 프레임을 읽을 수 없습니다.")
                    break

                points = get_body_points(frame)

                # 어깨와 골반 좌표를 빨간 점으로 표시
                if points is not None:
                    for point in points.values():
                        cv2.circle(frame, point, 8, (0, 0, 255), -1)

                # FPS 계산 및 좌측 상단 표시
                curr_time = time.time()
                fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
                prev_time = curr_time

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("Pose Estimation Test", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            pose.close()
