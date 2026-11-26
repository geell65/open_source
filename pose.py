
from collections import deque
import time
import cv2
import mediapipe as mp

# TODO1: MediaPipe Pose 객체 초기화
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# TODO2: 최근 5프레임 좌표 저장용 큐 (이동평균 스무딩용)
history = {
    "l_shoulder": deque(maxlen=5),
    "r_shoulder": deque(maxlen=5),
    "l_hip": deque(maxlen=5),
    "r_hip": deque(maxlen=5),
}


def get_body_points(frame):
    """
    프레임에서 양쪽 어깨(11, 12)와 양쪽 골반(23, 24)의 픽셀 좌표를 추출합니다.
    반환값: {'l_shoulder': (x, y), 'r_shoulder': (x, y), 'l_hip': (x, y), 'r_hip': (x, y)}
    인식 실패 시 None 반환
    """
    # TODO 3: BGR -> RGB 변환 후 pose.process() 실행
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    # TODO 4: results.pose_landmarks가 없으면 None 반환
    if not results.pose_landmarks:
        return None

    # TODO 5: 랜드마크 11, 12, 23, 24 추출 후 (int(x * w), int(y * h)) 로 변환
    # TODO 6: 최근 5프레임 이동평균 스무딩 적용
    # TODO 7: 가시성(visibility)이 낮을 때 튀는 좌표 보정

    return None  


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    prev_time = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        points = get_body_points(frame)

        # TODO 8: points가 None이 아니면 4개 좌표에 빨간 점 그리기
        if points:
            for pt in points.values():
                cv2.circle(frame, pt, 8, (0, 0, 255), -1)

        # TODO 9: FPS 계산 후 좌측 상단에 표시 (목표: 15fps 이상)
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Pose Estimation Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()