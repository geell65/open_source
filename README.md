\# open\_source



OpenCV 기반 웹캠 실시간 가상 의류 오버레이(Virtual Try-On)



노트북 웹캠 앞에 서면 선택한 옷이 내 몸 위에 실시간으로 입혀져 보이는 프로그램입니다.

MediaPipe Pose로 어깨·골반 위치를 찾고, OpenCV로 옷 이미지를 몸에 맞게 변형해 합성합니다.



\## 팀 (오픈소스기초설계 1반 8팀)



| 이름 | 역할 | 브랜치 | 담당 파일 |

| --- | --- | --- | --- |

| 문수찬 (팀장) | UI, 옷 데이터, 최종 통합 | feature/ui | ui.py, main.py, assets/ |

| 홍하랑 | 웹캠, 포즈 인식, 스무딩 | feature/pose-estimation | pose.py |

| 안현진 | 옷 워핑, 알파 블렌딩 | feature/image-warping | warp.py |



\## 폴더 구조



&#x20;   open\_source/

&#x20;   ├── main.py          # 전체 실행 및 모듈 통합

&#x20;   ├── pose.py          # 웹캠, MediaPipe 신체 좌표 추출

&#x20;   ├── warp.py          # 옷 투시 변환 및 알파 블렌딩

&#x20;   ├── ui.py            # 옷 선택 패널, 마우스 클릭 처리

&#x20;   ├── assets/clothes/  # 옷 PNG, anchors.json

&#x20;   ├── docs/

&#x20;   ├── requirements.txt

&#x20;   └── README.md



\## 함수 약속



\- pose.py: get\_body\_points(frame) -> {l\_shoulder, r\_shoulder, l\_hip, r\_hip}, 인식 실패 시 None

\- warp.py: overlay\_clothes(frame, clothes\_png, anchors, body\_points) -> 합성된 frame

\- ui.py: draw\_panel(frame, clothes\_list) -> 선택된 옷 번호, mouse\_callback

\- main.py: 위 모듈을 불러와 실시간 루프 실행



\## 실행 방법



Python 3.11 권장



&#x20;   git clone https://github.com/geell65/open\_source.git

&#x20;   cd open\_source

&#x20;   python -m venv venv

&#x20;   source venv/Scripts/activate      # Windows (Git Bash)

&#x20;   # source venv/bin/activate        # Linux

&#x20;   python -m pip install -r requirements.txt

&#x20;   python main.py



종료는 화면에서 q 키입니다.



리눅스에서 requirements.txt 설치가 실패하면 아래로 직접 설치합니다.



&#x20;   pip install "mediapipe==0.10.14" "numpy<2" opencv-python



\## Git 규칙



\- main에 직접 push 금지, 항상 브랜치 + Pull Request

\- 작업 시작 전 git pull origin main

\- 브랜치 이름: feature/기능이름

\- 같은 파일을 동시에 수정하지 않기

\- 커밋 메시지 접두어: feat: / fix: / docs: / chore:

\- 파일명은 영어 소문자

\- 영상, 모델 파일, venv 등 큰 파일은 올리지 않기

