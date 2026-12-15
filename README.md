# 🧠 AI 기반 뇌졸중 진단 보조 시스템

## 📌 Overview
<img width="782" height="282" alt="image" src="https://github.com/user-attachments/assets/411982bb-d245-4bd5-9b21-9f5f5b1918d6" />

응급 상황에서 골든타임 확보가 필수적인 뇌졸중 진단을 보조하기 위해 개발된 딥러닝 기반 통합 분석 시스템입니다.

뇌 CT 이미지 입력 시 정상, 출혈성, 허혈성 뇌졸중을 자동으로 분류하고, 병변 세그멘테이션 및 오버레이 시각화와 함께 출혈량·면적 비율 등 정량적 분석 데이터를 PyQt5 기반 GUI로 제공하도록 설계했습니다.

- **개발 기간:** 2025.03.05 – 2025.06.25
- **개발 인원:** 팀 프로젝트
- **담당 역할:** 뇌 CT 영상 전처리, U-Net 기반 병변 위치 탐지 및 세그멘테이션 모델 개발·학습, PyQt5 UI 디자인 시스템 설계 및 모델 연동 총괄
- **주요 기능:** 뇌졸중 유형 자동 분류, 병변 세그멘테이션 및 오버레이 시각화, 허혈성 병변 면적 비율 산출, 출혈량(cc) 계산 및 중증도 판정, PyQt5 기반 진단 보조 GUI

---

## 🛠️ Tech Stack

| 구분 | 기술 |
| --- | --- |
| **Language & DL** | Python, PyTorch, torchvision, Segmentation Models PyTorch (SMP) |
| **Vision & Math** | OpenCV, NumPy, SciPy (ConvexHull), Albumentations |
| **GUI & Tools** | PyQt5, Google Colab, VS Code, Jupyter Notebook, Git, GitHub |

---

## 💡 Contribution

프로젝트에서 **뇌 CT 영상 전처리 파이프라인 구축, U-Net 세그멘테이션 모델 개발·학습, PyQt5 데스크톱 UI 설계 및 모델 연동 총괄**을 담당했습니다. 분류·분할·정량화 연산 결과가 직관적인 화면에 연결되도록 구성했습니다.

- **영상 전처리 파이프라인:** HSV 기반 오버레이 마스크 추출, 256×256 크기 리사이즈(`INTER_NEAREST` / `INTER_LINEAR`) 및 학습/검증(80:20, `seed=42`) 데이터셋 파이프라인 구축
- **병변 탐지 및 세그멘테이션 모델:** U-Net(`resnet34` 인코더, `BCEWithLogitsLoss + Dice Loss`, `Adam`) 기반 뇌 CT 병변 영역 분할 모델 개발 및 학습 수행
- **UI 설계 및 모델 연동:** PyQt5 기반 메인 입력 화면 및 AI 진단 결과 화면 UI 디자인 시스템 설계 및 분석 모델과 화면 간 연동 구현 총괄

---

## 📊 Dataset 
<img width="835" height="310" alt="image" src="https://github.com/user-attachments/assets/567f5f16-438b-444f-9abd-4f2f7ca0445e" />

Kaggle Brain Stroke CT Dataset 기반의 뇌 CT 영상 및 오버레이 이미지를 활용해 전처리, 모델 학습, 그리고 PyQt5 GUI 기반 진단 흐름까지 이어지도록 구성했습니다.

- **데이터셋 구성**
  - **분류/전체 CT 데이터셋 (총 6,653장):** 정상(병변 없음) 4,428장, 출혈성(명확한 출혈 부위 존재) 1,094장, 허혈성(뇌 혈류 차단 부위 존재) 1,131장
  - **병변 분할/전처리 활용 데이터:** 허혈성·출혈성 CT 이미지 2,223장 및 오버레이 이미지 2,223장
- **모델 학습 및 통합 흐름**
  - 허혈성·출혈성·정상 CT 이미지 입력 → 전처리 → U-Net 모델 학습 및 CNN 기반 모델 학습 → 모델 통합
- **애플리케이션 실행 및 진단 흐름 (PyQt5)**
  - 프로그램 실행 → 뇌 CT 이미지 등록 → 모델 불러오기 → 정상 여부 판별 (`Yes`: 정상 표시 화면 / `No`: 허혈성·출혈성 뇌졸중 분류 → 병변 부위 분석 및 표시 → 면적/퍼센트 계산 및 진행도 분석 → 시각적 화면 제공)

---

## 🏗️ Architecture

<img width="662" height="487" alt="image" src="https://github.com/user-attachments/assets/b29e241a-02bf-4950-b842-8834754a6f86" />

뇌 CT 입력 영상에 대해 분류 모델과 세그멘테이션 모델을 거쳐 병변 시각화와 정량 지표를 도출하고 PyQt5 GUI로 전달하는 분석 파이프라인 구조입니다.

- **분류 파이프라인:** CNN 기반 모델(ResNeXt50_32x4d)을 통한 정상·출혈성·허혈성 뇌졸중 자동 분류
- **세그멘테이션 파이프라인:** U-Net(ResNet34) 기반 뇌 CT 병변 영역 추출 및 오버레이 시각화
- **정량 분석 및 GUI:** 허혈성 병변 면적 비율 및 진행 단계 산출, 출혈량(cc) 계산 및 PyQt5 화면 출력

---

## 🖼️ UI & Visualization

진단 보조 과정에서 의료진이 CT 영상과 분석 결과를 직관적으로 확인할 수 있도록 PyQt5 기반 데스크톱 화면과 세부 분석 기준을 구성했습니다.

- **메인 입력 화면 (`StrokeDiagnosisUI`):** 환자 번호 및 CT 촬영일 입력, CT 이미지 불러오기(`QFileDialog`), AI 진단 시작 버튼 및 안내 영역 구성

<img width="475" height="340" alt="image" src="https://github.com/user-attachments/assets/bbdf5d18-b453-48c9-a4ec-fc480d4b5dcd" />

- **AI 진단 결과 화면 (`DiagnosisResultWindow`):** 
- **허혈성(뇌경색) 분석 기준:** 전체 뇌 실질 면적 대비 병변 면적 비율 환산 및 진행 단계(경미 `0~4%`, 중등도 `4~8%`, 중증 `8% 이상`) 판정
- <img width="966" height="322" alt="image" src="https://github.com/user-attachments/assets/ae57ef8c-b4fb-466c-b388-fac2a222defe" />

- **출혈성 분석 지표:** 병변 영역 기반 출혈량(cc) 계산 및 중증도 판정 결과 표시
<img width="972" height="327" alt="image" src="https://github.com/user-attachments/assets/3e9dbbce-1fe3-414e-b3ce-251ad68758b4" />

---

## 💡 Motivation & Expected Impact

뇌졸중은 신속하고 정확한 초기 진단이 환자의 예후를 좌우하므로, 분류부터 병변 분할과 정량 수치 제공까지 한 번에 지원하는 진단 보조 도구를 구현하고자 했습니다.

- **신속한 판독 지원:** 응급 뇌 CT 분석 과정 효율화로 골든타임 확보 지원
- **객관적 지표 제공:** 병변 오버레이와 출혈량·면적 비율 시각화를 통한 임상 판단 보조
- **통합 분석 환경:** 모델 추론과 정량 산출을 데스크톱 UI에서 한눈에 확인할 수 있도록 구성

---

## 💾 Model Weights (Pre-trained Models)

프로젝트 구동에 필요한 딥러닝 모델 가중치 파일(`.pth`)은 아래 링크에서 다운로드할 수 있습니다.

- [CNN 분류 모델 가중치 다운로드](https://drive.google.com/drive/folders/1wIZMF5q6qcRiqW9tgTAJx1U1pMZq4Uk3?usp=drive_link)
- [U-Net 세그멘테이션 모델 가중치 다운로드](https://drive.google.com/drive/folders/1r8Cw7ZvKMOLe6HLExbLCxyYarkslqyHA?usp=drive_link)

---

## 📂 Structure

```text
Stroke-Diagnosis-System/
├── README.md
└── STROKE_1.0.0v.py
