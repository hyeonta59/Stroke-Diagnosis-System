# 🧠 AI 기반 뇌졸중 진단 보조 시스템

## 📌 Overview

<img width="782" height="282" alt="image" src="https://github.com/user-attachments/assets/411982bb-d245-4bd5-9b21-9f5f5b1918d6" />

응급 상황에서 골든타임 확보가 필수적인 뇌졸중 진단을 보조하기 위해 개발된 딥러닝 기반 통합 분석 시스템입니다.

뇌 CT 이미지 입력 시 정상, 출혈성, 허혈성 뇌졸중을 자동으로 분류하고, 병변 세그멘테이션 및 오버레이 시각화와 함께 출혈량·면적 비율 등 정량적 분석 데이터를 PyQt5 기반 GUI로 제공하도록 설계했습니다.

- **개발 기간:** 2025.03.05 – 2025.06.25
- **개발 인원:** 팀 프로젝트
- **담당 역할:** 뇌 CT 영상 전처리, U-Net 기반 병변 세그멘테이션 모델 개발·학습, PyQt5 UI 디자인 및 시스템 설계, 모델 연동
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

프로젝트에서 **뇌 CT 영상 전처리 파이프라인 구축, U-Net 세그멘테이션 모델 개발·학습, PyQt5 데스크톱 UI 설계 및 모델 연동**을 담당했습니다. 분류·분할·정량화 연산 결과가 직관적인 화면에 연결되도록 구성했습니다.

- **영상 전처리 파이프라인:** HSV 기반 오버레이 마스크 추출, 256×256 크기 리사이즈(`INTER_NEAREST` / `INTER_LINEAR`) 및 학습/검증(80:20, `seed=42`) 데이터셋 파이프라인 구축
- **병변 세그멘테이션 모델:** U-Net(`resnet34` 인코더, `BCEWithLogitsLoss + Dice Loss`, `Adam`) 기반 뇌 CT 병변 영역 분할 모델 개발 및 학습 수행
- **UI 설계 및 모델 연동:** PyQt5 기반 메인 입력 화면 및 AI 진단 결과 화면 UI 디자인 시스템 설계, 분석 모델과 화면 간 연동 구현
- **시스템 통합:** CT 이미지 입력부터 모델 추론, 병변 분석 결과 출력까지 이어지는 진단 흐름 구현

---

## 👥 Team Contribution

팀원별 역할을 분담하여 뇌졸중 분류, 병변 세그멘테이션, 정량 분석 및 GUI 통합 기능을 개발했습니다.

| 구분 | 담당 업무 |
| --- | --- |
| **본인** | CT 영상 전처리, U-Net 세그멘테이션 모델 개발 및 학습, PyQt5 UI 설계 및 구현, 모델 연동 |
| **팀원 1** | CNN 기반 뇌졸중 분류 모델 개발 및 학습 |
| **팀원 2** | 출혈성·허혈성 뇌졸중 분석 기준 및 판정 로직 설정 |
| **팀원 3** | (실제 담당 팀원의 역할 및 구현 기능 작성) |

---

## 📊 Dataset

Kaggle Brain Stroke CT Dataset 기반의 뇌 CT 영상 및 오버레이 이미지를 활용해 전처리, 모델 학습, 그리고 PyQt5 GUI 기반 진단 흐름까지 이어지도록 구성했습니다.

### 데이터셋 구성

- **분류/전체 CT 데이터셋 (총 6,653장):** 정상(병변 없음) 4,428장, 출혈성(명확한 출혈 부위 존재) 1,094장, 허혈성(뇌 혈류 차단 부위 존재) 1,131장
- **병변 분할/전처리 활용 데이터:** 허혈성·출혈성 CT 이미지 2,223장 및 오버레이 이미지 2,223장

### 데이터셋 상세 정보

| 항목 | 내용 |
| --- | --- |
| **데이터 출처** | Kaggle Brain Stroke CT Dataset |
| **전체 이미지 수** | 6,653장 |
| **정상 이미지** | 4,428장 |
| **출혈성 이미지** | 1,094장 |
| **허혈성 이미지** | 1,131장 |
| **세그멘테이션 활용 데이터** | CT 이미지 2,223장, 오버레이 이미지 2,223장 |

---

## 🔄 Data Preprocessing

뇌 CT 영상과 병변 영역을 나타내는 오버레이 이미지가 모델 학습에 활용될 수 있도록 영상 전처리 과정을 수행했습니다.

### 1. CT 이미지 및 오버레이 데이터 수집

- 뇌 CT 원본 이미지와 대응되는 오버레이 이미지 구성
- HSV 색상 공간을 활용한 병변 마스크 추출
- CT 이미지와 병변 마스크 간 대응 관계 유지

### 2. 병변 마스크 추출

- HSV 색상 범위를 이용한 오버레이 영역 추출
- 병변 영역을 학습용 마스크 데이터로 변환
- CT 영상과 마스크 이미지의 크기 및 위치 정렬

(HSV 색상 범위에 따른 마스크 추출 과정 또는 추출 전후 이미지)

### 3. 이미지 크기 조정 및 데이터 변환

- 이미지 크기: 256×256
- CT 이미지: `INTER_LINEAR`
- 병변 마스크: `INTER_NEAREST`
- 모델 입력 형태에 맞게 이미지 데이터 변환

<img width="835" height="310" alt="image" src="https://github.com/user-attachments/assets/567f5f16-438b-444f-9abd-4f2f7ca0445e" />


### 4. 학습 및 검증 데이터 분리

- 학습 데이터와 검증 데이터 비율: 80:20
- Random Seed: `42`
- 학습 및 검증 데이터셋 구성

```python
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)
transform_train = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```
---

## 🧠 Model Architecture

<img width="662" height="487" alt="image" src="https://github.com/user-attachments/assets/b29e241a-02bf-4950-b842-8834754a6f86" />

### 1. CNN 기반 뇌졸중 분류 모델

<img width="948" height="498" alt="image" src="https://github.com/user-attachments/assets/c5097acc-4f5c-42c9-b76e-90bb76319f76" />

- **모델:** ResNeXt50_32x4d
- **담당:** 팀원
- **목적:** 정상·출혈성·허혈성 뇌졸중 분류
- **주요 기능:** 입력된 CT 영상의 뇌졸중 유형 판별


### 2. U-Net 기반 병변 세그멘테이션 모델

<img width="726" height="257" alt="image" src="https://github.com/user-attachments/assets/5b2e1c10-7b8f-4b12-baac-f34ecaeb395b" />

- **모델:** U-Net
- **Encoder:** ResNet34
- **담당:** 본인
- **Loss Function:** BCEWithLogitsLoss + Dice Loss
- **Optimizer:** Adam
- **목적:** 뇌 CT 영상 내 병변 영역 추출
- **주요 기능:** 병변 위치 탐지, 영역 분할 및 오버레이 시각화


### 3. 정량 분석 및 결과 처리

- **허혈성 분석:** 병변 면적 비율 계산 및 진행 단계 판정
- **출혈성 분석:** 병변 영역 기반 출혈량(cc) 계산 및 중증도 판정
- **결과 제공:** 분석 결과를 PyQt5 GUI로 전달

(병변 영역 추출부터 면적 및 출혈량 계산까지의 처리 흐름도)

---

## 🔬 Model Training

### 1. U-Net 모델 학습 환경

| 항목 | 설정 |
| --- | --- |
| **모델** | U-Net |
| **Encoder** | ResNet34 |
| **Input Size** | 256×256 |
| **Loss Function** | BCEWithLogitsLoss + Dice Loss |
| **Optimizer** | Adam |
| **Learning Rate** | (실제 사용한 학습률 입력) |
| **Batch Size** | (실제 배치 크기 입력) |
| **Epoch** | (실제 학습 횟수 입력) |
| **Train / Validation** | 80:20 |
| **Random Seed** | 42 |
| **Training Environment** | Google Colab |

### 2. 모델 학습 과정

- CT 영상과 병변 마스크 데이터 입력
- U-Net 모델 및 ResNet34 인코더 구성
- BCE Loss와 Dice Loss를 결합한 손실 함수 적용
- Adam Optimizer를 통한 가중치 업데이트
- 학습 데이터와 검증 데이터의 손실 변화 확인
- 학습 완료 후 모델 가중치 저장

(모델 학습 코드 또는 Google Colab 학습 화면)

(학습 Epoch별 Train Loss 및 Validation Loss 그래프)

(학습 과정 중 모델 성능 변화 그래프)

### 3. 학습 결과

| 항목 | 결과 |
| --- | --- |
| **최종 Train Loss** | (실제 결과 입력) |
| **최종 Validation Loss** | (실제 결과 입력) |
| **Best Epoch** | (최적 성능을 기록한 Epoch 입력) |
| **Best Validation Loss** | (실제 결과 입력) |
| **학습 소요 시간** | (실제 학습 시간 입력) |

(최종 학습 결과 또는 가장 성능이 좋았던 모델의 결과 화면)

---

## 📈 Model Performance

모델 학습 이후 검증 데이터를 활용하여 분류 및 병변 세그멘테이션 성능을 평가했습니다.

### 1. CNN 분류 모델 성능

- **모델:** ResNeXt50_32x4d
- **담당:** 팀원

| 평가 지표 | 결과 |
| --- | --- |
| **Accuracy** | (실제 측정값) |
| **Precision** | (실제 측정값) |
| **Recall** | (실제 측정값) |
| **F1-score** | (실제 측정값) |

(Confusion Matrix 이미지)

(클래스별 Precision, Recall, F1-score 결과표)

(정상·출혈성·허혈성 분류 예측 결과 이미지)

### 2. U-Net 세그멘테이션 모델 성능

- **모델:** U-Net (ResNet34 Encoder)
- **담당:** 본인

| 평가 지표 | 결과 |
| --- | --- |
| **Dice Score** | (실제 측정값) |
| **IoU** | (실제 측정값) |
| **Validation Loss** | (실제 측정값) |

(학습 및 검증 성능 평가 결과)

(Ground Truth와 Prediction의 병변 영역 비교 이미지)

### 3. 모델 예측 결과 비교

(원본 CT 이미지 / 실제 병변 마스크 / 모델 예측 마스크 / 오버레이 결과를 나란히 배치)

(정상·출혈성·허혈성 각각의 실제 예측 결과 이미지)

---

## 🔍 Inference & Visualization

학습된 CNN 분류 모델과 U-Net 세그멘테이션 모델을 통합하여 뇌 CT 영상 입력에 따른 자동 분석 및 시각화 기능을 구현했습니다.

### 전체 진단 처리 흐름

1. 뇌 CT 이미지 입력
2. 영상 전처리 및 모델 입력 데이터 생성
3. CNN 기반 정상·출혈성·허혈성 분류
4. U-Net 기반 병변 영역 추출
5. 병변 오버레이 시각화
6. 허혈성 병변 면적 비율 및 출혈량 계산
7. 분석 결과를 GUI에 출력

(CT 이미지 입력부터 최종 분석 결과 출력까지의 전체 처리 흐름도)

### 병변 영역 추출 및 시각화

- CT 이미지에서 병변 영역 추출
- 예측 마스크를 원본 CT 영상에 오버레이
- 실제 병변 위치와 모델 예측 결과 비교

(원본 CT / 예측 마스크 / 오버레이 결과 이미지)

### 정량 분석 결과

- **허혈성:** 전체 뇌 실질 면적 대비 병변 면적 비율 환산 및 진행 단계 판정
- **출혈성:** 병변 영역 기반 출혈량(cc) 계산 및 중증도 판정

(허혈성 병변 면적 및 비율 계산 결과 화면)

(출혈량 계산 결과 및 중증도 판정 화면)

---

## 🏗️ System Architecture

<img width="662" height="487" alt="image" src="https://github.com/user-attachments/assets/b29e241a-02bf-4950-b842-8834754a6f86" />

뇌 CT 입력 영상에 대해 분류 모델과 세그멘테이션 모델을 거쳐 병변 시각화와 정량 지표를 도출하고 PyQt5 GUI로 전달하는 분석 파이프라인 구조입니다.

- **분류 파이프라인:** CNN 기반 모델(ResNeXt50_32x4d)을 통한 정상·출혈성·허혈성 뇌졸중 자동 분류
- **세그멘테이션 파이프라인:** U-Net(ResNet34) 기반 뇌 CT 병변 영역 추출 및 오버레이 시각화
- **정량 분석 및 GUI:** 허혈성 병변 면적 비율 및 진행 단계 산출, 출혈량(cc) 계산 및 PyQt5 화면 출력

(전체 시스템 아키텍처 이미지: CT 입력, 전처리, CNN, U-Net, 정량 분석, GUI 간 연결 관계)

---

## 🖼️ UI & Visualization

진단 보조 과정에서 의료진이 CT 영상과 분석 결과를 직관적으로 확인할 수 있도록 PyQt5 기반 데스크톱 화면과 세부 분석 기준을 구성했습니다.

### 1. 메인 입력 화면 (`StrokeDiagnosisUI`)

- 환자 번호 및 CT 촬영일 입력
- CT 이미지 불러오기 (`QFileDialog`)
- AI 진단 시작 버튼 및 안내 영역 구성

<img width="475" height="340" alt="image" src="https://github.com/user-attachments/assets/bbdf5d18-b453-48c9-a4ec-fc480d4b5dcd" />

### 2. AI 진단 결과 화면 (`DiagnosisResultWindow`)

#### 정상 판별 결과

(정상 CT 입력 시 정상으로 판별된 결과 화면)

#### 허혈성(뇌경색) 분석 결과

- 전체 뇌 실질 면적 대비 병변 면적 비율 환산
- 진행 단계: 경미 `0~4%`, 중등도 `4~8%`, 중증 `8% 이상`

<img width="966" height="322" alt="image" src="https://github.com/user-attachments/assets/ae57ef8c-b4fb-466c-b388-fac2a222defe" />

#### 출혈성 분석 결과

- 병변 영역 기반 출혈량(cc) 계산
- 중증도 판정 결과 표시

<img width="972" height="327" alt="image" src="https://github.com/user-attachments/assets/3e9dbbce-1fe3-414e-b3ce-251ad68758b4" />

(정상·허혈성·출혈성 결과 화면을 한눈에 비교할 수 있는 UI 이미지)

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
```

