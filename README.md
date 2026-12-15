# 🧠 AI 기반 뇌졸중 진단 보조 시스템

## 📌 Overview

<img width="782" height="282" alt="image" src="https://github.com/user-attachments/assets/411982bb-d245-4bd5-9b21-9f5f5b1918d6" />

응급 상황에서 골든타임 확보가 필수적인 뇌졸중 진단을 보조하기 위해 개발된 딥러닝 기반 통합 분석 시스템입니다.

뇌 CT 이미지 입력 시 정상, 출혈성, 허혈성 뇌졸중을 자동으로 분류하고, 병변 세그멘테이션 및 오버레이 시각화와 함께 출혈량·면적 비율 등 정량적 분석 데이터를 PyQt5 기반 GUI로 제공하도록 설계했습니다.

- **개발 기간:** 2025.03.05 – 2025.06.25
- **개발 인원:** 팀 프로젝트
- **담당 역할:** 이미지 전처리, U-Net 기반 병변 세그멘테이션 모델 개발·학습, PyQt5 UI 디자인 및 시스템 설계, 모델 연동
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

프로젝트에서 **이미지 전처리 파이프라인 구축, U-Net 세그멘테이션 모델 개발·학습, PyQt5 데스크톱 UI 설계 및 모델 연동**을 담당했습니다. CT 이미지 입력부터 병변 영역 추출 및 분석 결과 출력까지 이어지는 진단 보조 흐름을 구현했습니다.

- **이미지 전처리 파이프라인:** HSV 색상 범위를 활용한 오버레이 마스크 추출, CT 이미지와 마스크 간 대응 관계 유지, 256×256 크기 변환 및 학습·검증 데이터셋 구성
- **병변 세그멘테이션 모델:** U-Net과 ResNet34 Encoder를 활용한 뇌 CT 병변 영역 분할 모델 개발 및 학습
- **모델 학습 및 검증:** BCEWithLogitsLoss와 Dice Loss를 결합한 손실 함수 구성, Adam Optimizer를 활용한 모델 학습 및 검증 성능 확인
- **UI 설계 및 모델 연동:** PyQt5 기반 메인 입력 화면과 AI 진단 결과 화면 설계, 분석 모델과 GUI 간 연동 구현
- **시스템 통합:** CT 이미지 입력부터 모델 추론, 병변 분석 결과 출력까지 이어지는 진단 흐름 구현

---

## 👥 Team Contribution

팀원별 역할을 분담하여 뇌졸중 분류, 병변 세그멘테이션, 정량 분석 및 GUI 통합 기능을 개발했습니다.

| 구분 | 담당 업무 |
| --- | --- |
| **본인** | 이미지 전처리, U-Net 세그멘테이션 모델 개발 및 학습, PyQt5 UI 설계 및 구현, 모델 연동 |
| **팀원** | CNN 기반 뇌졸중 분류 모델 개발 및 학습 |
| **팀원** | 출혈성·허혈성 뇌졸중 분석 기준 및 판정 로직 설정 |

---

## 🏗️ System Architecture

<img width="662" height="487" alt="image" src="https://github.com/user-attachments/assets/b29e241a-02bf-4950-b842-8834754a6f86" />

뇌 CT 입력 영상을 분류 모델과 세그멘테이션 모델에 전달하고, 병변 시각화 및 정량 분석 결과를 PyQt5 GUI로 제공하는 분석 파이프라인 구조입니다.

- **분류 파이프라인:** CNN 기반 모델(ResNeXt50_32x4d)을 통한 정상·출혈성·허혈성 뇌졸중 자동 분류
- **세그멘테이션 파이프라인:** U-Net(ResNet34 Encoder) 기반 뇌 CT 병변 영역 추출 및 오버레이 시각화
- **정량 분석 및 GUI:** 허혈성 병변 면적 비율 및 진행 단계 산출, 출혈량(cc) 계산 및 PyQt5 화면 출력

---

## 📊 Dataset

Kaggle Brain Stroke CT Dataset 기반의 뇌 CT 영상 및 오버레이 이미지를 활용해 전처리, 모델 학습, PyQt5 GUI 기반 진단 흐름까지 이어지도록 구성했습니다.

### 데이터셋 구성

- **분류/전체 CT 데이터셋 (총 6,653장):** 정상 4,428장, 출혈성 1,094장, 허혈성 1,131장
- **병변 분할 활용 데이터:** 허혈성·출혈성 CT 이미지 2,223장 및 대응 오버레이 이미지 2,223장

### 데이터셋 상세 정보

| 항목 | 내용 |
| --- | --- |
| **데이터 출처** | Kaggle Brain Stroke CT Dataset |
| **전체 이미지 수** | 6,653장 |
| **정상 이미지** | 4,428장 |
| **출혈성 이미지** | 1,094장 |
| **허혈성 이미지** | 1,131장 |
| **세그멘테이션 활용 데이터** | CT 이미지 2,223장, 오버레이 이미지 2,223장 |
| **원본 이미지 크기** | 512×512 |
| **모델 입력 이미지 크기** | 256×256 |

---

## 🔄 Data Preprocessing

뇌 CT 영상과 병변 영역을 나타내는 오버레이 이미지가 세그멘테이션 모델 학습에 활용될 수 있도록 영상 전처리를 수행했습니다.

### 1. CT 이미지 및 오버레이 데이터 수집

- 뇌 CT 원본 이미지와 대응되는 오버레이 이미지 구성
- CT 이미지와 오버레이 이미지의 파일명 및 대응 관계 확인
- 세그멘테이션 학습에 활용할 CT 이미지와 마스크 데이터 구성

### 2. 병변 마스크 추출

- OpenCV를 활용하여 오버레이 이미지를 HSV 색상 공간으로 변환
- HSV 색상 범위를 기준으로 붉은색 병변 영역 추출
- 추출한 병변 영역을 이진 마스크(Binary Mask)로 변환
- CT 영상과 병변 마스크의 대응 관계 유지

(HSV 색상 범위 설정 또는 원본 오버레이와 추출된 이진 마스크 비교 이미지 삽입)

### 3. 이미지 크기 조정 및 데이터 변환

- 원본 이미지 크기: 512×512
- 모델 입력 이미지 크기: 256×256
- CT 이미지: `INTER_LINEAR` 보간법 적용
- 병변 마스크: `INTER_NEAREST` 보간법 적용
- CT 이미지와 마스크를 모델 입력 형태에 맞게 변환

<img width="835" height="310" alt="image" src="https://github.com/user-attachments/assets/567f5f16-438b-444f-9abd-4f2f7ca0445e" />

### 4. 학습 및 검증 데이터 분리

- 세그멘테이션 데이터: 총 2,223장
- 학습 데이터: 1,778장
- 검증 데이터: 445장
- 데이터 분리 비율: 80:20
- Random Seed: `42`

```python
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = torch.utils.data.random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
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
- **Input Channel:** 1 (Grayscale)
- **Output Channel:** 1 (Binary Segmentation)
- **Input Size:** 256×256
- **Loss Function:** BCEWithLogitsLoss + Dice Loss
- **Optimizer:** Adam
- **Learning Rate:** 0.0001
- **목적:** 뇌 CT 영상 내 병변 영역 추출
- **주요 기능:** 병변 위치 탐지, 영역 분할 및 오버레이 시각화

### 3. 정량 분석 및 결과 처리

#### 허혈성 병변 면적 분석

뇌 CT 영상에서 뇌 외곽과 뇌 실질 영역을 추출하고, 붉은색 오버레이를 이용해 병변 영역을 분리하여 면적 비율을 계산합니다.

- OpenCV Contour 및 Morphological 연산을 통한 뇌 외곽 추출
- 밝기 임계값을 이용한 뇌 실질 영역 추출
- HSV 색상 범위 기반 병변 마스크 추출
- 뇌 실질 대비 병변 픽셀 비율 계산

\[
\text{병변 면적 비율(\%)} =
\frac{\text{병변 픽셀 수}}{\text{뇌 실질 픽셀 수}}
\times 100
\]

| 병변 면적 비율 | 판정 |
|---|---|
| 4% 이하 | 경미 |
| 4% 초과 ~ 8% 이하 | 중등도 |
| 8% 초과 | 중증 |

#### 출혈성 병변 부피 분석

개별 출혈 병변을 분리한 후 Convex Hull 기반 외곽 분석과 장축·단축 측정을 통해 ABC/2 방식으로 출혈량을 추정합니다.

- Connected Components를 이용한 개별 병변 분리
- Convex Hull 기반 병변 외곽 및 장축(A) 측정
- 장축에 수직인 방향의 교차점을 이용한 단축(B) 측정
- 픽셀 간격을 적용한 길이 변환 및 C축 추정
- 개별 병변 부피 합산 및 전체 출혈량 계산

\[
V = \frac{A \times B \times C}{2}
\]

| 총 출혈량 | 판정 |
|---|---|
| 15cc 이하 | 경미 |
| 15cc 초과 ~ 30cc 이하 | 중등도 |
| 30cc 초과 | 중증 |

(뇌 실질 및 병변 마스크 추출 이미지 삽입)

(출혈 병변의 장축·단축 측정 및 부피 계산 이미지 삽입)

---

## 🏋️ Model Training

U-Net 기반 병변 세그멘테이션 모델의 학습을 위해 전처리된 CT 영상과 대응되는 병변 마스크 데이터를 활용했습니다.

### Training Configuration

| 항목 | 설정 |
|---|---|
| Model | U-Net |
| Encoder | ResNet34 |
| Encoder Weights | ImageNet |
| Input Channel | 1 |
| Output Channel | 1 |
| Input Size | 256×256 |
| Dataset | 2,223 images |
| Train / Validation Split | 80:20 |
| Training Samples | 1,778 |
| Validation Samples | 445 |
| Random Seed | `42` |
| Batch Size | 16 |
| Loss Function | BCEWithLogitsLoss + Dice Loss |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Best Validation Epoch | 20 |
| Training Log | Epoch 200에서 Early Stopping |

### Training Process

1. 전처리된 CT 영상과 병변 마스크 데이터 준비
2. 학습 데이터와 검증 데이터 분리
3. U-Net 모델 구성 및 학습
4. 검증 데이터를 활용한 Dice Score 및 IoU 확인
5. 검증 Dice Score가 개선될 때 모델 가중치 저장
6. 학습된 모델 가중치를 불러와 예측 결과 시각화

(실제 학습 Loss 그래프 또는 Epoch별 Validation Dice 그래프 삽입)

---

## 📈 Model Performance

CNN 분류 모델과 U-Net 병변 세그멘테이션 모델의 평가 결과를 구분하여 정리했습니다.

### 1. CNN Classification Performance

CNN 분류 모델은 팀원이 개발한 모델로, 정상·출혈성·허혈성 뇌졸중 분류를 담당합니다.

(실제 Accuracy, Precision, Recall, F1-Score 및 Confusion Matrix 결과 삽입)

### 2. U-Net Segmentation Performance

U-Net 세그멘테이션 모델의 검증 데이터 평가 결과입니다.

| Evaluation Metric | Result |
|---|---:|
| Best Validation Dice Score | **0.8059** |
| Validation IoU | **0.6778** |
| Best Validation Epoch | **20** |

- 검증 데이터 445장을 기준으로 평가
- Epoch 20에서 가장 높은 Validation Dice Score 기록
- 이후 검증 성능 개선이 일정 기간 나타나지 않아 Epoch 200에서 학습 종료

(실제 CT 영상, Ground Truth Mask, Prediction Overlay 비교 이미지 삽입)

**예측 결과 시각화 구성**
- Input CT: 원본 뇌 CT 영상
- Ground Truth Mask: 정답 병변 마스크
- Prediction Overlay: 모델 예측 병변 영역
- Dice Score: 예측 마스크와 정답 마스크 간 유사도

---

## 🖼️ UI & Visualization

진단 보조 과정에서 의료진이 CT 영상과 분석 결과를 직관적으로 확인할 수 있도록 PyQt5 기반 데스크톱 화면을 설계하고 모델 추론 결과를 연동했습니다.

### 1. 메인 입력 화면 (`StrokeDiagnosisUI`)

- 환자 번호 및 CT 촬영일 입력
- CT 이미지 불러오기 (`QFileDialog`)
- AI 진단 시작 버튼 및 안내 영역 구성

<img width="475" height="340" alt="image" src="https://github.com/user-attachments/assets/bbdf5d18-b453-48c9-a4ec-fc480d4b5dcd" />

### 2. AI 진단 결과 화면 (`DiagnosisResultWindow`)

#### 정상 판별 결과

(정상 CT 입력 시 정상으로 판별된 결과 화면 삽입)

#### 허혈성(뇌경색) 분석 결과

- 전체 뇌 실질 면적 대비 병변 면적 비율 환산
- 진행 단계: 경미 `0~4%`, 중등도 `4~8%`, 중증 `8% 이상`

<img width="966" height="322" alt="image" src="https://github.com/user-attachments/assets/ae57ef8c-b4fb-466c-b388-fac2a222defe" />

#### 출혈성 분석 결과

- 병변 영역 기반 출혈량(cc) 계산
- 중증도 판정 결과 표시

<img width="972" height="327" alt="image" src="https://github.com/user-attachments/assets/3e9dbbce-1fe3-414e-b3ce-251ad68758b4" />

---

## 💡 Motivation & Expected Impact

뇌졸중은 신속한 초기 진단과 대응이 중요한 질환입니다. 분류부터 병변 분할, 정량 수치 제공까지 이어지는 통합 분석 환경을 구현하여 의료진의 영상 판독과 의사결정을 보조하고자 했습니다.

- **신속한 판독 지원:** 응급 뇌 CT 분석 과정의 효율화를 통한 골든타임 확보 지원
- **객관적 지표 제공:** 병변 오버레이와 출혈량·면적 비율 시각화를 통한 임상 판단 보조
- **통합 분석 환경:** 모델 추론과 정량 분석 결과를 데스크톱 UI에서 확인할 수 있도록 구성

---

## 💾 Model Weights (Pre-trained Models)

프로젝트 구동에 필요한 딥러닝 모델 가중치 파일(`.pth`)은 아래 링크에서 확인할 수 있습니다.

- [CNN 분류 모델 가중치 다운로드](https://drive.google.com/drive/folders/1wIZMF5q6qcRiqW9tgTAJx1U1pMZq4Uk3?usp=drive_link)
- [U-Net 세그멘테이션 모델 가중치 다운로드](https://drive.google.com/drive/folders/1r8Cw7ZvKMOLe6HLExbLCxyYarkslqyHA?usp=drive_link)

---

## 📂 Structure

```text
Stroke-Diagnosis-System/
├── README.md
└── STROKE_1.0.0v.py
```

※ 본 프로젝트는 의료 영상 분석 및 진단 보조를 목적으로 개발한 프로젝트이며, 실제 의료진의 진단을 대체하지 않습니다.
