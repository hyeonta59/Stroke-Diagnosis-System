# Stroke-Diagnosis-System

> ResNeXt와 U-Net 모델을 융합하여 뇌 CT 이미지로부터 뇌졸중 여부를 판별하고 병변 부위를 정량적으로 분석·시각화하는 통합 진단 보조 시스템

## Overview
응급 상황에서 골든타임 확보가 필수적인 뇌졸중 진단을 보조하기 위해 개발된 인공지능 기반 시스템입니다. 
CT 이미지 입력 시 정상, 출혈성, 허혈성 뇌졸중을 자동으로 분류하고, 병변 부위의 시각화와 함께 출혈량 및 면적 비율 등의 정량적 분석 정보를 직관적인 UI로 제공합니다.

## Key Features
- **CNN 기반 뇌졸중 종류 자동 분류**: ResNeXt50_32x4d 모델을 활용하여 CT 이미지로부터 정상, 출혈성, 허혈성 뇌졸중을 정확하게 분류
- **U-Net 기반 병변 세그멘테이션**: U-Net(ResNet34 Encoder) 모델을 통해 뇌 CT 이미지에서 병변 부위를 정밀하게 추출하고 오버레이 시각화 제공
- **정량적 분석 및 중증도 평가**: 
  - 허혈성: 뇌 실질 영역 대비 병변 면적 비율 계산 및 중증도 판단
  - 출혈성: ABC/2 공식 및 Convex Hull 알고리즘을 활용한 출혈량(cc) 산출 및 중증도 판정
- **PyQt5 기반 통합 사용자 인터페이스(UI)**: 의료진과 사용자가 환자 정보 입력, 이미지 로드, 분석 결과를 손쉽게 확인할 수 있는 직관적인 데스크톱 GUI 제공

## 💾 Model Weights (Pre-trained Models)
프로젝트 구동에 필요한 딥러닝 모델 가중치 파일(`.pth`)은 깃허브 용량 제한(25MB 초과)으로 인해 아래 구글 드라이브 링크를 통해 제공됩니다.

- **[CNN 분류 모델 가중치 다운로드](https://drive.google.com/drive/folders/1wIZMF5q6qcRiqW9tgTAJx1U1pMZq4Uk3?usp=drive_link)**
- **[U-Net 세그멘테이션 모델 가중치 다운로드](https://drive.google.com/drive/folders/1r8Cw7ZvKMOLe6HLExbLCxyYarkslqyHA?usp=drive_link)**

## Tech Stack
- **AI & Deep Learning**: PyTorch, torchvision, segmentation-models-pytorch (SMP), Albumentations
- **Image Processing & Analysis**: OpenCV, NumPy, SciPy (ConvexHull)
- **UI Framework**: PyQt5
- **Environment**: Google Colab (GPU Training), Python, VS Code

## My Contribution
- 뇌 CT 이미지 전처리 파이프라인 구축 (해상도 표준화 및 이진 마스크 변환)
- U-Net 기반 병변 위치 탐지 및 세그멘테이션 모델 개발 및 학습 수행
- PyQt5를 활용한 UI 디자인 시스템 구조 설계 및 프론트엔드-모델 간 통합 구현 총괄
