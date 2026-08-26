# Stroke-Diagnosis-System

## Overview
응급 상황에서 골든타임 확보가 필수적인 뇌졸중 진단을 보조하기 위해 개발된 딥러닝 기반 통합 분석 시스템입니다.
CT 이미지 입력 시 정상, 출혈성, 허혈성 뇌졸중을 자동으로 분류하고, 병변 시각화와 출혈량·면적 비율 등 정량적 분석 데이터를 직관적인 UI로 제공하도록 설계되었습니다.

## Key Features
- ResNeXt50_32x4d 기반 정상, 출혈성, 허혈성 뇌졸중 자동 분류
- U-Net(ResNet34) 기반 뇌 CT 병변 영역 정밀 세그멘테이션 및 오버레이 시각화
- 뇌 실질 영역 대비 병변 면적 비율 계산을 통한 허혈성 뇌졸중 중증도 평가
- ABC/2 공식 및 Convex Hull 알고리즘 기반 출혈량(cc) 산출 및 출혈성 뇌졸중 중증도 판정
- 의료진의 직관적인 데이터 확인 및 진단 보조를 위한 PyQt5 기반 GUI 환경 제공

## Tech Stack
- Language & Framework: Python, PyTorch, torchvision, SMP, PyQt5
- Libraries: OpenCV, NumPy, SciPy (ConvexHull), Albumentations
- Environment: Google Colab, VS Code, Git / GitHub

## My Contribution
- 뇌 CT 이미지 전처리 파이프라인 구축 (해상도 표준화 및 마스크 변환)
- U-Net 기반 병변 위치 탐지 및 세그멘테이션 모델 개발 및 학습 수행
- PyQt5 기반 데스크톱 UI 디자인 시스템 설계 및 프론트엔드-모델 간 연동 구현 총괄

## Motivation
뇌졸중은 신속하고 정확한 초기 진단이 환자의 예후를 결정짓는 핵심 요인입니다. 
분류부터 병변 분할, 정량적 수치 산출까지 원스톱으로 지원하는 직관적인 진단 보조 도구를 구축하여 응급 현장의 신속한 의사결정을 돕고자 기획하였습니다.

## Expected Impact
- 응급 뇌 CT 판독 지연 최소화 및 뇌졸중 환자의 골든타임 확보 지원
- 정량화된 지표(출혈량, 병변 비율) 시각화를 통한 임상 판단의 객관성 및 신뢰도 향상

---

### 💾 Model Weights (Pre-trained Models)
프로젝트 구동에 필요한 딥러닝 모델 가중치 파일(`.pth`)은 아래 링크에서 다운로드할 수 있습니다.

- [CNN 분류 모델 가중치 다운로드](https://drive.google.com/drive/folders/1wIZMF5q6qcRiqW9tgTAJx1U1pMZq4Uk3?usp=drive_link)
- [U-Net 세그멘테이션 모델 가중치 다운로드](https://drive.google.com/drive/folders/1r8Cw7ZvKMOLe6HLExbLCxyYarkslqyHA?usp=drive_link)
