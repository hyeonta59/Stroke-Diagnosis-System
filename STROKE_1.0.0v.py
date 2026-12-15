import sys
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import segmentation_models_pytorch as smp
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QLineEdit, QHBoxLayout, QVBoxLayout, QFrame,
    QFileDialog, QMessageBox, QProgressBar
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from scipy.spatial.distance import pdist
from scipy.spatial import ConvexHull

class StrokeDiagnosisUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("뇌졸중 진단 보조 시스템")
        self.setMinimumSize(900, 600)
        self.setStyleSheet("font-family: 'Arial';")
        self.default_image_path = r"/Users/sihyun/Desktop/1.png"
        self.ct_image_path = ""
        self.init_model()
        self.init_ui()

    def init_model(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cls_model = models.resnext50_32x4d(weights=None)
        self.cls_model.fc = nn.Linear(self.cls_model.fc.in_features, 3)
        cls_state_dict = torch.load(r"/Users/sihyun/Desktop/Brain_Stroke_model22.pth", map_location=self.device)
        self.cls_model.load_state_dict(cls_state_dict)
        self.cls_model.to(self.device)
        self.cls_model.eval()

        # 모델 불러오기
        self.model = self.load_model(r"/Users/sihyun/Desktop/SK_model.pth")
        

        self.seg_transform = A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2()
        ])

        self.cls_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.class_names = ['정상', '출혈성', '허혈성']
    
    def load_model(self, model_path):
        model = smp.Unet(
            encoder_name="resnet34", encoder_weights=None,
            in_channels=1, classes=1
        )
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model
    
    def calculate_infarction_metrics(self, mask, orig_image):
        # 1. grayscale 변환
        if len(orig_image.shape) == 3 and orig_image.shape[2] == 3:
            gray = cv2.cvtColor(orig_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = orig_image

        # 2. 뼈 외곽 추출 (220 이상)
        _, white_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        white_mask_closed = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

        # 3. 윤곽 추출
        contours, _ = cv2.findContours(white_mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            brain_mask = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(brain_mask, [max_contour], -1, 255, thickness=-1)
            brainw_mask = brain_mask > 0
        else:
            print("뇌 윤곽을 찾을 수 없습니다.")
            brainw_mask = np.zeros_like(gray, dtype=bool)

        # 4. 뇌 실질 영역
        intensity_mask = (gray > 0) & (gray < 220)
        brain_region = intensity_mask & brainw_mask

        # 5. 병변 마스크는 세그멘테이션 결과와 뇌 실질의 교집합
        lesion_mask = (mask > 0) & brainw_mask

        brain_area = np.sum(brain_region)
        infarct_area = np.sum(lesion_mask)
        infarct_ratio = (infarct_area / brain_area) * 100 if brain_area > 0 else 0

        if infarct_ratio <= 4:
            severity = "경미"
        elif infarct_ratio <= 8:
            severity = "중등도"
        else:
            severity = "중증"

        result_text = (
            f"AI 진단 결과: 허혈성 뇌졸중\n"
            f"허혈 면적 비율: {infarct_ratio:.2f} %\n"
            f"허혈 중증도: {severity}"
        )
        return result_text, infarct_ratio, severity, infarct_area


    def calculate_hemorrhage_metrics(self, mask, orig_image):
        if len(orig_image.shape) == 3 and orig_image.shape[2] == 3:
            gray = cv2.cvtColor(orig_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = orig_image
            
        _, white_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        white_mask_closed = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

        # 3. 윤곽 추출
        contours, _ = cv2.findContours(white_mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            brain_mask = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(brain_mask, [max_contour], -1, 255, thickness=-1)
            brainw_mask = brain_mask > 0
        else:
            print("뇌 윤곽을 찾을 수 없습니다.")
            brainw_mask = np.zeros_like(gray, dtype=bool)

        # 4. 뇌 실질 영역
        intensity_mask = (gray > 0) & (gray < 220)
        brain_region = intensity_mask & brainw_mask

        # 5. 병변 마스크는 세그멘테이션 결과와 뇌 실질의 교집합
        lesion_mask = (mask > 0) & brainw_mask
        
        lesion_pixels = np.sum(lesion_mask)
        image_area = np.sum(brain_region)
        lesion_area_ratio = (lesion_pixels / image_area) * 100 if image_area > 0 else 0
        
        lesion_coords = np.column_stack(np.where(lesion_mask))
        
        if len(lesion_coords) >= 2:
            # Convex Hull 기반 A 계산
            hull = ConvexHull(lesion_coords)
            hull_points = lesion_coords[hull.vertices]

            max_dist = 0
            for i in range(len(hull_points)):
                for j in range(i + 1, len(hull_points)):
                    dist = np.linalg.norm(hull_points[i] - hull_points[j])
                    if dist > max_dist:
                        max_dist = dist
                        pt1, pt2 = hull_points[i], hull_points[j]
            A_px = max_dist

            # 단위 벡터 및 수직 벡터
            direction = pt2 - pt1
            direction = direction / np.linalg.norm(direction)
            perp_direction = np.array([-direction[1], direction[0]])

            # 중심점 기준 수직선 생성
            center_pt = (pt1 + pt2) / 2
            line_length = 1000
            b_line_points = np.linspace(center_pt - line_length * perp_direction,
                                        center_pt + line_length * perp_direction,
                                        num=1000)

            lesion_set = set(map(tuple, lesion_coords.tolist()))
            intersections = []
            for point in b_line_points:
                px, py = int(round(point[0])), int(round(point[1]))
                if (px, py) in lesion_set:
                    intersections.append((px, py))
                    
            if len(intersections) >= 2:
                b_pt1 = np.array(intersections[0])
                b_pt2 = np.array(intersections[-1])
                B_px = np.linalg.norm(b_pt1 - b_pt2)
            else:
                print("수직선상 병변 교차점 부족")
                B_px = 0
                b_pt1 = b_pt2 = np.array([0, 0])

            pixel_area_mm2 = 0.05
            A = A_px * pixel_area_mm2
            B = B_px * pixel_area_mm2
            slices = (A * B) / 2
            C = 0.5 * slices
            stroke_volume = round((A * B * C) / 2, 2)
        
        if stroke_volume < 15:
            severity = "경미"
        elif stroke_volume < 30:
            severity = "중등도"
        else:
            severity = "중증"

        result_text = (
            f"AI 진단 결과: 출혈성 뇌졸중\n"
            f"출혈량: {stroke_volume:.2f} cc\n"
            f"출혈 면적 비율: {lesion_area_ratio:.2f} %\n"
            f"출혈 중증도: {severity}"
        )
        return result_text, stroke_volume, lesion_area_ratio, severity

    def init_ui(self):
        layout = QVBoxLayout()
        header = QLabel("뇌졸중 진단 보조 시스템")
        header.setFixedHeight(50)
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("background-color: #302F2F; color: white; font-size: 18pt;")
        layout.addWidget(header)

        content = QHBoxLayout()

        left = QFrame()
        left.setStyleSheet("background-color: #505461;")
        left_layout = QVBoxLayout()
        self.image_label = QLabel()
        pixmap = QPixmap(self.default_image_path)
        self.image_label.setPixmap(pixmap.scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.image_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.image_label)
        left.setLayout(left_layout)
        left.setFixedWidth(500)

        right = QFrame()
        right.setStyleSheet("background-color: #E6E6E6;")
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(30, 30, 30, 30)

        desc_label = QLabel("AI가 CT 이미지를 분석해 뇌졸중 여부를\n빠르고 정확하게 판별해드립니다.")
        desc_label.setStyleSheet("color: black; font-size: 16pt;")
        right_layout.addWidget(desc_label)


        #-------디자인 시작

        # 먼저 patient_input, date_input부터 생성
        self.patient_input = QLineEdit()
        self.date_input = QLineEdit()

        # 스타일 정의
        label_style = "background-color: #505461; color: white; padding: 100px; border-radius: 4px;"
        right_layout.addSpacing(0)

        # 환자 번호 입력 라벨
        patient_label = QLabel("환자 번호 입력")
        patient_label.setStyleSheet(label_style)
        patient_label.setAlignment(Qt.AlignCenter)
        patient_label.setFont(self.patient_input.font())  # 입력창과 동일 폰트
        patient_label.setFixedHeight(self.patient_input.sizeHint().height())

        right_layout.addWidget(patient_label)
        right_layout.setSpacing(0)
        right_layout.addWidget(self.patient_input)

        right_layout.addSpacing(30)

        # CT 촬영일 입력 라벨
        date_label = QLabel("CT 촬영일 입력")
        date_label.setStyleSheet(label_style)
        date_label.setAlignment(Qt.AlignCenter)
        date_label.setFont(self.date_input.font())  # 입력창과 동일 폰트
        date_label.setFixedHeight(self.date_input.sizeHint().height())

        right_layout.addWidget(date_label)
        right_layout.setSpacing(0)
        right_layout.addWidget(self.date_input)

        right_layout.addSpacing(70)


        load_button = QPushButton("CT 이미지 불러오기")
        load_button.clicked.connect(self.load_ct_image)
        right_layout.addSpacing(30)
        right_layout.addWidget(load_button)

        right_layout.addSpacing(30)
        ai_button = QPushButton("AI 진단 시작")
        ai_button.clicked.connect(self.start_ai_diagnosis)
        right_layout.addWidget(ai_button)

        right.setLayout(right_layout)
        content.addWidget(left)
        content.addWidget(right)
        layout.addLayout(content)
        self.setLayout(layout)


#------------------------------
    def load_ct_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "CT 이미지 선택", "", "Images (*.png *.jpg *.bmp)")
        if file_path:
            self.ct_image_path = file_path
            pixmap = QPixmap(file_path)
            self.image_label.setPixmap(pixmap.scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def start_ai_diagnosis(self):
        image_rgb = Image.open(self.ct_image_path).convert("RGB")
        image_gray = Image.open(self.ct_image_path).convert("L")
        gray_np = np.array(image_gray)  # (H, W)

        cls_input = self.cls_transform(image_rgb).unsqueeze(0).to(self.device)

        # 분류 예측
        with torch.no_grad():
             outputs = self.cls_model(cls_input)
             pred = torch.argmax(outputs, dim=1).item()
             diagnosis = self.class_names[pred]

        if diagnosis == "정상":
            # 정상일 경우 segmentation 건너뛰고, 결과값 기본 설정
            orig = np.array(image_rgb.resize((256, 256)).convert("RGB"))
            overlay = orig.copy()
            percent = 0.0
            vol_cc = 0.0
            severity_level = "없음"
            brain_pixel_count = 0
            infarct_area = 0

        else:
            # 원본 이미지 로드 및 그레이스케일 변환
            orig = cv2.imread(self.ct_image_path, cv2.IMREAD_GRAYSCALE)
            input_img = cv2.resize(orig, (256, 256)).astype(np.float32) / 255.0
            input_tensor = torch.tensor(input_img).unsqueeze(0).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(input_tensor)
                mask = torch.sigmoid(output).squeeze().cpu().numpy()
                mask = (mask > 0.5).astype(np.uint8)

            # 마스크 복원 (512x512로)
            mask_resized = cv2.resize(mask, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_NEAREST)

             # 후처리 메트릭 계산 함수 호출
            if diagnosis == "출혈성":
                result_text, vol_cc, area_ratio, severity_level = self.calculate_hemorrhage_metrics(mask_resized, orig)
                infarct_area = 0
            else:
                result_text, infarct_ratio, severity_level, infarct_area = self.calculate_infarction_metrics(mask_resized, orig)
                vol_cc = 0
                area_ratio = infarct_ratio

            # 오버레이 생성
            overlay = self.create_overlay(orig, mask_resized)

            # 표시
            h, w = overlay.shape[:2]
            qimg = QImage(overlay.data, w, h, 3 * w, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg).scaled(512, 512)
            self.image_label.setPixmap(pixmap)

            # 뇌 영역 추출
            gray_np = orig  # orig이 이미 grayscale이므로 gray_np로 재사용
            _, white_mask = cv2.threshold(gray_np, 220, 255, cv2.THRESH_BINARY)
            kernel = np.ones((5, 5), np.uint8)
            white_mask_closed = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(white_mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                max_contour = max(contours, key=cv2.contourArea)
                brain_contour_mask = np.zeros_like(gray_np, dtype=np.uint8)
                cv2.drawContours(brain_contour_mask, [max_contour], -1, 255, thickness=-1)
                within_brain = brain_contour_mask > 0
            else:
                within_brain = np.zeros_like(gray_np, dtype=bool)

            # 병변과 뇌 영역 마스크 적용
            intensity_mask = (gray_np > 0) & (gray_np < 220)
            brain_mask = intensity_mask & within_brain
            lesion_mask = (mask_resized > 0) & within_brain  # <- 여기서 mask_resized 사용

            brain_pixel_count = np.sum(brain_mask)
            lesion_pixel_count = np.sum(lesion_mask)
            percent = lesion_pixel_count / brain_pixel_count * 100 if brain_pixel_count else 0
            brain_area_cm2 = brain_pixel_count * (0.05 ** 2)

        # 공통: overlay를 QPixmap으로 변환
        qimg = QImage(overlay.data, overlay.shape[1], overlay.shape[0], 3 * overlay.shape[1], QImage.Format_RGB888)
        self.overlay_pixmap = QPixmap.fromImage(qimg)

        # 결과창 열기
        self.result_window = DiagnosisResultWindow(
            self.patient_input.text(),
            self.date_input.text(),
            self.overlay_pixmap,
            diagnosis,
            f"{percent:.2f}%",
            f"{vol_cc:.2f} cc", 
            severity_level,
            brain_pixel_count,
            infarct_area
        )
        self.result_window.show()

    def create_overlay(self, gray_img, mask):
        gray_rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
        red_mask = np.zeros_like(gray_rgb)
        red_mask[..., 0] = mask * 255
        alpha = 0.6
        overlay = np.clip(gray_rgb * (1 - alpha) + red_mask * alpha, 0, 255).astype(np.uint8)
        return overlay

class DiagnosisResultWindow(QWidget):
    def __init__(self, patient_number, ct_date, overlay_pixmap, diagnosis_result, stroke_percent, stroke_volume, severity_level, brain_area, infarct_area):
        super().__init__()
        self.setWindowTitle("AI 진단 결과")
        self.setMinimumSize(900, 600)
        self.overlay_pixmap = overlay_pixmap
        self.diagnosis_result = diagnosis_result
        self.stroke_percent = stroke_percent
        self.stroke_volume = stroke_volume
        self.severity_level = severity_level
        self.brain_area = brain_area
        self.infarct_area = infarct_area
        self.init_ui(patient_number, ct_date)

    def init_ui(self, patient_number, ct_date):
        layout = QVBoxLayout()
        header = QLabel("뇌졸중 진단 보조 시스템")
        header.setFixedHeight(45)
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("background-color: #302F2F; color: white; font-size: 16pt;")
        layout.addWidget(header)

        content = QHBoxLayout()
        left_frame = QFrame()
        left_frame.setStyleSheet("background-color: #505461;")
        left_layout = QVBoxLayout()
        image_label = QLabel()
        image_label.setFixedSize(400, 400)
        image_label.setAlignment(Qt.AlignCenter)
        image_label.setStyleSheet("background-color: white;")
        image_label.setPixmap(self.overlay_pixmap.scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        left_layout.addWidget(image_label)
        left_frame.setLayout(left_layout)

        right_frame = QFrame()
        right_frame.setStyleSheet("background-color: #E6E6E6;")
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(30, 30, 30, 30)


        #--------------------------------

        # 환자 정보 표시 묶기
        patient_info_widget = QWidget()
        patient_info_layout = QVBoxLayout()
        patient_info_layout.setSpacing(0)  # 위젯 사이 간격 제거
        patient_info_layout.setContentsMargins(0, 0, 0, 0)  # 바깥 여백 제거

        label_patient_num = QLabel(f"환자 번호: {patient_number}")
        label_patient_num.setStyleSheet("""
            margin: 0px;
            padding: 0px;
            font-size: 14pt;
            line-height: 100%;
        """)

        label_ct_date = QLabel(f"CT 촬영일: {ct_date}")
        label_ct_date.setStyleSheet("""
            margin: 0px;
            padding: 0px;
            font-size: 14pt;
            line-height: 100%;
        """)

        patient_info_layout.addWidget(label_patient_num)
        patient_info_layout.addWidget(label_ct_date)

        patient_info_widget.setLayout(patient_info_layout)
        right_layout.addWidget(patient_info_widget)

        right_layout.addSpacing(20)


#--------
        result = QLabel(self.diagnosis_result)
        result.setStyleSheet("font-size: 30pt; font-weight: bold; color: #881313;")
        right_layout.addWidget(result)

        if "출혈성" in self.diagnosis_result:
            # 출혈성 뇌졸중일 경우
            
            # 중증도 
            severity_label = QLabel(f"중증도 판단: {self.severity_level}")
            severity_label.setStyleSheet("font-size: 17pt;")
            right_layout.addWidget(severity_label)
            right_layout.addWidget(QLabel(f"출혈량: {self.stroke_volume}"))
            right_layout.addWidget(QLabel(f"출혈량 비율: {self.stroke_percent}"))
            right_layout.addWidget(QLabel(f"뇌 면적 (픽셀 수): {self.brain_area}"))

            # 출혈량 바 (0~40 cc 기준)
            volume_label = QLabel("출혈량 (40cc 기준)")
            volume_label.setStyleSheet("font-size: 17pt;")
            right_layout.addWidget(volume_label)

            # 출혈량 프로그레스 바
            volume_bar = QProgressBar()
            volume_value = float(self.stroke_volume.replace("cc", "").strip())
            volume_percent = min(volume_value / 40 * 100, 100)
            volume_bar.setMaximum(100)
            volume_bar.setValue(int(volume_percent))
            volume_bar.setFormat(f"{volume_value:.2f} cc")

            right_layout.addWidget(volume_bar)

            if volume_value <= 6.6:
                bar_color = "#4CAF50"
            elif volume_value <= 13.3:
                bar_color = "#FFC107"
            else:
                bar_color = "#F44336"

            volume_bar.setStyleSheet(f"""
                QProgressBar {{
                    border: 1px solid #000000;
                    border-radius: 5px;
                    text-align: center;
                }}
                QProgressBar::chunk {{
                    background-color: {bar_color};
                    width: 10px;
                }}
            """)
            right_layout.addWidget(volume_bar)

        
        elif "허혈성" in self.diagnosis_result:
            # 허혈성 뇌졸중일 경우

             # 중증도 
            severity_label = QLabel(f"중증도 판단: {self.severity_level}")
            severity_label.setStyleSheet("font-size: 17pt;")
            right_layout.addWidget(severity_label)
            right_layout.addWidget(QLabel(f"뇌 면적 (픽셀 수): {self.brain_area}"))
            right_layout.addWidget(QLabel(f"병변 픽셀 수: {self.infarct_area}"))
            right_layout.addWidget(QLabel(f"면적 비율: {self.stroke_percent}"))

            # 면적량 바 (1~10 기준)
            area_label = QLabel("면적량 (20 기준)")
            area_label.setStyleSheet("font-size: 17pt;")
            right_layout.addWidget(area_label)

            volume_bar = QProgressBar()
            volume_value = float(self.stroke_percent.replace("%", "").strip())
            volume_percent = min(volume_value / 20 * 100, 100)
            volume_bar.setMaximum(100)
            volume_bar.setValue(int(volume_percent))
            volume_bar.setFormat(f"{volume_value:.2f} ")

            if volume_value <= 4:
                bar_color = "#4CAF50"
            elif volume_value <= 8:
                bar_color = "#FFC107"
            else:
                bar_color = "#F44336"

            volume_bar.setStyleSheet(f"""
                QProgressBar {{
                    border: 1px solid #000000;
                    border-radius: 5px;
                    text-align: center;
                }}
                QProgressBar::chunk {{
                    background-color: {bar_color};
                    width: 10px;
                }}
            """)
            right_layout.addWidget(volume_bar)

        right_layout.addSpacing(30)

#--------------------------------------
        close_btn = QPushButton("닫기")
        close_btn.clicked.connect(self.close)
        right_layout.addWidget(close_btn)

        right_frame.setLayout(right_layout)
        content.addWidget(left_frame)
        content.addWidget(right_frame)
        layout.addLayout(content)
        self.setLayout(layout)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = StrokeDiagnosisUI()
    window.show()
    sys.exit(app.exec_())
