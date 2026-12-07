![Status](https://img.shields.io/badge/Status-v0.1%20Transverse%20%26%20Ceph3D%20Ready-brightgreen "Status") ![Python](https://img.shields.io/badge/Python-3.11%2B-blue "Python") ![3D%20Ortho](https://img.shields.io/badge/3D%20Ortho-Yonsei%20%7C%20Penn%20%7C%20Ceph3D-orange "3D Ortho") ![License](https://img.shields.io/badge/License-MIT-green "License")

# Dental_018

## 개요

`Dental_018`은 `Dental_017`의 3D CBCT 치아(FDI)·상하악골 분할 라벨 볼륨과 3D 해부학 랜드마크를 기반으로 교정 진단 핵심 지표(상하악 횡적 폭경 부조화, 구치부 협설 경사도, 3D 수직/수평 골격 부조화 및 안면 비대칭)를 정량 산출하는 엔진 모듈입니다.

- [표준 문서 체계]: `reports/`, `reports_archive/`, `plans_replies_walkthrough/`, `plans_replies_walkthrough_archive/` 4폴더 체계 및 최상위 `development_log.txt` 단일 로그 프로토콜 준수.
- [주요 기능]:
  - [횡적(폭경) 부조화 (`src/transverse.py`)]:
    - Yonsei CBCT Transverse Analysis (좌우 상·하악 제1대구치 치근 분지부/CR 폭경 `Mx_CR`, `Md_CR`, `Mx - Md`)
    - Penn CBCT Transverse Analysis (제1대구치 치근단 레벨 상·하악 기저골 최외측 협측 피질골 폭경 `Mx_Basal`, `Md_Basal`, `Mx - Md`)
    - 상·하악 제1대구치 치관 폭경 및 PCA 3D 주축 기반 구치부 협설 경사도(Buccolingual Inclination) 자동 산출
  - [임상 검증 QA 시각화 (`src/viz_transverse.py`)]: 제1대구치 관상단면(Coronal Slice) 위에 Yonsei/Penn 폭경 측정선 및 구치부 장축을 오버레이한 검증 PNG 생성
  - [3D 수직·수평·비대칭 계측 (`src/cephalometry_3d.py`)]: 3D `SNA`, `SNB`, `ANB`, 골격성 Class 판별, `FMA`, `SN-MP`, `Jarabak Ratio`, 정중시상면(MSP) 기준 `Me` 편위 및 `Go` 수직 비대칭 산출

## 설치 및 실행 방법

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. 상하악 폭경 부조화 분석 및 관상단면 QA 시각화 (CLI)
```bash
python -m src.cli transverse --labels CBCT_anon_01_labels.nii.gz --cbct CBCT_anon_01.nii.gz --output-dir outputs
```

### 3. 3D 세팔로 수직·수평·비대칭 계측 (CLI)
```bash
python -m src.cli ceph3d --landmarks landmarks_mm.json --output-json outputs/ceph3d.json
```

### 4. 단위 테스트 실행
```bash
pytest tests/ -v
```

## 라이선스

- `MIT License` (`Copyright (c) 2026 Hyunchan An`)
