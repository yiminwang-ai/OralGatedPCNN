# OralGatedPCNN

## Overview
Channel-Gated Skip Module (CSM) for PointCNN-based dental segmentation, plus a unified PointNet++ training framework with controlled seeding.

## Key Results
- ASD improved by 15.2%, HD95 improved by 16.8% on dental segmentation.
- Seed-controlled training eliminates FPS variance in PointNet++ baseline.
- Submitted to *Biomedical Signal Processing and Control* (Q1).

## Repository Structure
```
OralGatedPCNN/
├── custom/ # [Custom] Custom modules
├── data_test/ # Test data samples
├── dataprocess/ # Raw data preprocessing
├── dgcnn/ # DGCNN backbone
├── ku/ # Misc/Utility scripts
├── outputs/ # Training outputs & logs
├── Point_Transformers/ # Point Transformer backbone
├── PointCNN/ # PointCNN backbone
├── Pointnet_Pointnet2/ # PointNet & PointNet++ backbones
│
├── config.txt # Main configuration file
├── data.py # [Custom] Unified data loader (replaces original model loaders)
├── ICP.py # [Custom] Downstream registration (FPFH+RANSAC & ICP)
├── o3d_visualize.py # 3D point cloud visualization (Open3D)
├── unified_predict.py # [Custom] Unified inference entry
└── unified_train.py # [Custom] Unified training entry

```
