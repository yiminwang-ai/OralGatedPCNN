"""
@Author: Yimin WANG
@Contact: wangyimin80@outlook.com
@File: ICPy
@Time: 2026.8
"""

from collections import defaultdict
import open3d as o3d
import numpy as np
import os
import pandas as pd

# ===================== Global Config =====================
VOXEL_SIZE = 0.5
NORMAL_ESTIMATE_RADIUS = 2.0
RANSAC_DIST_THRESH = VOXEL_SIZE * 2.0
ICP_DIST_THRESH = VOXEL_SIZE * 1.8
ICP_MAX_ITER = 200

# windows
DATA_FOLDER = r"C:/Users/heartlord/Desktop/pred"
EXCEL_SAVE = r"C:/Users/heartlord/Desktop/pred/Registration_Results_Summary.xlsx"
VIS_ENABLE = False
# ==========================================================

def load_pcd_label(txt_path):
    """
    Read txt file: [x, y, z, label]
    label=0: hard palate; label=1: remaining oral background
    Returns:
        full_pcd: complete point cloud (hard palate + background), for visualization
        palate_pcd: only hard palate point cloud (label=0), used for registration solving
    """
    data = np.loadtxt(txt_path)
    xyz = data[:, :3]
    label = data[:, 3]

    full_pcd = o3d.geometry.PointCloud()
    full_pcd.points = o3d.utility.Vector3dVector(xyz)

    mask_palate = label == 0.0
    xyz_palate = xyz[mask_palate]
    palate_pcd = o3d.geometry.PointCloud()
    palate_pcd.points = o3d.utility.Vector3dVector(xyz_palate)

    return full_pcd, palate_pcd

def down_sample(pcd, voxel_size):
    """voxel downsample + normal estimation"""
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_ESTIMATE_RADIUS, max_nn=30)
    )
    return pcd_down

def fpfh_ransac(source, target, voxel_size, dist_threshold):
    """FPFH + RANSAC"""
    fpfh_radius = voxel_size * 5
    kdtree = o3d.geometry.KDTreeSearchParamHybrid(radius=fpfh_radius, max_nn=100)
    fpfh_src = o3d.pipelines.registration.compute_fpfh_feature(source, kdtree)
    fpfh_tgt = o3d.pipelines.registration.compute_fpfh_feature(target, kdtree)

    ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source=source,
        target=target,
        source_feature=fpfh_src,
        target_feature=fpfh_tgt,
        mutual_filter=True,
        max_correspondence_distance=dist_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_threshold)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(400000, 0.999)
    )
    return ransac_result.fitness, ransac_result.inlier_rmse, ransac_result.transformation

def ransac_init_icp(source, target, T_init, dist_threshold):
    """Point-to-Plane ICP"""
    icp_result = o3d.pipelines.registration.registration_icp(
        source=source,
        target=target,
        max_correspondence_distance=dist_threshold,
        init=T_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=ICP_MAX_ITER)
    )
    return icp_result.fitness, icp_result.inlier_rmse, icp_result.transformation

def pure_icp(source, target, dist_threshold):
    """Identity matrix initialization Point-to-Plane ICP"""
    T_identity = np.eye(4)
    icp_result = o3d.pipelines.registration.registration_icp(
        source=source,
        target=target,
        max_correspondence_distance=dist_threshold,
        init=T_identity,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=ICP_MAX_ITER)
    )
    return icp_result.fitness, icp_result.inlier_rmse, icp_result.transformation

def compute_global_mean_distance(source_palate, target_palate):
    """
    Global mean Euclidean distance
    All hard palate points participate in the calculation, no distance threshold truncation, main metric in paper.
    """
    dists = np.asarray(source_palate.compute_point_cloud_distance(target_palate))
    return float(np.mean(dists))

def compute_global_rmse(source_palate, target_palate):
    """
    [Standard global RMSE] No threshold truncation, all hard palate points participate.
    RMSE = sqrt(mean(||p-p*||^2)), used as an auxiliary metric.
    """
    dists = np.asarray(source_palate.compute_point_cloud_distance(target_palate))
    return float(np.sqrt(np.mean(np.square(dists))))

def visualize_distance_heatmap(source_aligned_palate, target_palate, percentile=95, cmap_name='coolwarm'):
    """Error heatmap, only called when VIS_ENABLE=True"""
    dist_array = np.asarray(source_aligned_palate.compute_point_cloud_distance(target_palate))
    max_valid_dist = np.percentile(dist_array, percentile)
    dist_clipped = np.clip(dist_array, 0, max_valid_dist)
    dist_norm = dist_clipped / (max_valid_dist + 1e-8)

    from matplotlib import cm
    color_map = cm.colormaps[cmap_name]
    point_colors = color_map(dist_norm)[:, :3]
    source_aligned_palate.colors = o3d.utility.Vector3dVector(point_colors)
    return source_aligned_palate

def find_pairs(folder):
    """Automatically match t1.txt (source point cloud) / t2.txt (target point cloud)"""
    pairs = defaultdict(dict)
    for f in os.listdir(folder):
        if not f.endswith('.txt'):
            continue
        if f.endswith('1.txt'):
            pairs[f[:-5]]['t1'] = os.path.join(folder, f)
        elif f.endswith('2.txt'):
            pairs[f[:-5]]['t2'] = os.path.join(folder, f)
    return {name: (info['t1'], info['t2']) for name, info in pairs.items() if 't1' in info and 't2' in info}

if __name__ == "__main__":
    sample_pairs = find_pairs(DATA_FOLDER)
    print(f"✅ Search completed, found {len(sample_pairs)} pairs of samples\n")
    rows = []

    for idx, (name, (t1_path, t2_path)) in enumerate(sorted(sample_pairs.items()), 1):
        print(f"[{idx}/{len(sample_pairs)}] Processing sample: {name}")
        try:
            src_full, src_palate = load_pcd_label(t1_path)
            tgt_full, tgt_palate = load_pcd_label(t2_path)

            # Safety check: skip if hard palate points are too few to prevent ICP anomalies
            if len(src_palate.points) < 10 or len(tgt_palate.points) < 10:
                print(f"⚠️ {name} insufficient valid hard palate points, skipping\n")
                continue

            src_palate_down = down_sample(src_palate, VOXEL_SIZE)
            tgt_palate_down = down_sample(tgt_palate, VOXEL_SIZE)

            # -------- Scheme 1: Pure ICP (identity matrix initialization) --------
            fit_pure_icp, rmse_pure_icp, T_pure_icp = pure_icp(src_palate_down, tgt_palate_down, ICP_DIST_THRESH)
            src_palate_pure_icp = src_palate.transform(T_pure_icp)
            mean_dist_pure = compute_global_mean_distance(src_palate_pure_icp, tgt_palate)
            rmse_global_pure = compute_global_rmse(src_palate_pure_icp, tgt_palate)

            # -------- Scheme 2: FPFH+RANSAC coarse registration + ICP fine registration --------
            fit_fpfh, _, T_init = fpfh_ransac(src_palate_down, tgt_palate_down, VOXEL_SIZE, RANSAC_DIST_THRESH)
            fit_icp, rmse_icp, T_final = ransac_init_icp(src_palate_down, tgt_palate_down, T_init, ICP_DIST_THRESH)
            src_palate_icp = src_palate.transform(T_final)
            mean_dist_fpfh = compute_global_mean_distance(src_palate_icp, tgt_palate)
            rmse_global_fpfh = compute_global_rmse(src_palate_icp, tgt_palate)

            print(f"  Pure ICP                → Fitness:{fit_pure_icp:.6f} | InlierRMSE:{rmse_pure_icp:.6f} | MeanDist:{mean_dist_pure:.6f} | GlobalRMSE:{rmse_global_pure:.6f}")
            print(f"  FPFH+RANSAC+ICP         → Fitness:{fit_icp:.6f} | InlierRMSE:{rmse_icp:.6f} | MeanDist:{mean_dist_fpfh:.6f} | GlobalRMSE:{rmse_global_fpfh:.6f}\n")

            if VIS_ENABLE:
                src_full_pure_icp = src_full.transform(T_pure_icp)
                src_full_icp = src_full.transform(T_final)
                src_full_pure_icp.paint_uniform_color([0.15, 0.45, 0.85])
                src_full_icp.paint_uniform_color([1.0, 0.6, 0.1])
                tgt_full.paint_uniform_color([0.2, 0.8, 0.2])

                o3d.visualization.draw_geometries([src_full_pure_icp, tgt_full],
                                                  window_name=f"{name} | Pure ICP full point cloud visualization")
                o3d.visualization.draw_geometries([src_full_icp, tgt_full],
                                                  window_name=f"{name} | FPFH-RANSAC+ICP full point cloud visualization")

                heat_pcd = visualize_distance_heatmap(src_palate_icp, tgt_palate)
                o3d.visualization.draw_geometries([heat_pcd, tgt_palate],
                                                  window_name=f"{name} | Hard palate alignment error heatmap")

            rows.append({
                'Sample': f'Sample {idx}',
                'PureICP_Fitness': round(fit_pure_icp, 6),
                'PureICP_InlierRMSE': round(rmse_pure_icp, 6),
                'PureICP_GlobalMeanDist': round(mean_dist_pure, 6),
                'PureICP_GlobalRMSE': round(rmse_global_pure, 6),
                'FPFH_RANSAC_ICP_Fitness': round(fit_icp, 6),
                'FPFH_RANSAC_ICP_InlierRMSE': round(rmse_icp, 6),
                'FPFH_RANSAC_ICP_GlobalMeanDist': round(mean_dist_fpfh, 6),
                'FPFH_RANSAC_ICP_GlobalRMSE': round(rmse_global_fpfh, 6),
            })

        except Exception as e:
            print(f"❌ Sample {name} encountered an error: {str(e)}\n")

    if len(rows) > 0:
        avg_row = {
            'Sample': 'Average',
            'PureICP_Fitness': round(np.mean([r['PureICP_Fitness'] for r in rows]), 6),
            'PureICP_InlierRMSE': round(np.mean([r['PureICP_InlierRMSE'] for r in rows]), 6),
            'PureICP_GlobalMeanDist': round(np.mean([r['PureICP_GlobalMeanDist'] for r in rows]), 6),
            'PureICP_GlobalRMSE': round(np.mean([r['PureICP_GlobalRMSE'] for r in rows]), 6),
            'FPFH_RANSAC_ICP_Fitness': round(np.mean([r['FPFH_RANSAC_ICP_Fitness'] for r in rows]), 6),
            'FPFH_RANSAC_ICP_InlierRMSE': round(np.mean([r['FPFH_RANSAC_ICP_InlierRMSE'] for r in rows]), 6),
            'FPFH_RANSAC_ICP_GlobalMeanDist': round(np.mean([r['FPFH_RANSAC_ICP_GlobalMeanDist'] for r in rows]), 6),
            'FPFH_RANSAC_ICP_GlobalRMSE': round(np.mean([r['FPFH_RANSAC_ICP_GlobalRMSE'] for r in rows]), 6),
        }
        rows.append(avg_row)
        df = pd.DataFrame(rows)
        df.to_excel(EXCEL_SAVE, index=False, sheet_name='Table3', engine="openpyxl")
        print(f"✅ All samples completed, results saved to: {EXCEL_SAVE}")
    else:
        print("⚠️ No paired txt files found, please check the naming convention in the folder: xxx1.txt / xxx2.txt")