import sys
import numpy as np
import open3d as o3d

def load_points_with_labels_linewise(path):
    xs, ys, zs, ls = [], [], [], []
    with open(path, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):  # 跳过空行和注释
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 4:
                # 忽略不足4列的行
                continue
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                label = int(float(parts[3]))  # 允许"0.0"这种写法
            except ValueError:
                # 某行含非数值，跳过
                continue
            xs.append(x); ys.append(y); zs.append(z); ls.append(label)
    if not xs:
        raise ValueError("未读取到有效点。请检查文件格式：每行至少 x y z label")
    xyz = np.column_stack([xs, ys, zs]).astype(np.float32)
    labels = np.asarray(ls, dtype=np.int32)
    return xyz, labels

def label_to_colors(labels):
    # 颜色表：可按需扩展
    palette = {
        0: np.array([0.0, 0.45, 0.85], dtype=np.float32),  # blue
        1: np.array([0.85, 0.2, 0.2], dtype=np.float32),   # red
        2: np.array([0.2, 0.7, 0.2], dtype=np.float32),    # green
        3: np.array([0.85, 0.6, 0.0], dtype=np.float32),   # orange
    }
    colors = np.empty((labels.shape[0], 3), dtype=np.float32)
    for u in np.unique(labels):
        colors[labels == u] = palette.get(int(u), np.array([0.6, 0.6, 0.6], dtype=np.float32))
    return colors

def main(path):
    xyz, labels = load_points_with_labels_linewise(path)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(label_to_colors(labels))
    o3d.visualization.draw_geometries(
        [pcd],
        window_name=f"PointCloud: {path}",
        width=1000, height=800
    )

if __name__ == "__main__":

    main(r"D:\PointSeg\data\shapenet\02691156\1_000000.txt")
