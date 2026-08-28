import numpy as np
import open3d as o3d

def visualize_point_cloud_txt(txt_path):

    data = np.loadtxt(txt_path)
    xyz = data[:, :3]    # x y z

    # Create open3d point cloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)

    # Check if the 4th column (label) exists
    if data.shape[1] >= 4:
        label = data[:, 3]   # 0 / 1
        # Set colors: label=1 (teeth) red; label=0 (background) light gray
        colors = np.zeros_like(xyz)
        mask_1 = label == 1.0
        mask_0 = label == 0.0
        colors[mask_1] = [1.0, 0.2, 0.2]   # red
        colors[mask_0] = [0.75, 0.75, 0.75]# gray
        pcd.colors = o3d.utility.Vector3dVector(colors)
        title_str = "Point cloud segmentation visualization Red=1(teeth) Gray=0(background)"
    else:
        # Only XYZ, no label, uniform light blue-gray
        colors = np.full_like(xyz, 0.65)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        title_str = "Raw dense point cloud (no label, single color display)"

    # Visualization window
    print("Operations: left mouse button rotate, scroll zoom, right button pan")
    o3d.visualization.draw_geometries([pcd], window_name=title_str)


if __name__ == "__main__":
    # ================= Modify this to your txt path =================
    #TXT_FILE = r"C:\Users\heartlord\Desktop\pred\chentongt1.txt"
    TXT_FILE = r"C:\Users\heartlord\Desktop\pred\guobenlit1.txt"
    # ================================================================
    visualize_point_cloud_txt(TXT_FILE)