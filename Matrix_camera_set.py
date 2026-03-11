#!/usr/bin/env python3
"""
RoboGame2025 - 手动图像采集相机标定脚本
功能：使用空格键手动采集棋盘格图像，避免模糊帧
"""

import cv2
import numpy as np
import os

# ==================== 配置参数 ====================
CHECKERBOARD = (8, 6)           # 棋盘格内角点数量 (width, height)
SQUARE_SIZE_MM = 24.5           # 每个方格的物理尺寸（毫米），请根据实际打印尺寸修改！
IMG_WIDTH = 2560
IMG_HEIGHT = 1440
NUM_IMAGES = 20                 # 需要采集的图像总数
OUTPUT_DIR = "./calibration_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =================================================

def main():
    # 创建世界坐标系中的3D点（Z=0平面）
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_MM

    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane

    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMG_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return

    print(f"摄像头已打开，分辨率：{IMG_WIDTH}x{IMG_HEIGHT}")
    print("移动棋盘格，覆盖整个画面（远、近、左、右、倾斜）")
    print("按下【空格键】采集清晰图像，【ESC】退出")

    count = 0
    while count < NUM_IMAGES:
        ret, frame = cap.read()
        if not ret:
            print("读取帧失败")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cv2.putText(frame, f"采集: {count}/{NUM_IMAGES}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 尝试检测棋盘格
        ret_corners, corners = cv2.findChessboardCorners(
            gray, CHECKERBOARD,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if ret_corners:
            # 亚像素精炼
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            # 绘制角点
            cv2.drawChessboardCorners(frame, CHECKERBOARD, corners_refined, ret_corners)
            cv2.putText(frame, "Ready! Press SPACE to capture", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "Chessboard NOT detected", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 显示画面
        frame = cv2.resize(frame, (960, 540))
        cv2.imshow('Camera Calibration - Manual Capture', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC 退出
            break
        elif key == 32:  # 空格键
            if ret_corners:
                objpoints.append(objp)
                imgpoints.append(corners_refined)
                filename = os.path.join(OUTPUT_DIR, f"calib_{count:03d}.jpg")
                cv2.imwrite(filename, frame)  # 保存原始图像（含标注）
                print(f"第 {count+1} 张已保存: {filename}")
                count += 1
            else:
                print("未检测到棋盘格，请调整后再按空格！")

    cap.release()
    cv2.destroyAllWindows()

    if count < 10:
        print("采集图像不足10张，标定取消。")
        return

    # ==================== 开始标定 ====================
    print("\n正在执行相机标定...")
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints,
        (IMG_WIDTH, IMG_HEIGHT),
        None, None
    )

    if not ret:
        print("❌ 标定失败")
        return

    print(f"标定成功！重投影误差: {ret:.3f} px")
    print("相机内参矩阵:")
    print(camera_matrix)
    print("畸变系数:")
    print(dist_coeffs.flatten())

    # 保存参数
    np.save(os.path.join(OUTPUT_DIR, 'camera_matrix.npy'), camera_matrix)
    np.save(os.path.join(OUTPUT_DIR, 'dist_coeffs.npy'), dist_coeffs)
    print(f"参数已保存至: {OUTPUT_DIR}/")

    # 显示去畸变效果对比
    h, w = gray.shape[:2]
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    undistorted = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_matrix)
    x, y, w, h = roi
    undistorted = undistorted[y:y+h, x:x+w]

    cv2.imshow('Original', frame)
    cv2.imshow('Undistorted', undistorted)
    print("去畸变效果对比，检查直线是否变直.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()