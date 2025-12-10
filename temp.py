import torch
import numpy as np
import matplotlib.pyplot as plt
import shutil

def LLA_metric(pred, label, threshold_pred, lambd):
    pred_indices = torch.nonzero(pred > threshold_pred)
    P = pred_indices.flip(1)  # 转换为 (x, y) 坐标
    # 获取标签点集：矩阵中等于 1 的点的坐标
    label_indices = torch.nonzero(label > threshold_pred)
    F = label_indices.flip(1)  # 转换为 (x, y) 坐标   
    max_points = max(P.size(0), F.size(0))
    # 计算所有点对之间的欧几里得距离平方
    distances_squared = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    # 找到每个预测点到真实点集的最小距离平方
    min_distances_squared = torch.min(distances_squared, dim=1).values
    # 计算每个预测点的分数
    scores = 1.0 / (1.0 + lambd * min_distances_squared)
    
    # 计算 LLA
    lla = torch.sum(scores) / max_points   

    return lla

# 生成平行于y轴的线谱
def generate_line_spectrum(width, height, line_positions, value=1.0):
    """
    生成平行于y轴的线谱
    
    参数:
    width - 矩阵宽度
    height - 矩阵高度
    line_positions - 线谱位置列表 (x坐标)
    value - 线谱的值
    
    返回:
    包含线谱的二维矩阵
    """
    matrix = torch.zeros(height, width)
    for x in line_positions:
        if 0 <= x < width:
            matrix[:, x] = value
    return matrix

# 可视化线谱
def visualize_line_spectrum(pred, label, title="线谱可视化"):
    """可视化预测和标签的线谱"""
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(pred, cmap='binary')
    plt.title('预测线谱')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.colorbar()
    
    plt.subplot(1, 2, 2)
    plt.imshow(label, cmap='binary')
    plt.title('标签线谱')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.colorbar()
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# 测试样本 1: 完全匹配的线谱
def test_line_spectrum_1():
    width, height = 10, 20
    line_positions = [2, 5, 8]  # 线谱位置
    
    pred = generate_line_spectrum(width, height, line_positions)
    label = generate_line_spectrum(width, height, line_positions)
    
    threshold_pred = 0.5
    lambd = 1.0
    
    result = LLA_metric(pred, label, threshold_pred, lambd)
    expected = 1.0  # 完全匹配，LLA 应为 1.0
    
    # 可视化
    visualize_line_spectrum(pred, label, "测试样本1: 完全匹配的线谱")
    
    return result, expected

# 测试样本 2: 部分匹配的线谱
def test_line_spectrum_2():
    width, height = 10, 20
    
    # 预测线谱位置
    pred_line_positions = [2, 5, 8]
    
    # 标签线谱位置（部分匹配）
    label_line_positions = [2, 6, 8]
    
    pred = generate_line_spectrum(width, height, pred_line_positions)
    label = generate_line_spectrum(width, height, label_line_positions)
    
    threshold_pred = 0.5
    lambd = 1.0
    
    result = LLA_metric(pred, label, threshold_pred, lambd)
    
    # 计算预期值
    P = torch.tensor([[x, y] for x in pred_line_positions for y in range(height)])
    F = torch.tensor([[x, y] for x in label_line_positions for y in range(height)])
    
    # 计算距离
    dist_sq = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    min_dist_sq = torch.min(dist_sq, dim=1).values
    
    # 计算分数
    scores = 1.0 / (1.0 + lambd * min_dist_sq)
    
    # 计算 LLA
    max_points = max(P.size(0), F.size(0))
    expected = torch.sum(scores) / max_points
    
    # 可视化
    visualize_line_spectrum(pred, label, "测试样本2: 部分匹配的线谱")
    
    return result, expected.item()

# 测试样本 3: x轴上pred和label偏差1的线谱
def test_line_spectrum_3():
    width, height = 10, 20
    
    # 预测线谱位置
    pred_line_positions = [2, 4, 6, 8]
    
    # 标签线谱位置（x轴上偏差1）
    label_line_positions = [3, 5, 7, 9]
    
    pred = generate_line_spectrum(width, height, pred_line_positions)
    label = generate_line_spectrum(width, height, label_line_positions)
    
    threshold_pred = 0.5
    lambd = 1.0
    
    result = LLA_metric(pred, label, threshold_pred, lambd)
    
    # 计算预期值
    P = torch.tensor([[x, y] for x in pred_line_positions for y in range(height)])
    F = torch.tensor([[x, y] for x in label_line_positions for y in range(height)])
    
    # 计算距离
    dist_sq = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    min_dist_sq = torch.min(dist_sq, dim=1).values
    
    # 计算分数
    scores = 1.0 / (1.0 + lambd * min_dist_sq)
    
    # 计算 LLA
    max_points = max(P.size(0), F.size(0))
    expected = torch.sum(scores) / max_points
    
    # 可视化
    visualize_line_spectrum(pred, label, "测试样本3: x轴上pred和label偏差1的线谱")
    
    return result, expected.item()

# 测试样本 4: 多条线谱且x轴上pred和label偏差1的线谱
def test_line_spectrum_4():
    width, height = 20, 30
    
    # 预测线谱位置
    pred_line_positions = [3, 6, 9, 12, 15]
    
    # 标签线谱位置（x轴上偏差1）
    label_line_positions = [4, 7, 10, 13, 16]
    
    pred = generate_line_spectrum(width, height, pred_line_positions)
    label = generate_line_spectrum(width, height, label_line_positions)
    
    threshold_pred = 0.5
    lambd = 1.0
    
    result = LLA_metric(pred, label, threshold_pred, lambd)
    
    # 计算预期值
    P = torch.tensor([[x, y] for x in pred_line_positions for y in range(height)])
    F = torch.tensor([[x, y] for x in label_line_positions for y in range(height)])
    
    # 计算距离
    dist_sq = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    min_dist_sq = torch.min(dist_sq, dim=1).values
    
    # 计算分数
    scores = 1.0 / (1.0 + lambd * min_dist_sq)
    
    # 计算 LLA
    max_points = max(P.size(0), F.size(0))
    expected = torch.sum(scores) / max_points
    
    # 可视化
    visualize_line_spectrum(pred, label, "测试样本4: 多条线谱且x轴上pred和label偏差1")
    
    return result, expected.item()

# 运行所有测试
def run_all_line_tests():
    tests = [test_line_spectrum_1, test_line_spectrum_2, test_line_spectrum_3, test_line_spectrum_4]
    
    for i, test_func in enumerate(tests):
        result, expected = test_func()
        print(f"测试 {i+1}:")
        print(f"  计算结果: {result.item():.6f}")
        print(f"  预期结果: {expected:.6f}")
        print(f"  误差: {abs(result.item() - expected):.6f}")
        print(f"  测试结果: {'通过' if abs(result.item() - expected) < 1e-6 else '失败'}")
        print()

# if __name__ == "__main__":
#     run_all_line_tests()
