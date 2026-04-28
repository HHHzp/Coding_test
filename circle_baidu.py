#### 给定若干二维点，找出最优的(x,y,r)，使得所有二维点到以(x,y)为圆心，r为半径的圆的表面距离和最小 ####
# 计算每个点到圆心的距离 di
# 计算目标函数 Loss = sum(abs(di - r)) 其中i为[1,n]
# 需要优化的参数(x, y, r)，优化目标Loss最小
# def forward()  计算Loss
# def backward() 计算梯度
# 初始化学习率、训练轮次、学习衰减率、训练初始值
# step 更新参数
## 计算当前参数的梯度
## 根据梯度和学习率更新参数
## 根据学习衰减率更新学习率

import random
from math import cos, sin, pi, sqrt # 整合你前面用到的 math 函数
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def get_optimal_circle(points):
    n = len(points) # points [N,2]
    if n==0:
        return (0, 0, 0)
    if n==1:
        return (points[0][0], point[0][1], 0)

    def forward(x, y, r):
        distances = []
        for point in points:
            distance = abs(sqrt((point[0] - x)**2 + (point[1] - y)**2) - r)
            distances.append(distance)
        Loss = sum(distances)
        return Loss
    # 数值梯度算法
    # def backward(x, y, r, detla = 1e-5):
    #     loss = forward(x, y, r)
    #     loss_x = forward(x+detla, y, r)
    #     loss_y = forward(x, y+detla, r)
    #     loss_r = forward(x, y, r+detla)
    #     grad_x = (loss_x - loss) / detla
    #     grad_y = (loss_y - loss) / detla
    #     grad_r = (loss_r - loss) / detla
    #     print((x, y, r), loss)
    #     return grad_x, grad_y, grad_r

    # 解析梯度算法
    def backward(x, y, r):
        grad_x, grad_y, grad_r = 0, 0, 0
        for px, py in points:
            dist = sqrt((px - x)**2 + (py - y)**2)
            if dist < 1e-12:
                continue
            diff = dist - r

            if abs(diff) < 1e-12:
                sgn = 0
            elif diff > 0 :
                sgn = 1
            else:
                sgn = -1
            grad_x += sgn*(x-px)/dist
            grad_y += sgn*(y-py)/dist
            grad_r += sgn*(-1)
        return grad_x, grad_y, grad_r
    
    # cur_x = points[0][0]
    # cur_y = points[0][1]
    # cur_r = 1
    # learning_rate = 0.05
    # epochs = 100
    # learning_decay = 0.95
    # for epoch in range(epochs):
    #     grad_x, grad_y, grad_r = backward(cur_x, cur_y, cur_r)
    #     cur_x -= learning_rate*grad_x
    #     cur_y -= learning_rate*grad_y
    #     cur_r -= learning_rate*grad_r
    #     learning_rate *= learning_decay

    cur_x = sum(p[0] for p in points) / n
    cur_y = sum(p[1] for p in points) / n
    cur_r = 1
    lr = 1
    lr_decay = 0.6
    eps = 1e-7
    epoch = 0

    while lr > eps:
        grad_x, grad_y, grad_r = backward(cur_x, cur_y, cur_r)
        next_x = cur_x - lr*grad_x
        next_y = cur_y - lr*grad_y
        next_r = cur_r - lr*grad_r

        if forward(next_x, next_y, next_r) < forward(cur_x, cur_y, cur_r):
            cur_x = next_x
            cur_y = next_y
            cur_r = next_r
        else:
            lr *= lr_decay
        epoch += 1
        print(epoch, (cur_x, cur_y, cur_r), forward(cur_x, cur_y, cur_r))

    best_x = cur_x
    best_y = cur_y
    best_r = cur_r
    min_loss = forward(best_x, best_y, best_r)
    return best_x, best_y, best_r


def gen_points():
    """
    生成一个带有随机噪声的圆形点云数据
    """
    # 1. 设定我们心中的“真值” (Ground Truth)
    gt_x, gt_y = 5.0, 5.0  # 真实的圆心坐标
    gt_r = 3.0             # 真实的半径
    num_points = 50        # 生成 50 个点
    noise_level = 0.001      # 噪声强度，模拟误差

    points = []
    for _ in range(num_points):
        # 随机生成 0 到 2π 之间的角度
        theta = random.uniform(0, 2 * pi)
        
        # 极坐标转直角坐标，并加上正负 noise_level 范围内的随机噪声
        px = gt_x + gt_r * cos(theta) + random.uniform(-noise_level, noise_level)
        py = gt_y + gt_r * sin(theta) + random.uniform(-noise_level, noise_level)
        
        points.append([px, py])
        
    print("--- 测试数据生成完毕 ---")
    print(f"真值 (Ground Truth): x={gt_x}, y={gt_y}, r={gt_r}")
    return points

# 启动测试
if __name__ == "__main__":
    # 1. 生成数据
    test_points = gen_points()
    
    # 2. 扔进你的优化引擎
    best_x, best_y, best_r = get_optimal_circle(test_points)
    
    # 3. 打印结果，对比真值
    print("--- 算法优化结果 ---")
    print(f"预测圆心: ({best_x:.4f}, {best_y:.4f})")
    print(f"预测半径: {best_r:.4f}")







