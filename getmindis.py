### 一家快递公司希望在新城市建立新的服务中心。公司统计了该城市所有客户在二维地图上的坐标，并希望能够以此为依据为新的服务中心选址:使服务中心到所有客户的欧几里得距离的总和最小。
### 给你一个数组 positions，其中 positions[i] = [xi,yi]表示第i个客户在二维地图上的位置，返回到所有客户的欧几里得距离的最小总和。
# 目标函数 Loss = sum(abs(di)) 其中di为(x, y) 到 (xi, yi)的欧式距离总和
# 优化参数 (x, y) 梯度下降优化算法
# forward 计算Loss（输入优化参数，输出优化目标Loss）
# backward 设置微小扰动detla、计算梯度（输入优化参数，输出参数梯度）
## 这里可以用 数值梯度 or 解析梯度 的方法来写
# step
## 初始化参数(x, y)，一般采用均值
## 初始化轮次、学习率、学习衰减率
## 更新参数
### 方案一：采用固定轮次的退出机制
### 方案二：采用动态退出机制
#### 首先计算下一步的参数值的Loss，
#### 如果该Loss 小于当前参数值的Loss，则按照当前学习率继续更新
#### 若该Loss大于当前参数值的Loss，则学习率衰减

from math import sqrt
class Solution:
    def getmindis(self, positions:list[list]):
        n = len(positions)
        if n < 2:
            return 0.0

        def forward(x, y):
            distances = []
            for position in positions:
                distance = sqrt((x-position[0])**2 + (y-position[1])**2)
                distances.append(distance)
            Loss = sum(distances)    
            return Loss

        def backward(x, y):
            grad_x, grad_y = 0, 0
            for px, py in positions:
                dist = sqrt((x-px)**2 + (y-py)**2)
                if dist > 1e-12:
                    grad_x += (x-px) / dist
                    grad_y += (y-py) / dist
            return grad_x, grad_y
        
        cur_x = sum(p[0] for p in positions) / n
        cur_y = sum(p[1] for p in positions) / n
        lr = 1
        eps = 1e-7
        epoch = 0
        while lr > eps:
            grad_x, grad_y = backward(cur_x, cur_y)
            next_x = cur_x - lr*grad_x
            next_y = cur_y - lr*grad_y

            if forward(next_x, next_y) < forward(cur_x, cur_y):
                cur_x = next_x
                cur_y = next_y
            else:
                lr *= 0.5
            epoch += 1
            print(epoch, (cur_x, cur_y), forward(cur_x, cur_y))
        mindist = forward(cur_x, cur_y)
        return mindist
        
if __name__ == "__main__":
    # positions = [[0,1],[1,0],[1,2],[2,1]]
    # positions = [[1,1],[3,3]]
    # positions = [[0,1],[1,0],[1,2],[2,1],[1,1]]
    # positions = [[1,1],[0,0],[2,0]]
    # positions = [[27,90],[99,75],[99,38]]
    positions = [[16,56],[4,87],[80,26],[76,68],[89,23],[8,55]]
    sol = Solution()
    mindis = sol.getmindis(positions)
    print(mindis)


