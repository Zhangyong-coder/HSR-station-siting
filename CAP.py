# -*- coding: utf-8 -*-
import itertools  # 用于生成城市选择的组合
import random  # 用于生成随机数
import numpy as np  # 提供了支持数组和数学运算的工具
from scipy.optimize import minimize, fsolve  # 用于最小化目标函数的优化工具

# 定义参数与常数
distances = {  # 城市间的距离定义
    ('O', 1): 100, ('O', -1): 1000,
    (1, 2): 100, (-1, -2): 1000,
    (1, -2): 141.4, (-1, 2): 1000,
    (2, 'D'): 100, (-2, 'D'): 1000,
    (1, 'D'): 100, (-1, 'D'): 1000
}
f = 0.5  # 收费系数
c = 10000  # 线路建设成本系数
R = 8000  # TOD收益系数
# 客流量-起点城市到终点城市的OD矩阵
od_matrix = {
    (1, 2): 1000, (1, -2): 100,
    (1, 'D'): 1000, (-1, 2): 100,
    (-1, -2): 100, (-1, 'D'): 100,
    (2, 'D'): 1000, (-2, 'D'): 100
}
E = 1e8  # 固定成本
A = {1: 50000, -1: 40000, 2: 40000, -2: 50000}  # 站点的基础经济参数
a = 7000  # 另一个站点成本系数
C = 1500  # TOD成本系数
g = {1: 1e13, -1: 8e12, 2: 9e12, -2: 7.5e12}  #
p = {1: 3370, -1: 3230, 2: 3600, -2: 3100}  # 字典 g 和 p 分别代表了每个城市的经济总值和房价。
delta = 0.001
N = 30  # 小时时间成本
cities = [1, -1, 2, -2]  # 所有城市标识

# 计算总长度的函数
def calculate_total_length(x):
    total_length = 0
    prev_city = 'O'  # 从起点城市出发
    for city in cities:
        if x[city] == 1:  # 如果城市被选中
            total_length += distances[(prev_city, city)]  # 累加距离
            prev_city = city  # 设置当前城市为前一个城市
    total_length += distances[(prev_city, 'D')]  # 加上最后一个城市到目的地的距离
    return total_length  # 返回总长度

# 计算票款收入的函数
def calculate_fare_revenue(x):
    fare_revenue = 0
    for i, city_i in enumerate(cities):
        if x[city_i] == 1:  # 如果当前城市被选中
            for j, city_j in enumerate(cities[i+1:], start=i+1):
                if x[city_j] == 1:  # 如果另一个城市也被选中
                    # 累加两城市之间的距离
                    L_ij = sum(distances[(cities[k], cities[k+1])] for k in range(i, j) if (cities[k], cities[k+1]) in distances)
                    q_ij = od_matrix.get((city_i, city_j), 0)  # 查找OD矩阵中的流量
                    fare_revenue += L_ij * q_ij * f  # 计算票款收入
            q_id = od_matrix.get((city_i, 'D'), 0)  # 查找当前城市到目的地的流量
            if (city_i, 'D') in distances:
                fare_revenue += distances[(city_i, 'D')] * q_id * f  # 加上到目的地的收入
            elif ('D', city_i) in distances:
                fare_revenue += distances[('D', city_i)] * q_id * f
    return fare_revenue  # 返回总票款收入

# 计算TOD收入的函数
def calculate_tod_revenue(x, y, w, z):
    tod_revenue = 0
    for city in cities:
        if x[city] == 1:  # 如果城市被选中
            tod_revenue += y[city] ** 2 * w[city] * z[city] * R  # 计算TOD收入
    return tod_revenue  # 返回TOD收入

from scipy.optimize import fsolve


# 计算TOD成本的函数
def calculate_tod_cost(x, y, w):
    tod_cost = 0
    for city in cities:
        if x[city] == 1:  # 如果城市被选中
            tod_cost += y[city] ** 2 * w[city] * C  # 计算TOD成本
    return tod_cost  # 返回TOD成本

# 计算站点成本的函数
def calculate_station_cost(x):
    station_cost = 0
    for city in cities:
        if x[city] == 1:  # 如果城市被选中
            station_cost += E + A[city] * a  # 每个站点的固定和变动成本
    return station_cost  # 返回站点成本

# 计算铁路部门利润的函数
def calculate_railway_department_profit(x, y, w, z):
    fare_revenue = calculate_fare_revenue(x)  # 计算票款收入
    tod_revenue = calculate_tod_revenue(x, y, w, z)  # 计算TOD收入
    tod_cost = calculate_tod_cost(x, y, w)  # 计算TOD成本
    station_cost = calculate_station_cost(x)  # 计算站点成本
    # 利润 = 收入 - 成本
    profit = fare_revenue + tod_revenue - tod_cost - station_cost
    return profit  # 返回利润

# TOD参数优化目标函数
def tod_objective(params, x, city, R, C):
    y, w, z = params  # 解包参数
    # 目标函数：最大化TOD收益 - TOD成本，返回负值以便于最小化
    return - (y**2 * w * z * R - y**2 * w * C)

# TOD参数约束
def tod_constraint(params):
    y, w, z = params  # 解包参数
    return y - 2000, w - 30  # 约束条件，确保Y小于2000，W小于30

# 优化每个城市的TOD参数
def optimize_tod_params(x, city):
    if x[city] == 0:  # 如果城市未选中
        return 0, 0, 0  # 返回零值
    # 使用固定的初始猜测
    initial_guess = [1500, 20, 0.5]  # 设定固定的初始值
    bounds = [(0, 2000), (0, 30), (0, 1)]
    # 设置约束条件
    constraints = [{'type': 'ineq', 'fun': lambda params: 2000 - params[0]},  # Y < 2000
                   {'type': 'ineq', 'fun': lambda params: 30 - params[1]}]    # W < 30

    # 使用SLSQP方法最小化目标函数
    result = minimize(tod_objective, initial_guess, args=(x, city, R, C),
                      bounds=bounds, constraints=constraints, method='SLSQP')
    return result.x  # 返回优化后的参数

def equations_a(qa):
    # 定义已知量
    x_a = 1

    # 解析方程
    lambda_a, y_a, z_a, w_a = qa
    eq1 = x_a * (y_a ** 2 * C - y_a ** 2 * (1 - z_a) * p[1]) + lambda_a * y_a ** 2 * C
    eq2 = x_a * (2 * y_a * w_a * (1 - z_a) * p[1] - 2 * y_a * w_a * C) + 2 * lambda_a * y_a * C * w_a
    eq3 = x_a * w_a * (2 * (p[1] - C) * y_a - 3 * C * y_a ** 2)
    eq4 = lambda_a * (E + A[1] * a + y_a ** 2 * C * w_a - g[1] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_a = [0, 0.5, 0.5, 2]

# 求解方程组
best_k_a = fsolve(equations_a, initial_guess_a)
best_ka = {best_k_a[1], best_k_a[2], best_k_a[3]}
print("城市1的最优决策变量:", best_ka)

def equations_xa(qb):
    # 定义已知量
    x_a1 = 1

    # 解析方程
    lambda_a1, y_a1, z_a1, w_a1 = qb
    eq1 = x_a1 * (y_a1 ** 2 * C - y_a1 ** 2 * (1 - z_a1) * p[-1]) + lambda_a1 * y_a1 ** 2 * C
    eq2 = x_a1 * (2 * y_a1 * w_a1 * (1 - z_a1) * p[-1] - 2 * y_a1 * w_a1 * C) + 2 * lambda_a1 * y_a1 * C * w_a1
    eq3 = x_a1 * w_a1 * (2 * (p[-1] - C) * y_a1 - 3 * C * y_a1 ** 2)
    eq4 = lambda_a1 * (E + A[-1] * a + y_a1 ** 2 * C * w_a1 - g[-1] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_xa = [2, 1, 0.5, 1]

# 求解方程组
best_k_xa = fsolve(equations_xa, initial_guess_xa)
best_kb = {best_k_xa[1], best_k_xa[2], best_k_xa[3]}

print("城市-1的最优决策变量:", best_kb)

def equations(qc):
    # 定义已知量
    x_c = 1

    # 解析方程
    lambda_c, y_c, z_c, w_c = qc
    eq1 = x_c * (y_c ** 2 * C - y_c ** 2 * (1 - z_c) * p[2]) + lambda_c * y_c ** 2 * C
    eq2 = x_c * (2 * y_c * w_c * (1 - z_c) * p[2] - 2 * y_c * w_c * C) + 2 * lambda_c * y_c * C * w_c
    eq3 = x_c * w_c * (2 * (p[2] - C) * y_c - 3 * C * y_c ** 2)
    eq4 = lambda_c * (E + A[2] * a + y_c ** 2 * C * w_c - g[2] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess = [2, 1, 0.5, 3]

# 求解方程组
best_K = fsolve(equations, initial_guess)
best_kc = {best_K[1], best_K[2], best_K[3]}

print("城市2的最优决策变量:", best_kc)

def equations_d(qd):
    # 定义已知量
    x_d = 1

    # 解析方程
    lambda_d, y_d, z_d, w_d = qd
    eq1 = x_d * (y_d ** 2 * C - y_d ** 2 * (1 - z_d) * p[-2]) + lambda_d * y_d ** 2 * C
    eq2 = x_d * (2 * y_d * w_d * (1 - z_d) * p[-2] - 2 * y_d * w_d * C) + 2 * lambda_d * y_d * C * w_d
    eq3 = x_d * w_d * (2 * (p[-2] - C) * y_d - 3 * C * y_d ** 2)
    eq4 = lambda_d * (E + A[-2] * a + y_d ** 2 * C * w_d - g[-2] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_d = [0, 1, 0.5, 3]

# 求解方程组
best_k_d = fsolve(equations_d, initial_guess_d)
best_kd = {best_k_d[1], best_k_d[2], best_k_d[3]}

print("城市-2的最优决策变量:", best_kd)

# 使用隐枚举进行决策优化
def optimize_decision():
    best_x = None  # 最佳城市选择
    best_k = {'y': {city: 0 for city in cities}, 'w': {city: 0 for city in cities}, 'z': {city: 0 for city in cities}}  # 存储最佳TOD参数
    max_profit = float('-inf')  # 初始化最大利润为负无穷

    # 遍历所有城市组合的排列
    for combination in itertools.product([0, 1], repeat=len(cities)):
        x = dict(zip(cities, combination))  # 生成城市选择字典
        # 确保只能选择一种正数和一种负数城市
        if not (sum(x[i] for i in [1, -1]) == 1 and sum(x[i] for i in [2, -2]) == 1):
            continue

        # 使用KKT条件优化每个城市的TOD参数
        for city in cities:
            y, w, z = optimize_tod_params(x, city)  # 优化TOD参数
            best_k['y'][city] = y  # 更新最佳参数
            best_k['w'][city] = w
            best_k['z'][city] = z

        # 计算当前选择方案的利润
        profit = calculate_railway_department_profit(x, best_k['y'], best_k['w'],  best_k['z'])
        # 如果当前方案利润更高，则更新最佳方案
        if profit > max_profit:
            max_profit = profit
            best_x = x

    return best_x, best_k, profit  # 返回最佳城市选择和相应参数

# 执行优化决策
best_x, best_k, profit = optimize_decision()


print("best station x:", best_x)
print("best profit", profit)