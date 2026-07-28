# -*- coding: utf-8 -*-
import itertools  # 用于生成城市选择的组合
import random  # 用于生成随机数
import numpy as np  # 提供了支持数组和数学运算的工具
from scipy.optimize import minimize, fsolve  # 用于最小化目标函数的优化工具

# 定义参数与常数
distances = {  # 城市间的距离定义
    ('O', 2): 73, ('O', -2): 122,
    (2, 3): 56, (2, -3): 136,
    (-2, 3): 103, (-2, -3): 61,
    (3, 4): 66, (3, -4): 136,
    (-3, 4): 127, (-3, -4): 57,
    (4, 5): 42, (4, -5): 137,
    (-4, 5): 133, (-4, -5): 56,
    (5, 6): 110, (5, -6): 174,
    (-5, 6): 162, (-5, -6): 98,
    (6, 7): 106, (6, -7): 195,
    (-6, 7): 102, (-6, -7): 75,
    (7, 8): 32, (7, -8): 161,
    (-7, 8): 90, (-7, -8): 75,
    (8, 9): 119, (8, -9): 131,
    (-8, 9): 90, (-8, -9): 55,
    (9, 'D'): 151, (-9, 'D'): 124
}
f = 0.5  # 单位里程票价
c = 10000  # 线路建设成本系数
R = 8000  # TOD收益系数
# 客流量-起点城市到终点城市的OD矩阵
od_matrix = {
    ('O', 2): 18340, ('O', -2): 15717, ('O',3): 9513, ('O',-3): 1190, ('O', 4): 762, ('O', -4): 690, ('O', 5): 8270, ('O', -5): 844, ('O', 6): 14493, ('O', -6): 5230, ('O', 7): 613, ('O', -7): 65, ('O',8): 105, ('O', -8): 70, ('O', 9): 106, ('O', -9): 88, ('O', 'D'): 1346,
    (2, 3): 5522, (2, -3): 201, (2, 4): 155, (2, -4): 170, (2, 5): 1001, (2, -5): 215, (2, 6): 4510, (2, -6): 4100, (2, 7): 507, (2, -7): 40, (2, 8): 65, (2, -8): 42, (2, 9): 90, (2, -9): 79, (2, 'D'): 6560,
    (-2, 3): 1634, (-2, -3): 818, (-2, 4): 205, (-2, -4): 199, (-2, 5): 913, (-2, -5): 157, (-2, 6): 4500, (-2, -6): 4250, (-2, 7): 390, (-2, -7): 43, (-2, 8): 70, (-2, -8): 40, (-2, 9): 65, (-2, -9): 72, (-2, 'D'): 3560,
    (3, 4): 105, (3, -4): 133, (3, 5): 763, (3, -5): 298, (3, 6): 1300, (3, -6): 1200, (3, 7): 285, (3, -7): 20, (3, 8): 31, (3, -8): 16, (3, 9): 31, (3, -9): 25, (3, 'D'): 2100,
    (-3, 4): 457, (-3, -4): 70, (-3, 5): 191, (-3, -5): 24, (-3, 6): 105, (-3, -6): 98, (-3, 7): 23, (-3, -7): 2, (-3, 8): 3, (-3, -8): 1, (-3, 9): 3, (-3, -9): 2, (-3, 'D'): 171,
    (4, 5): 98, (4, -5): 29, (4, 6): 203, (4, -6): 170, (4, 7): 20, (4, -7): 3, (4, 8): 4, (4, -8): 1, (4, 9): 2, (4, -9): 2, (4, 'D'): 305,
    (-4, 5): 112, (-4, -5): 31, (-4, 6): 239, (-4, -6): 192, (-4, 7): 26, (-4, -7): 4, (-4, 8): 4, (-4, -8): 2, (-4, 9): 3, (-4, -9): 3, (-4,'D'): 329,
    (5, 6): 3399, (5, -6): 1078, (5, 7): 311, (5, -7): 42, (5, 8): 55, (5, -8): 45, (5, 9): 33, (5, -9): 26, (5, 'D'): 2189,
    (-5, 6): 965, (-5, -6): 344, (-5, 7): 110, (-5, -7): 36, (-5, 8): 20, (-5, -8): 11, (-5, 9): 17, (-5, -9): 10, (-5, 'D'): 1505,
    (6, 7): 2370, (6, -7): 904, (6, 8): 310, (6, -8): 105, (6, 9): 126, (6, -9): 93, (6,'D'): 7800, (-6, 7): 953, (-6, -7): 717, (-6, 8): 232, (-6, -8): 140, (-6, 9): 120, (-6, -9): 87, (-6, 'D'): 7500,
    (7, 8): 112, (7, -8): 40, (7, 9): 46, (7, -9): 39, (7, 'D'): 933, (-7, 8): 26, (-7, -8): 7, (-7, 9): 5, (-7, -9): 6, (-7, 'D'): 196,
    (8, 9): 51, (8, -9): 27, (8, 'D'): 1100, (-8, 9): 35, (-8, -9): 29, (-8, 'D'): 900, (9, 'D'): 2050, (-9, 'D'): 1850
}
E = 1e8  # 固定成本
A = {2: 15000, -2: 32000, 3: 16000, -3: 7000, 4: 5998, -4: 8000, 5: 50680, -5: 4000, 6: 80000, -6: 18000, 7: 8000, -7: 8000, 8: 19402, -8: 8000, 9: 11998, -9: 12000}  # 车站面积
a = 7000  # 另一个站点成本系数
C = 3400  # TOD成本系数
g = {2: 3.4e11, -2: 5.5e11, 3: 2.7e11, -3: 2.2e10, 4: 3.5e10, -4: 2.9e10, 5: 4.9e11, -5: 3.5e10, 6: 6.1e11, -6: 2.6e11, 7: 1.9e10, -7: 1.7e10, 8: 4.8e10, -8: 2.2e10, 9: 2.6e10, -9: 1.6e10}  #
p = {2: 6300, -2: 10500, 3: 6500, -3: 4900, 4: 5300, -4: 6900, 5: 13000, -5: 4100, 6: 7200, -6: 8300, 7: 5900, -7: 5200, 8: 8010, -8: 6050, 9: 5700, -9: 4600}  #  g 和 p 分别代表了每个城市的经济总值和房价。
delta = 0.01
N = 30  # 小时时间成本
cities = [2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -9]  # 所有城市标识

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
    eq1 = x_a * (y_a ** 2 * C - y_a ** 2 * (1 - z_a) * p[2]) + lambda_a * y_a ** 2 * C
    eq2 = x_a * (2 * y_a * w_a * (1 - z_a) * p[2] - 2 * y_a * w_a * C) + 2 * lambda_a * y_a * C * w_a
    eq3 = x_a * w_a * (2 * (p[2] - C) * y_a - 3 * C * y_a ** 2)
    eq4 = lambda_a * (E + A[2] * a + y_a ** 2 * C * w_a - g[2] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_a = [1, 1, 0.2, 2]

# 求解方程组
best_k_a = fsolve(equations_a, initial_guess_a)
best_ka = {best_k_a[1], best_k_a[2], best_k_a[3]}
print("城市2的最优决策变量:", best_ka)

def equations_xa(qb):
    # 定义已知量
    x_a1 = 1

    # 解析方程
    lambda_a1, y_a1, z_a1, w_a1 = qb
    eq1 = x_a1 * (y_a1 ** 2 * C - y_a1 ** 2 * (1 - z_a1) * p[-2]) + lambda_a1 * y_a1 ** 2 * C
    eq2 = x_a1 * (2 * y_a1 * w_a1 * (1 - z_a1) * p[-2] - 2 * y_a1 * w_a1 * C) + 2 * lambda_a1 * y_a1 * C * w_a1
    eq3 = x_a1 * w_a1 * (2 * (p[-2] - C) * y_a1 - 3 * C * y_a1 ** 2)
    eq4 = lambda_a1 * (E + A[-2] * a + y_a1 ** 2 * C * w_a1 - g[-2] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_xa = [0, 0.5, 1, 2]

# 求解方程组
best_k_xa = fsolve(equations_xa, initial_guess_xa)
best_kb = {best_k_xa[1], best_k_xa[2], best_k_xa[3]}

print("城市-2的最优决策变量:", best_kb)

def equations(qc):
    # 定义已知量
    x_c = 1

    # 解析方程
    lambda_c, y_c, z_c, w_c = qc
    eq1 = x_c * (y_c ** 2 * C - y_c ** 2 * (1 - z_c) * p[3]) + lambda_c * y_c ** 2 * C
    eq2 = x_c * (2 * y_c * w_c * (1 - z_c) * p[3] - 2 * y_c * w_c * C) + 2 * lambda_c * y_c * C * w_c
    eq3 = x_c * w_c * (2 * (p[3] - C) * y_c - 3 * C * y_c ** 2)
    eq4 = lambda_c * (E + A[3] * a + y_c ** 2 * C * w_c - g[3] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess = [1, 1, 2, 3]

# 求解方程组
best_K = fsolve(equations, initial_guess)
best_kc = {best_K[1], best_K[2], best_K[3]}

print("城市3的最优决策变量:", best_kc)

def equations_d(qd):
    # 定义已知量
    x_d = 1

    # 解析方程
    lambda_d, y_d, z_d, w_d = qd
    eq1 = x_d * (y_d ** 2 * C - y_d ** 2 * (1 - z_d) * p[-3]) + lambda_d * y_d ** 2 * C
    eq2 = x_d * (2 * y_d * w_d * (1 - z_d) * p[-3] - 2 * y_d * w_d * C) + 2 * lambda_d * y_d * C * w_d
    eq3 = x_d * w_d * (2 * (p[-3] - C) * y_d - 3 * C * y_d ** 2)
    eq4 = lambda_d * (E + A[-3] * a + y_d ** 2 * C * w_d - g[-3] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_d = [0, 1, 0.5, 2]

# 求解方程组
best_k_d = fsolve(equations_d, initial_guess_d)
best_kd = {best_k_d[1], best_k_d[2], best_k_d[3]}

print("城市-3的最优决策变量:", best_kd)

def equations_e(qe):
    # 定义已知量
    x_e = 1

    # 解析方程
    lambda_e, y_e, z_e, w_e = qe
    eq1 = x_e * (y_e ** 2 * C - y_e ** 2 * (1 - z_e) * p[4]) + lambda_e * y_e ** 2 * C
    eq2 = x_e * (2 * y_e * w_e * (1 - z_e) * p[4] - 2 * y_e * w_e * C) + 2 * lambda_e * y_e * C * w_e
    eq3 = x_e * w_e * (2 * (p[4] - C) * y_e - 3 * C * y_e ** 2)
    eq4 = lambda_e * (E + A[4] * a + y_e ** 2 * C * w_e - g[4] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_e = [0, 1, 2, 2]

# 求解方程组
best_k_e = fsolve(equations_e, initial_guess_e)
best_ke = {best_k_e[1], best_k_e[2], best_k_e[3]}
print("城市4的最优决策变量:", best_ke)

def equations_f(qf):
    # 定义已知量
    x_f = 1

    # 解析方程
    lambda_f, y_f, z_f, w_f = qf
    eq1 = x_f * (y_f ** 2 * C - y_f ** 2 * (1 - z_f) * p[-4]) + lambda_f * y_f ** 2 * C
    eq2 = x_f * (2 * y_f * w_f * (1 - z_f) * p[-4] - 2 * y_f * w_f * C) + 2 * lambda_f * y_f * C * w_f
    eq3 = x_f * w_f * (2 * (p[-4] - C) * y_f - 3 * C * y_f ** 2)
    eq4 = lambda_f * (E + A[-4] * a + y_f ** 2 * C * w_f - g[-4] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_f = [0, 1, 2, 2]

# 求解方程组
best_k_f = fsolve(equations_f, initial_guess_f)
best_kf = {best_k_f[1], best_k_f[2], best_k_f[3]}
print("城市-4的最优决策变量:", best_kf)

def equations_g(qg):
    # 定义已知量
    x_g = 1

    # 解析方程
    lambda_g, y_g, z_g, w_g = qg
    eq1 = x_g * (y_g ** 2 * C - y_g ** 2 * (1 - z_g) * p[5]) + lambda_g * y_g ** 2 * C
    eq2 = x_g * (2 * y_g * w_g * (1 - z_g) * p[5] - 2 * y_g * w_g * C) + 2 * lambda_g * y_g * C * w_g
    eq3 = x_g * w_g * (2 * (p[5] - C) * y_g - 3 * C * y_g ** 2)
    eq4 = lambda_g * (E + A[5] * a + y_g ** 2 * C * w_g - g[5] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_g = [0.5, 0.3, 0.5, 3]

# 求解方程组
best_k_g = fsolve(equations_g, initial_guess_g)
best_kg = {best_k_g[1], best_k_g[2], best_k_g[3]}
print("城市5的最优决策变量:", best_kg)

def equations_h(qh):
    # 定义已知量
    x_h = 1

    # 解析方程
    lambda_h, y_h, z_h, w_h = qh
    eq1 = x_h * (y_h ** 2 * C - y_h ** 2 * (1 - z_h) * p[-5]) + lambda_h * y_h ** 2 * C
    eq2 = x_h * (2 * y_h * w_h * (1 - z_h) * p[-5] - 2 * y_h * w_h * C) + 2 * lambda_h * y_h * C * w_h
    eq3 = x_h * w_h * (2 * (p[-5] - C) * y_h - 3 * C * y_h ** 2)
    eq4 = lambda_h * (E + A[-5] * a + y_h ** 2 * C * w_h - g[-5] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_h = [0, 0.5, 2, 4]

# 求解方程组
best_k_h = fsolve(equations_h, initial_guess_h)
best_kh = {best_k_h[1], best_k_h[2], best_k_h[3]}
print("城市-5的最优决策变量:", best_kh)

def equations_i(qi):
    # 定义已知量
    x_i = 1

    # 解析方程
    lambda_i, y_i, z_i, w_i = qi
    eq1 = x_i * (y_i ** 2 * C - y_i ** 2 * (1 - z_i) * p[6]) + lambda_i * y_i ** 2 * C
    eq2 = x_i * (2 * y_i * w_i * (1 - z_i) * p[6] - 2 * y_i * w_i * C) + 2 * lambda_i * y_i * C * w_i
    eq3 = x_i * w_i * (2 * (p[6] - C) * y_i - 3 * C * y_i ** 2)
    eq4 = lambda_i * (E + A[6] * a + y_i ** 2 * C * w_i - g[6] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_i = [0, 1, 2, 2]

# 求解方程组
best_k_i = fsolve(equations_i, initial_guess_i)
best_ki = {best_k_i[1], best_k_i[2], best_k_i[3]}
print("城市6的最优决策变量:", best_ki)

def equations_j(qj):
    # 定义已知量
    x_j = 1

    # 解析方程
    lambda_j, y_j, z_j, w_j = qj
    eq1 = x_j * (y_j ** 2 * C - y_j ** 2 * (1 - z_j) * p[-6]) + lambda_j * y_j ** 2 * C
    eq2 = x_j * (2 * y_j * w_j * (1 - z_j) * p[-6] - 2 * y_j * w_j * C) + 2 * lambda_j * y_j * C * w_j
    eq3 = x_j * w_j * (2 * (p[-6] - C) * y_j - 3 * C * y_j ** 2)
    eq4 = lambda_j * (E + A[-6] * a + y_j ** 2 * C * w_j - g[-6] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_j = [0, 1, 2, 2]

# 求解方程组
best_k_j = fsolve(equations_j, initial_guess_j)
best_kj = {best_k_j[1], best_k_j[2], best_k_j[3]}
print("城市-6的最优决策变量:", best_kj)

def equations_k(qk):
    # 定义已知量
    x_k = 1

    # 解析方程
    lambda_k, y_k, z_k, w_k = qk
    eq1 = x_k * (y_k ** 2 * C - y_k ** 2 * (1 - z_k) * p[7]) + lambda_k * y_k ** 2 * C
    eq2 = x_k * (2 * y_k * w_k * (1 - z_k) * p[7] - 2 * y_k * w_k * C) + 2 * lambda_k * y_k * C * w_k
    eq3 = x_k * w_k * (2 * (p[7] - C) * y_k - 3 * C * y_k ** 2)
    eq4 = lambda_k * (E + A[7] * a + y_k ** 2 * C * w_k - g[7] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_k = [0, 1, 2, 3]

# 求解方程组
best_k_k = fsolve(equations_k, initial_guess_k)
best_kk = {best_k_k[1], best_k_k[2], best_k_k[3]}
print("城市7的最优决策变量:", best_kk)

def equations_l(ql):
    # 定义已知量
    x_l = 1

    # 解析方程
    lambda_l, y_l, z_l, w_l = ql
    eq1 = x_l * (y_l ** 2 * C - y_l ** 2 * (1 - z_l) * p[-7]) + lambda_l * y_l ** 2 * C
    eq2 = x_l * (2 * y_l * w_l * (1 - z_l) * p[-7] - 2 * y_l * w_l * C) + 2 * lambda_l * y_l * C * w_l
    eq3 = x_l * w_l * (2 * (p[-7] - C) * y_l - 3 * C * y_l ** 2)
    eq4 = lambda_l * (E + A[-7] * a + y_l ** 2 * C * w_l - g[-7] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_l = [0, 1, 2, 2]

# 求解方程组
best_k_l = fsolve(equations_l, initial_guess_l)
best_kl = {best_k_l[1], best_k_l[2], best_k_l[3]}
print("城市-7的最优决策变量:", best_kl)

def equations_m(qm):
    # 定义已知量
    x_m = 1

    # 解析方程
    lambda_m, y_m, z_m, w_m = qm
    eq1 = x_m * (y_m ** 2 * C - y_m ** 2 * (1 - z_m) * p[8]) + lambda_m * y_m ** 2 * C
    eq2 = x_m * (2 * y_m * w_m * (1 - z_m) * p[8] - 2 * y_m * w_m * C) + 2 * lambda_m * y_m * C * w_m
    eq3 = x_m * w_m * (2 * (p[8] - C) * y_m - 3 * C * y_m ** 2)
    eq4 = lambda_m * (E + A[8] * a + y_m ** 2 * C * w_m - g[8] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_m = [0, 1, 2, 2]

# 求解方程组
best_k_m = fsolve(equations_m, initial_guess_m)
best_km = {best_k_m[1], best_k_m[2], best_k_m[3]}
print("城市8的最优决策变量:", best_km)

def equations_n(qn):
    # 定义已知量
    x_n = 1

    # 解析方程
    lambda_n, y_n, z_n, w_n = qn
    eq1 = x_n * (y_n ** 2 * C - y_n ** 2 * (1 - z_n) * p[-8]) + lambda_n * y_n ** 2 * C
    eq2 = x_n * (2 * y_n * w_n * (1 - z_n) * p[-8] - 2 * y_n * w_n * C) + 2 * lambda_n * y_n * C * w_n
    eq3 = x_n * w_n * (2 * (p[-8] - C) * y_n - 3 * C * y_n ** 2)
    eq4 = lambda_n * (E + A[-8] * a + y_n ** 2 * C * w_n - g[-8] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_n = [0, 1, 2, 2]

# 求解方程组
best_k_n = fsolve(equations_n, initial_guess_n)
best_kn = {best_k_n[1], best_k_n[2], best_k_n[3]}
print("城市-8的最优决策变量:", best_kn)

def equations_o(qo):
    # 定义已知量
    x_o = 1

    # 解析方程
    lambda_o, y_o, z_o, w_o = qo
    eq1 = x_o * (y_o ** 2 * C - y_o ** 2 * (1 - z_o) * p[9]) + lambda_o * y_o ** 2 * C
    eq2 = x_o * (2 * y_o * w_o * (1 - z_o) * p[9] - 2 * y_o * w_o * C) + 2 * lambda_o * y_o * C * w_o
    eq3 = x_o * w_o * (2 * (p[9] - C) * y_o - 3 * C * y_o ** 2)
    eq4 = lambda_o * (E + A[9] * a + y_o ** 2 * C * w_o - g[9] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_o = [0, 1, 2, 2]

# 求解方程组
best_k_o = fsolve(equations_o, initial_guess_o)
best_ko = {best_k_o[1], best_k_o[2], best_k_o[3]}
print("城市9的最优决策变量:", best_ko)

def equations_p(qp):
    # 定义已知量
    x_p = 1

    # 解析方程
    lambda_p, y_p, z_p, w_p = qp
    eq1 = x_p * (y_p ** 2 * C - y_p ** 2 * (1 - z_p) * p[-9]) + lambda_p * y_p ** 2 * C
    eq2 = x_p * (2 * y_p * w_p * (1 - z_p) * p[-9] - 2 * y_p * w_p * C) + 2 * lambda_p * y_p * C * w_p
    eq3 = x_p * w_p * (2 * (p[-9] - C) * y_p - 3 * C * y_p ** 2)
    eq4 = lambda_p * (E + A[-9] * a + y_p ** 2 * C * w_p - g[-9] * delta)

    return [eq1, eq2, eq3, eq4]

# 初始猜测值
initial_guess_p = [0, 1, 2, 4]

# 求解方程组
best_k_p = fsolve(equations_p, initial_guess_p)
best_kp = {best_k_p[1], best_k_p[2], best_k_p[3]}
print("城市-9的最优决策变量:", best_kp)

# 使用隐枚举进行决策优化
def optimize_decision():
    best_x = None  # 最佳城市选择
    best_k = {'y': {city: 0 for city in cities}, 'w': {city: 0 for city in cities}, 'z': {city: 0 for city in cities}}  # 存储最佳TOD参数
    max_profit = float('-inf')  # 初始化最大利润为负无穷

    # 遍历所有城市组合的排列
    for combination in itertools.product([0, 1], repeat=len(cities)):
        x = dict(zip(cities, combination))  # 生成城市选择字典
        # 确保只能选择一种正数和一种负数城市
        if not (sum(x[i] for i in [2, -2]) == 1 and sum(x[i] for i in [3, -3]) == 1 and sum(x[i] for i in [4, -4]) == 1 and sum(x[i] for i in [5, -5]) == 1 and sum(x[i] for i in [6, -6]) == 1 and sum(x[i] for i in [7, -7]) == 1 and sum(x[i] for i in [8, -8]) == 1 and sum(x[i] for i in [9, -9]) == 1):
            continue

        # 使用KKT条件优化每个城市的TOD参数
        for city in cities:
            y, w, z = optimize_tod_params(x, city)  # 优化TOD参数
            best_k['y'][city] = y  # 更新最佳参数
            best_k['w'][city] = w
            best_k['z'][city] = z

        # 计算当前选择方案的利润
        profit = calculate_railway_department_profit(x, best_k['y'], best_k['w'], best_k['z'])
        # 如果当前方案利润更高，则更新最佳方案
        if profit > max_profit:
            max_profit = profit
            best_x = x

    return best_x, best_k, profit  # 返回最佳城市选择和相应参数

# 执行优化决策
best_x, best_k, profit = optimize_decision()


print("best station x:", best_x)
print("best profit", profit)