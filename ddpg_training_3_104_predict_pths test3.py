import time
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from LaserAlignment_104_2 import LaserAlignmentEnv
import matplotlib.pyplot as plt
from tkinter import messagebox
import csv
import glob
from MotorCalibrationProcessor import MotorCalibrationProcessor
import threading
import signal
import sys
import select
import msvcrt


# 定义DDPG的Actor和Critic（保持不变）
class DDPGActor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(DDPGActor, self).__init__()
        self.max_action = max_action
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 128)
        self.fc5 = nn.Linear(128, action_dim)

        # 初始化权重
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.xavier_uniform_(self.fc4.weight)
        nn.init.uniform_(self.fc5.weight, -3e-3, 3e-3)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = torch.tanh(self.fc5(x))
        return self.max_action * x


def load_ddpg_model(model_path):
    """加载DDPG模型"""
    try:
        ddpg_actor = torch.load(model_path, map_location='cpu', weights_only=False)
        ddpg_actor.eval()
        return ddpg_actor
    except Exception as e:
        messagebox.showerror("模型错误", f"无法加载模型: {str(e)}")
        sys.exit(1)


class VectorCoefficientProcessor:
    # 正反转系数调整
    def __init__(self):
        self.coefficients = {
            0: {"positive": 1.0, "negative": 1.0},
            1: {"positive": 1.0, "negative": 1.0},
            2: {"positive": 1.0, "negative": 1.0},
            3: {"positive": 1.0, "negative": 1.0},
            4: {"positive": 1.0, "negative": 1.0},
            5: {"positive": 1.0, "negative": 1.0}
        }


# 全局变量，用于控制程序运行
running = True


def signal_handler(sig, frame):
    """处理Ctrl+C信号"""
    global running
    print("\n接收到停止信号，正在保存数据并退出...")
    running = False


def check_user_input():
    """检查用户输入（跨平台兼容版本）"""
    global running

    # 根据操作系统选择不同的输入检测方法
    if sys.platform == "win32":
        # Windows系统使用msvcrt
        while running:
            if msvcrt.kbhit():  # 检查是否有按键
                key = msvcrt.getch().decode('utf-8').lower()
                if key == 'q':
                    print("\n用户请求停止，正在保存数据并退出...")
                    running = False
                    break
            time.sleep(0.1)  # 避免CPU占用过高
    else:
        # Unix/Linux/Mac系统使用select
        while running:
            # 检查标准输入是否有数据可读
            if select.select([sys.stdin], [], [], 0.1)[0]:
                key = sys.stdin.read(1)
                if key.lower() == 'q':
                    print("\n用户请求停止，正在保存数据并退出...")
                    running = False
                    break


def calculate_euclidean_distance(state):
    """计算每个镜子状态的欧氏距离"""
    distances = []
    for i in range(state.shape[0]):
        dist = np.sqrt(state[i, 0] ** 2 + state[i, 1] ** 2)
        distances.append(dist)
    return distances


def apply_random_perturbation(env, processor):
    """应用随机扰动（参照reset函数）"""
    print("应用随机扰动...")

    # 生成随机动作（参照reset函数逻辑）
    random_action = np.zeros(6)
    for i in range(6):
        random_action[i] = np.random.uniform(-2000, 2000)

    # 执行扰动
    env.execute_motor_commands(random_action)

    return env.get_current_state()


def save_data_and_plot(all_states, all_euclidean_distances, all_timestamps, output_dir, model_name):
    """保存数据并绘制图表"""
    print("\n保存状态数据...")

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 保存原始状态数据
    states_file = os.path.join(output_dir, f'all_states_{model_name}.txt')
    with open(states_file, 'w') as f:
        f.write("时间戳,镜子1_X,镜子1_Y,镜子2_X,镜子2_Y,镜子3_X,镜子3_Y,镜子4_X,镜子4_Y\n")
        for i, (timestamp, state) in enumerate(zip(all_timestamps, all_states)):
            f.write(f"{timestamp:.2f},")
            for j in range(4):
                f.write(f"{state[j, 0]:.2f},{state[j, 1]:.2f}")
                if j < 3:
                    f.write(",")
            f.write("\n")

    # 保存欧氏距离数据
    distances_file = os.path.join(output_dir, f'euclidean_distances_{model_name}.txt')
    with open(distances_file, 'w') as f:
        f.write("时间戳,镜子1距离,镜子2距离,镜子3距离,镜子4距离\n")
        for i, (timestamp, distances) in enumerate(zip(all_timestamps, all_euclidean_distances)):
            f.write(f"{timestamp:.2f},")
            for j in range(4):
                f.write(f"{distances[j]:.2f}")
                if j < 3:
                    f.write(",")
            f.write("\n")

    # 转换为相对时间（从开始算起）
    if len(all_timestamps) > 0:
        relative_times = [(t - all_timestamps[0]) for t in all_timestamps]
    else:
        relative_times = []

    # 收集扰动点时间
    perturbation_times = []
    for j in range(1, len(all_timestamps)):
        if all_timestamps[j] - all_timestamps[j - 1] > 55:  # 大约60秒间隔
            perturbation_times.append(relative_times[j] if relative_times else 0)

    # 为每个镜子创建独立的图表（使用英文标签）
    mirror_names = ['Mirror1', 'Mirror2', 'Mirror3', 'Mirror4']
    colors = ['red', 'blue', 'green', 'orange']

    saved_files = []

    for i in range(4):
        # 创建独立图表
        plt.figure(figsize=(10, 6))

        # 获取当前镜子的距离数据
        distances = [d[i] for d in all_euclidean_distances]

        # 使用英文标签
        plt.plot(relative_times, distances, color=colors[i], linewidth=2, label=f'{mirror_names[i]} Distance')
        plt.title(f'{mirror_names[i]} - Euclidean Distance Change')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Euclidean Distance (pixels)')
        plt.grid(True, alpha=0.3)
        plt.legend()

        # 标记扰动点
        for pt in perturbation_times:
            plt.axvline(x=pt, color='gray', linestyle='--', alpha=0.7,
                        label='Perturbation' if pt == perturbation_times[0] else "")

        # 如果有扰动点，再次添加图例以确保显示
        if perturbation_times:
            plt.legend()

        # 保存图表
        plot_file = os.path.join(output_dir, f'{mirror_names[i]}_euclidean_distance_{model_name}.png')
        plt.tight_layout()
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

        saved_files.append(plot_file)
        print(f"{mirror_names[i]} chart saved to: {plot_file}")

    print(f"Data saved to: {states_file}")
    print(f"Distance data saved to: {distances_file}")
    print(f"Total {len(saved_files)} chart files saved")


def print_time_statistics(time_stats, model_name):
    """打印时间统计信息"""
    print("\n" + "=" * 60)
    print(f"模型 {model_name} 时间统计")
    print("=" * 60)

    # 电机执行时间统计
    if time_stats['motor_execution_times']:
        motor_times = time_stats['motor_execution_times']
        print(f"电机执行统计:")
        print(f"  总次数: {len(motor_times)}")
        print(f"  总时间: {sum(motor_times):.6f} 秒")
        print(f"  平均时间: {np.mean(motor_times):.6f} 秒")
        print(f"  最大时间: {max(motor_times):.6f} 秒")
        print(f"  最小时间: {min(motor_times):.6f} 秒")
        print(f"  标准差: {np.std(motor_times):.6f} 秒")

    # 执行后处理时间统计
    if time_stats['post_processing_times']:
        post_times = time_stats['post_processing_times']
        print(f"\n执行后处理统计:")
        print(f"  总次数: {len(post_times)}")
        print(f"  总时间: {sum(post_times):.6f} 秒")
        print(f"  平均时间: {np.mean(post_times):.6f} 秒")
        print(f"  最大时间: {max(post_times):.6f} 秒")
        print(f"  最小时间: {min(post_times):.6f} 秒")
        print(f"  标准差: {np.std(post_times):.6f} 秒")

    # 模型推理时间统计
    if time_stats['inference_times']:
        inference_times = time_stats['inference_times']
        print(f"模型推理统计:")
        print(f"  总次数: {len(inference_times)}")
        print(f"  总时间: {sum(inference_times):.6f} 秒")
        print(f"  平均时间: {np.mean(inference_times):.6f} 秒")
        print(f"  最大时间: {max(inference_times):.6f} 秒")
        print(f"  最小时间: {min(inference_times):.6f} 秒")
        print(f"  标准差: {np.std(inference_times):.6f} 秒")

    # 动作执行时间统计
    if time_stats['action_times']:
        action_times = time_stats['action_times']
        print(f"\n动作执行统计:")
        print(f"  总次数: {len(action_times)}")
        print(f"  总时间: {sum(action_times):.6f} 秒")
        print(f"  平均时间: {np.mean(action_times):.6f} 秒")
        print(f"  最大时间: {max(action_times):.6f} 秒")
        print(f"  最小时间: {min(action_times):.6f} 秒")
        print(f"  标准差: {np.std(action_times):.6f} 秒")

    # 状态获取时间统计
    if time_stats['state_times']:
        state_times = time_stats['state_times']
        print(f"\n状态获取统计:")
        print(f"  总次数: {len(state_times)}")
        print(f"  总时间: {sum(state_times):.6f} 秒")
        print(f"  平均时间: {np.mean(state_times):.6f} 秒")
        print(f"  最大时间: {max(state_times):.6f} 秒")
        print(f"  最小时间: {min(state_times):.6f} 秒")
        print(f"  标准差: {np.std(state_times):.6f} 秒")

    # 总时间统计
    total_time = time_stats['total_time']
    print(f"\n总运行时间: {total_time:.2f} 秒")

    # 各阶段时间占比
    if total_time > 0:
        inference_ratio = sum(time_stats['inference_times']) / total_time * 100
        action_ratio = sum(time_stats['action_times']) / total_time * 100
        state_ratio = sum(time_stats['state_times']) / total_time * 100
        other_ratio = 100 - inference_ratio - action_ratio - state_ratio

        print(f"\n时间占比分析:")
        print(f"  模型推理: {inference_ratio:.2f}%")
        print(f"  动作执行: {action_ratio:.2f}%")
        print(f"  状态获取: {state_ratio:.2f}%")
        print(f"  其他操作: {other_ratio:.2f}%")


def save_time_statistics(time_stats, output_dir, model_name):
    """保存时间统计信息到文件"""
    stats_file = os.path.join(output_dir, f'time_statistics_{model_name}.csv')

    with open(stats_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['统计类型', '总次数', '总时间(秒)', '平均时间(秒)', '最大时间(秒)', '最小时间(秒)', '标准差(秒)'])

        # 电机执行统计
        if time_stats['motor_execution_times']:
            motor_times = time_stats['motor_execution_times']
            writer.writerow([
                '电机执行',
                len(motor_times),
                sum(motor_times),
                np.mean(motor_times),
                max(motor_times),
                min(motor_times),
                np.std(motor_times)
            ])

        # 执行后处理统计
        if time_stats['post_processing_times']:
            post_times = time_stats['post_processing_times']
            writer.writerow([
                '执行后处理',
                len(post_times),
                sum(post_times),
                np.mean(post_times),
                max(post_times),
                min(post_times),
                np.std(post_times)
            ])

        # 动作执行统计
        if time_stats['action_times']:
            action_times = time_stats['action_times']
            writer.writerow([
                '动作执行',
                len(action_times),
                sum(action_times),
                np.mean(action_times),
                max(action_times),
                min(action_times),
                np.std(action_times)
            ])

        # 状态获取统计
        if time_stats['state_times']:
            state_times = time_stats['state_times']
            writer.writerow([
                '状态获取',
                len(state_times),
                sum(state_times),
                np.mean(state_times),
                max(state_times),
                min(state_times),
                np.std(state_times)
            ])

    print(f"时间统计已保存到: {stats_file}")


def predict_ddpg(model_path, output_dir, episodes, distribution_plot):
    """运行预测并持续监控状态"""
    global running

    # 创建保存目录
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    os.makedirs(output_dir, exist_ok=True)
    position_base = []

    # 创建处理器实例
    processor = MotorCalibrationProcessor("motor_calibration_results.txt")

    # 环境参数
    state_normalized_scale = 1000

    # 初始化环境
    distances = np.array([928, 1237, 1986])
    try:
        with open('.//info//spot_location_base.txt', 'r') as file:
            lines = file.readlines()
            for i, line in enumerate(lines):
                if i < distances.shape[0] + 1:
                    coords = line.strip().split(': ')[1].strip('()').split(',')
                    position_base.append([float(coords[0]), float(coords[1])])
            print(f'position_base: {position_base}')
    except FileNotFoundError:
        print("未发现文件：spot_location_base.txt！")

    # 加载模型
    ddpg_actor = load_ddpg_model(model_path)

    # 初始化环境
    env_evaluate = LaserAlignmentEnv(distances, position_base, state_normalized_scale)

    # 存储所有状态和欧氏距离
    all_states = []
    all_euclidean_distances = []
    all_timestamps = []

    # 存储历史状态和动作用于学习率调整
    previous_states = []
    previous_actions = []

    # 标记是否刚刚进行了随机扰动
    just_perturbed = False

    # 时间统计变量
    time_stats = {
        'inference_times': [],  # 模型推理时间
        'motor_execution_times': [],  # 电机执行时间（纯硬件执行）
        'post_processing_times': [],  # 执行后处理时间（状态更新、奖励计算等）
        'action_times': [],  # 整个动作执行总时间（保持兼容性）
        'state_times': [],  # 状态获取时间
        'total_time': 0  # 总运行时间
    }

    # 定义基于镜子状态的优化函数
    def vector_based_action_adjustment(eval_state, new_action):
        """基于镜子x、y值的向量系数调整 - 增加调整力度"""
        vector_coefficients = np.ones(6)

        # 第二面镜子（索引1）对应的动作维度：0-1
        x2, y2 = eval_state[1, 0], eval_state[1, 1]
        # 增加调整力度：降低分母，提高系数上限
        x_coeff_2 = min(4.0, 1.0 + abs(x2) / 3.0)  # 最大4.0倍，分母从5.0降到3.0
        y_coeff_2 = min(4.0, 1.0 + abs(y2) / 3.0)
        vector_coefficients[0] *= x_coeff_2
        vector_coefficients[1] *= y_coeff_2

        # 第三面镜子（索引2）对应的动作维度：2-3
        x3, y3 = eval_state[2, 0], eval_state[2, 1]
        x_coeff_3 = min(4.0, 1.0 + abs(x3) / 3.0)
        y_coeff_3 = min(4.0, 1.0 + abs(y3) / 3.0)
        vector_coefficients[2] *= x_coeff_3
        vector_coefficients[3] *= y_coeff_3

        # 第四面镜子（索引3）对应的动作维度：4-5
        x4, y4 = eval_state[3, 0], eval_state[3, 1]
        x_coeff_4 = min(4.0, 1.0 + abs(x4) / 3.0)
        y_coeff_4 = min(4.0, 1.0 + abs(y4) / 3.0)
        vector_coefficients[4] *= x_coeff_4
        vector_coefficients[5] *= y_coeff_4

        print("vector_coefficients: ", vector_coefficients)
        print("new_action * vector_coefficients:", new_action * vector_coefficients)
        return new_action * vector_coefficients

    def adaptive_convergence_adjustment(eval_state, new_action):
        """自适应收敛调整：分段细化调整策略，确保平稳收敛并防止过调"""
        convergence_factors = np.ones(6)

        # 定义多级收敛阈值和对应的调整因子
        convergence_thresholds = [
            (5, 1),  # 5 < 偏差 ≤ 10
            (1, 0.5),  # 1 < 偏差 ≤ 5
            (0, 0.1)  # 偏差 ≤ 0.5
        ]

        # 第二面镜子（索引1）对应的动作维度：0-1
        x2, y2 = eval_state[1, 0], eval_state[1, 1]
        x2_factor = get_adjustment_factor(abs(x2), convergence_thresholds)
        y2_factor = get_adjustment_factor(abs(y2), convergence_thresholds)
        convergence_factors[0] *= x2_factor
        convergence_factors[1] *= y2_factor

        # 第三面镜子（索引2）对应的动作维度：2-3
        x3, y3 = eval_state[2, 0], eval_state[2, 1]
        x3_factor = get_adjustment_factor(abs(x3), convergence_thresholds)
        y3_factor = get_adjustment_factor(abs(y3), convergence_thresholds)
        convergence_factors[2] *= x3_factor
        convergence_factors[3] *= y3_factor

        # 第四面镜子（索引3）对应的动作维度：4-5
        x4, y4 = eval_state[3, 0], eval_state[3, 1]
        x4_factor = get_adjustment_factor(abs(x4), convergence_thresholds)
        y4_factor = get_adjustment_factor(abs(y4), convergence_thresholds)
        convergence_factors[4] *= x4_factor
        convergence_factors[5] *= y4_factor

        return new_action * convergence_factors

    def get_adjustment_factor(deviation, thresholds):
        """根据偏差大小获取调整因子"""
        for threshold, factor in thresholds:
            if deviation > threshold:
                return factor

        # 如果偏差小于所有阈值，返回最小因子
        return thresholds[-1][1]

    def adaptive_learning_rate_adjustment(eval_state, new_action, model_action):
        """自适应学习率调整：基于历史动作效果动态调整"""
        if len(previous_states) < 2:
            return new_action

        learning_factors = np.ones(6)

        for i in range(1, 4):  # 对每面镜子
            current_state = eval_state[i]
            previous_state = previous_states[-2][i]  # 上一次的状态

            # 计算状态变化
            delta_x = current_state[0] - previous_state[0]
            delta_y = current_state[1] - previous_state[1]

            # 对应的动作索引
            action_idx_x = (i - 1) * 2
            action_idx_y = action_idx_x + 1

            # 上一次执行的动作
            prev_action_x = previous_actions[-1][action_idx_x] if len(previous_actions) > 0 else 0
            prev_action_y = previous_actions[-1][action_idx_y] if len(previous_actions) > 0 else 0

            # 检查动作效果：理想情况是动作方向与状态变化方向相反（向零点收敛）
            if prev_action_x != 0:
                effectiveness_x = -delta_x / prev_action_x  # 正值表示有效，负值表示过度调整
                if effectiveness_x < -0.1:  # 过度调整
                    learning_factors[action_idx_x] *= 0.7
                elif effectiveness_x > 0.1:  # 有效调整
                    learning_factors[action_idx_x] *= 2

            if prev_action_y != 0:
                effectiveness_y = -delta_y / prev_action_y
                if effectiveness_y < -0.1:
                    learning_factors[action_idx_y] *= 0.7
                elif effectiveness_y > 0.1:
                    learning_factors[action_idx_y] *= 2

        return new_action * learning_factors

    # 记录开始时间
    total_start_time = time.time()

    # 初始扰动
    eval_state = apply_random_perturbation(env_evaluate, processor)
    # 标记刚刚进行了扰动
    just_perturbed = True

    all_states.append(eval_state.copy())
    distances = calculate_euclidean_distance(eval_state)
    all_euclidean_distances.append(distances)
    all_timestamps.append(time.time())

    # 时间跟踪
    start_time = time.time()
    last_perturbation_time = start_time
    last_check_time = start_time

    # 启动用户输入监听线程
    input_thread = threading.Thread(target=check_user_input)
    input_thread.daemon = True
    input_thread.start()

    # 主循环
    step_count = 0
    max_steps = episodes * 20000000

    while running and step_count < max_steps:
        current_time = time.time()

        # 检查是否需要随机扰动（每隔60秒）
        if current_time - last_perturbation_time >= 100:
            eval_state = apply_random_perturbation(env_evaluate, processor)
            last_perturbation_time = current_time
            last_check_time = current_time

            # 标记刚刚进行了扰动
            just_perturbed = True

            # 保存扰动后的状态
            all_states.append(eval_state.copy())
            current_distances = calculate_euclidean_distance(eval_state)
            all_euclidean_distances.append(current_distances)
            all_timestamps.append(current_time)

        # 检查是否需要调整（有任何镜子欧氏距离 > 1）
        current_distances = calculate_euclidean_distance(eval_state)
        max_distance = max(current_distances)

        if max_distance > 1:
            step_count += 1

            # 模型推理时间统计
            inference_start = time.time()

            # 准备状态输入
            normalized_state = eval_state / state_normalized_scale
            state_tensor = torch.FloatTensor(normalized_state).unsqueeze(0)

            with torch.no_grad():
                action = ddpg_actor(state_tensor.flatten()).numpy().flatten()

                # 应用权重和逆动作计算
                weights = np.array([0.02, 0.02, 0.03, 0.03, 0.04, 0.04])
                spot_movement = action * weights
                new_action = processor.calculate_inverse_action(spot_movement)

                # 应用自适应学习率调整（如果有历史数据）
                if len(previous_states) > 0:
                    new_action = adaptive_learning_rate_adjustment(eval_state, new_action, action)

                # 确保符号一致性
                sign_mask = np.sign(action) != np.sign(new_action)
                new_action[sign_mask] = np.abs(new_action[sign_mask]) * np.sign(action[sign_mask])

                # 保存当前状态（用于学习率调整）
                current_state_copy = eval_state.copy()

                print(f"模型输出action: {action}")
                print(f"处理后new_action: {new_action}")

                # 应用基于向量系数的优化调整
                new_action = adaptive_convergence_adjustment(eval_state, new_action)

            inference_end = time.time()
            time_stats['inference_times'].append(inference_end - inference_start)

            if not np.any(np.isnan(new_action)):
                # 保存当前状态到历史记录
                previous_states.append(current_state_copy)
                previous_actions.append(new_action.copy())

                # 保持历史记录长度合理
                if len(previous_states) > 10:
                    previous_states.pop(0)
                if len(previous_actions) > 10:
                    previous_actions.pop(0)

                # 动作执行时间统计
                action_start = time.time()
                current_step = step_count

                # 电机执行开始时间
                motor_start = time.time()
                eval_state, eval_reward, eval_done, _, motor_time, post_process_time = env_evaluate.step(
                    eval_state, new_action, current_step, ddpg_actor, "", process='eval'
                )
                motor_end = time.time()

                # 记录细分的时间
                time_stats['motor_execution_times'].append(motor_time)
                time_stats['post_processing_times'].append(post_process_time)

                # 保持原有的总动作时间统计（兼容性）
                action_end = time.time()
                time_stats['action_times'].append(action_end - action_start)

                print(f"执行后状态: {eval_state}")

                # 状态获取时间统计
                state_start = time.time()
                # 保存调整后的状态
                all_states.append(eval_state.copy())
                current_distances = calculate_euclidean_distance(eval_state)
                all_euclidean_distances.append(current_distances)
                all_timestamps.append(time.time())
                state_end = time.time()
                time_stats['state_times'].append(state_end - state_start)

                # 如果刚刚进行了扰动，现在重置标记
                if just_perturbed:
                    just_perturbed = False
        else:
            # 所有镜子欧氏距离均 <= 5，不进行模型推理，等待下一次扰动
            current_time = time.time()
            if current_time - last_check_time >= 5:  # 每5秒检查一次状态
                last_check_time = current_time

                # 如果刚刚进行了扰动，现在重置标记
                if just_perturbed:
                    just_perturbed = False

                # 状态获取时间统计
                state_start = time.time()
                # 保存当前状态（即使没有调整）
                all_states.append(eval_state.copy())
                all_euclidean_distances.append(current_distances)
                all_timestamps.append(current_time)
                state_end = time.time()
                time_stats['state_times'].append(state_end - state_start)

        # 短暂暂停，避免过于频繁的检查
        time.sleep(0.1)

    # 记录总运行时间
    time_stats['total_time'] = time.time() - total_start_time

    # 保存数据并绘制图表
    save_data_and_plot(all_states, all_euclidean_distances, all_timestamps, output_dir, model_name)

    # 打印和保存时间统计信息
    print_time_statistics(time_stats, model_name)
    save_time_statistics(time_stats, output_dir, model_name)

    return len(all_states)


def main(model_dir, episodes):
    """主函数"""
    global running

    # 设置信号处理，捕获Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)

    # 创建输出目录（当前目录下的output文件夹）
    output_dir = os.path.join(os.getcwd(), "output")
    os.makedirs(output_dir, exist_ok=True)

    # 日志文件路径
    log_path = os.path.join(output_dir, "prediction_log.csv")

    # 获取所有pth文件
    model_paths = glob.glob(os.path.join(model_dir, "*.pth"))
    print(f"找到模型文件: {model_paths}")

    if len(model_paths) == 1:
        distribution_plot = True
    else:
        distribution_plot = False

    # 准备日志文件
    with open(log_path, 'w', newline='') as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["Model Name", "Total Steps", "Timestamp", "Exit Reason"])

        for model_path in model_paths:
            try:
                start_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                model_name = os.path.basename(model_path)
                print("=" * 60)
                print(f"处理模型: {model_name}")
                print(f"输出目录: {output_dir}")

                # 重置运行标志
                running = True

                # 运行预测
                total_steps = predict_ddpg(model_path, output_dir, episodes, distribution_plot)

                # 记录退出原因
                exit_reason = "用户中断" if not running else "正常完成"

                # 记录日志
                writer.writerow([model_name, total_steps, start_time, exit_reason])
                print(f"完成。总步数: {total_steps}, 退出原因: {exit_reason}")

            except Exception as e:
                print(f"处理 {model_path} 时出错: {str(e)}")
                writer.writerow([model_name, "ERROR", start_time, str(e)])


if __name__ == "__main__":
    model_dir = "./models"
    episodes = 1  # 这个参数现在表示监控的持续时间因子

    main(model_dir, episodes)
    print("所有预测完成。")