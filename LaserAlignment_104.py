import time
import numpy as np
import torch.nn as nn
import torch
import zmq
import sys
import os
import tkinter as tk
from tkinter import messagebox
# from laser_system_simulation import MirrorSystemController
import matplotlib.pyplot as plt

# 模型定义
class PolicyNetwork(nn.Module):
    def __init__(self):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(8, 128)  # 4个反射镜的位置差
        self.fc2 = nn.Linear(128, 6)   # 6个调节值

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 环境定义
class LaserAlignmentEnv:
    def __init__(self, distances, base_positions, state_normalized_scale, action_threshold=1e-30):
        self.base_positions = base_positions
        self.current_positions = np.zeros((len(self.base_positions), 2))
        self.distances = distances  # 反射镜间的距离
        self.effective_range = 1000  # 有效区域定义为正负1000像素
        self.last_actions = []  # 存储最近的3个动作
        self.reverse = False  # 标志位，用于指示是否反转动作
        self.message = []
        self.total_action = np.zeros((len(self.base_positions)-1)*2)
        self.consecutive_success = 0
        self.action_threshold = action_threshold  # 有效性判断阈值
        # self.laser_simulation_system = MirrorSystemController()
        self.current_positions_vector = np.zeros((len(self.base_positions)-1)*2)
        self.state_normalized_scale = state_normalized_scale
        self.consecutive_counts = np.zeros(4, dtype=int)


    def reset(self):
        if not self.check_effective_area():
            print(f'本次训练初始化失败：当前各反射镜上光斑位置是')
            print(f'{self.current_positions}')
            # sys.exit(1)
            # 创建弹窗并等待用户确认
            root = tk.Tk()
            root.withdraw()  # 隐藏主窗口
            messagebox.showwarning(
                "警报",
                "初始化失败！请人工调整后点击确认。"
            )
            root.destroy()
            # 用户点击确认后继续执行（无需退出程序）
        # 计算每个元素的最大值
        # max_values = 2000000 / self.distances
        #max_values = np.abs(self.total_action)
        # 随机生成1x12的向量
        random_action = np.zeros((len(self.base_positions)-1)*2)
        for i in range((len(self.base_positions)-1)*2): # 反射镜个数
            if np.abs(self.total_action[i]) < 2000:
                if self.total_action[i] > 0:
                    min_values = -self.total_action[i]*5
                    max_values = self.total_action[i]*2
                else:
                    max_values = -self.total_action[i]*5
                    min_values = self.total_action[i]*2
            elif 2000 <= np.abs(self.total_action[i]) < 5000:
                if self.total_action[i] > 0:
                    min_values = -self.total_action[i] * 2
                    max_values = self.total_action[i] * 1
                else:
                    max_values = -self.total_action[i] * 2
                    min_values = self.total_action[i] * 1
            else:
                if self.total_action[i] > 0:
                    min_values = -self.total_action[i]*1.2
                    max_values = self.total_action[i]*0.2
                else:
                    max_values = -self.total_action[i]*1.2
                    min_values = self.total_action[i]*0.2
            if min_values == 0 and max_values == 0:
                min_values = -850
                max_values = 850

            random_action[i] = np.random.uniform(min_values, max_values)
        #     # random_action[2 * i + 1] = np.random.uniform(-max_values[i], max_values[i])  # 第2*i + 1个元素
        random_action = random_action*5
        # random_action = np.zeros((len(self.base_positions) - 1) * 2)
        print(f"本次初始化的动作是：{random_action}")
        self.execute_motor_commands(random_action)
        # time.sleep(0.3)

        return self.get_current_state()

    def get_current_state(self):
        self.update_current_positions()
        return self.current_positions - self.base_positions

    def update_current_positions(self):
        file_path = './/env//spot_location_rt.txt'

        # 检查文件是否存在
        # if not os.path.exists(file_path):
        #     print(f"未发现文件：{file_path}")
        #     return False

        # 处理每个光斑位置
        num_positions = self.distances.shape[0] + 1  # 假设需要读取的行数
        for i in range(num_positions):
            valid = False
            coords = [None, None]

            # 对每个位置尝试读取3次
            for _ in range(8):
                try:
                    if _ > 1:
                        print(f"第{_-1}次读取第{i+1}面光斑的实时坐标失败（含有nan），正在尝试第{_}次读取")
                        # time.sleep(1)
                    with open(file_path, 'r') as file:
                        lines = file.readlines()
                        # 检查行数是否足够
                        if i >= len(lines):
                            continue  # 行数不足，继续重试
                        # 解析坐标
                        line = lines[i].strip()
                        if ': ' in line:
                            _, coord_part = line.split(': ', 1)
                            x_str, y_str = coord_part.strip('()').split(',')
                            if x_str.strip() != 'None' and y_str.strip() != 'None':
                                coords = [float(x_str), float(y_str)]
                                valid = True
                                break  # 有效坐标，退出重试循环
                except (FileNotFoundError, ValueError, IndexError) as e:
                    continue  # 出现异常继续重试

            # 最终写入结果
            self.current_positions[i] = coords if valid else [None, None]

        # self.current_positions_vector = self.laser_simulation_system.drive_mirrors(self.total_action)
        # self.current_positions = np.array(self.current_positions_vector).reshape(4,2)
        # print('self.current_positions of update_current_positions已更新！')
        return True

    def check_effective_area(self):
        current_state = self.get_current_state()
        # 检查光斑是否在有效区域
        for i in range(self.distances.shape[0]+1):
            x_state = current_state[i][0]
            y_state = current_state[i][1]
            if not (-self.effective_range <= x_state <= self.effective_range and
                    -self.effective_range <= y_state <= self.effective_range):
                print(f'第{i+1}面镜子光斑超出有效区域，其当前状态是（{x_state}， {y_state }）')
                return False
        return True


    def calculate_reward2(self, current_state, actions, prev_states, current_step, consecutive_counts,
                     mirror_weights=np.ones(4),
                     single_threshold=np.ones(4)*5,
                     success_threshold=10,
                     sustain_steps=1):

        new_consecutive_counts = consecutive_counts.copy()
        total_reward = 0.0
        done = False
        current_sustain_flags = np.zeros(4, dtype=bool)

        # ==== 1. 归一化误差惩罚（改用线性误差）====
        # error_penalty = 0.0
        # for i in range(1, 4):
        #     error = np.linalg.norm(current_state[i])  # 直接使用欧氏距离
        #     error_penalty -= mirror_weights[i] * error  # 线性惩罚替代平方
        # total_reward += error_penalty * 1  # 缩放系数
        # print(f"total_reward1 = {total_reward} ")

        # ==== 2. 动态单镜达标奖励 ====
        single_reward = 0.0
        for i in range(1, 4):
            error = np.linalg.norm(current_state[i])
            threshold = single_threshold[i]

            if error < threshold:
                new_consecutive_counts[i] += 1
                # 动态奖励：误差越小奖励越高
                reward = 10.0 * (1 - error / threshold) * mirror_weights[i]
                single_reward += reward
                current_sustain_flags[i] = True
            else:
                new_consecutive_counts[i] = 0
                current_sustain_flags[i] = False

        total_reward += single_reward
        # print(f"single_reward = {single_reward} ")
        # print(f"total_reward2 = {total_reward} ")

        # ==== 3. 达标维持奖励 ====
        # sustain_reward = 0.0
        # for i in range(1, 7):
        #     if current_sustain_flags[i]:
        #         sustain_reward += 5 * mirror_weights[i] * np.log(new_consecutive_counts[i])  # 对数增长
        # total_reward += sustain_reward
        # print(f"sustain_reward = {sustain_reward} ")

        if all(new_consecutive_counts[1:]) >= sustain_steps:
            total_reward += 100
            done = True
            print(f"new_consecutive_counts是{new_consecutive_counts}")
            print("$$$$$$$$$$$$$$$$$$$$$$$$$ done done done $$$$$$$$$$$$$$$$$$$$$$$$$$$$")

        # ==== 4. 趋势奖励（增强版）====
        # trend_reward = 0.0
        # for i in range(1, 7):
        #     prev_error = np.linalg.norm(prev_states[i])
        #     current_error = np.linalg.norm(current_state[i])
        #     delta = prev_error - current_error
        #     # 趋势奖励强化：变化率越大奖励越高
        #     if delta > 0:
        #         trend_reward += 5.0 * delta / (prev_error + 1e-5)  # 相对变化率
        # total_reward += trend_reward
        # print(f"trend_reward = {trend_reward} ")
        # print(f"total_reward4 = {total_reward} ")

        # ==== 5. 动作惩罚（适配步进电机特性）====
        # L1+L2混合惩罚
        # action_penalty = -0.05 * (np.sum(np.abs(actions)) + 0.01 * np.sum(np.square(actions)))
        # total_reward += action_penalty
        # print(f"action_penalty = {action_penalty} ")
        # print(f"total_reward5 = {total_reward} ")

        # ==== 6. 全局成功奖励 ====
        total_error = np.sum(np.linalg.norm(current_state[i]) for i in range(4))
        # if total_error < success_threshold:
        #     total_reward += 100.0 * (1 - total_error / success_threshold)  # 渐进式奖励
        # （分阶段奖励）
        # if total_error < 1000:
        #     total_reward += 50 * np.exp(-total_error / 50)  # 指数衰减奖励
        # if total_error < 500:
        #     total_reward += 100 * np.exp(-total_error / 50)  # 指数衰减奖励
        # if total_error < 50:
        #     total_reward += 200 * (1 - total_error / 50)
        total_reward += 100 * np.exp(-total_error / 50)  # 指数衰减奖励
        # print(f"total_error = {total_error} ")
        # print(f"total_error_reward = {100 * np.exp(-total_error / 50)} ")

        # ==== 7. 达标步数惩罚 ====
        # total_reward -= 0.2 * current_step
        #total_reward -= current_step
        total_reward -= 0.1*current_step**2
        # print(f"total_reward_steps_penalty = {-0.1*current_step**2} ")

        return total_reward, new_consecutive_counts, done

    def step(self, state, action, current_step, model, interrupt_model_path, process):
        previous_state = state * self.state_normalized_scale
        done = False
        self.reverse = False
        execute_motor_commands_times = 0

        while  True:
            # print(f"第{execute_motor_commands_times+1}次准备执行action: {action}")
            execute_motor_commands_times +=1
            # 在设备上执行电机调整
            self.execute_motor_commands(action)
            # 等待电机调整完成
            # time.sleep(0.3)  # 等待时间可以根据实际情况调整
            self.last_actions.append(action)  # 记录最近的动作
            # print(f'当前已存入self.last_actions的是{self.last_actions}')
            if len(self.last_actions) > 3:
                self.last_actions.pop(0)  # 仅记录最近的3个动作


            # 执行action后的状态
            current_state = self.get_current_state()  # 当前光斑相对于基准位置的差

            # 动作有效性检测模块
            delta = current_state - previous_state
            invalid_actions = 0
            for i in range(len(self.distances)):  # 遍历每个反射镜的调整
                if i + 1 >= current_state.shape[0]:
                    continue  # 避免越界

                x_action = action[2 * i]
                y_action = action[2 * i + 1]
                delta_x = delta[i + 1, 0]
                delta_y = delta[i + 1, 1]
                distance = self.distances[i]

                # X方向有效性检查
                if abs(x_action) > 1e-1:  # 避免除零
                    if delta_x == 0:
                        delta_x += 1e-10  # 避免模拟光路中出现0值影响程序继续运行
                    ratio_x = delta_x / (x_action * distance)
                    if abs(ratio_x) < self.action_threshold:
                        invalid_actions += 1
                        print(f"反射镜 {i} X方向无效: 比率={ratio_x:.2f} (阈={self.action_threshold})")

                # Y方向有效性检查
                if abs(y_action) > 1e-1:
                    if delta_y == 0:
                        delta_y += 1e-10  # 避免除零
                    ratio_y = delta_y / (y_action * distance)
                    # print(f"ratio_y是{ratio_y}")
                    if abs(ratio_y) < self.action_threshold:
                        invalid_actions += 1
                        print(f"反射镜 {i} Y方向无效: 比率={ratio_y:.2f} (阈={self.action_threshold})")

            if invalid_actions > 0:
                print(f"警告: {invalid_actions}个动作未达预期效果，可能是电机超出行程")
                # 创建弹窗并等待用户确认
                root = tk.Tk()
                root.withdraw()  # 隐藏主窗口
                messagebox.showwarning(
                    "警报",
                    "动作未达预期效果，可能是电机超出行程！请人工检查后点击确认。"
                )
                root.destroy()
            else:
                break  # 所有动作都有效，退出循环

        # 计算奖励
        # reward = 0
        x_diff_previous = previous_state[:, 0]  # 之前每个反射镜的x差
        y_diff_previous = previous_state[:, 1]  # 之前每个反射镜的y差
        x_diff_current = current_state[:, 0]  # 每个反射镜的x差
        y_diff_current = current_state[:, 1]  # 每个反射镜的y差

        # # 假设反射镜偏差的重要性系数
        # x_weight = 1.0  # 可以根据需要调整成向量
        # y_weight = 1.0  # 可以根据需要调整

        # reward = -1 * np.sqrt(x_diff_current ** 2 + y_diff_current ** 2).sum()  # 惩罚总距离偏差
        #
        # # 分层奖励：单个反射镜接近目标时给予渐进奖励
        # for i in range(len(current_state)):
        #     dist = np.sqrt(x_diff_current[i] ** 2 + y_diff_current[i] ** 2)
        #     if dist < 50:  # 每面镜子偏差<10像素时奖励
        #         reward += 10 * (50 - dist)  # 距离越小奖励越多
        #
        # if np.all(np.abs(current_state) < 3):
        #     reward += 10000  # 提高终止奖励
        #     self.consecutive_success += 1
        #     if self.consecutive_success >= 3:  # 连续3步稳定在目标内才终止
        #         done = True
        # else:
        #     self.consecutive_success = 0

        # reward = self.calculate_reward1(previous_state, current_state, action)

        # 初始化连续达标计数
        # consecutive_counts = np.zeros(7, dtype=int)
        # mirror_weights = np.array([0.1, 0.4, 0.4, 0.6, 0.8, 1, 1])  # 奖励函数权重
        mirror_weights = np.array([1, 1, 1, 1])  # 奖励函数权重
        single_threshold = np.array([1, 1, 1, 1])  # 每个反射镜到位阈值
        # single_threshold = np.array([10, 10, 10, 10, 5, 1, 1])  # 每个反射镜到位阈值
        # single_threshold = np.array([10, 10, 10, 10, 10, 3, 3])  # 每个反射镜到位阈值
        reward, self.consecutive_counts, done = self.calculate_reward2(current_state, action, previous_state, current_step, self.consecutive_counts,
                                                            mirror_weights, single_threshold)

        # 检查有效区域
        if not self.check_effective_area():
            self.reverse = True
            # 光斑超出有效区域，逐步反向执行最后的动作
            if not self.reverse_last_actions(max_steps=5):
                print("警报：光斑超出有效区域，自动反向调节无效，等待人工调整！")
                # 创建弹窗并等待用户确认
                root = tk.Tk()
                root.withdraw()  # 隐藏主窗口
                messagebox.showwarning(
                    "警报",
                    "光斑超出有效区域，自动反向调节无效！请人工调整后点击确认。"
                )
                root.destroy()
                # 用户点击确认后继续执行（无需退出程序）

                # if process == 'train':
                #     self.save_model(model, interrupt_model_path)  # 实现保存模型的逻辑
                # sys.exit(1)

        return self.get_current_state(), reward, done, self.reverse

    def reverse_last_actions(self, max_steps):
        # 逐步反向执行最后的动作，最多执行max_steps次
        # print(f'上几次的电机动作是{self.last_actions}')
        for i in range(max_steps):
            if self.last_actions:
                # action = self.last_actions.pop()  # 取出最后的动作
                reverse_action = -np.random.uniform(0.4, 0.8) * self.total_action
                print(f"第{i}次反向调整，动作: {reverse_action}")
                self.execute_motor_commands(reverse_action)
                # time.sleep(0.3)  # 等待电机完成调整

                # 在执行每一步后检查有效区域
                if self.check_effective_area():
                    print(f"第{i}次反向调节后，光斑已恢复到有效区域!")
                    return  True # 如果已恢复到有效区域，直接返回
        return False  # 如果在max_steps次反向调节后仍未恢复到有效区域，返回False

    def execute_motor_commands(self, action):
        try:
            hardware_action = action.round()
            # self.total_action += hardware_action
            # 将 action 中每个元素取整，并转换为逗号分隔的字符串
            action_str = ",".join(map(lambda x: str(int(x)), hardware_action))
            # print('当前action_str是：', action_str)
            context = zmq.Context()
            socket = context.socket(zmq.REP)
            socket.bind("tcp://*:5555")
            self.message = []

            while True:
                self.message = socket.recv_string()
                print(f"Received_from_TCP: {self.message}")
                if self.message == "request":
                    # 发送 action_str 并终止循环
                    socket.send_string(action_str)
                    # print(f"动作 '{action_str}' 已成功发送到电机执行。")
                    self.message = []
                    while True:
                        self.message = socket.recv_string()
                        if self.message == "request":
                            str0 = '0,0,0,0,0,0'
                            socket.send_string(str0)
                            # print(f"电机已执行完毕。")
                            # print(f"当前已执行的total_action是：{self.total_action}")
                            break
                    break

        except Exception as e:
            print(f"发送电机执行时发生错误：{e}")
        # try:
        #     if not self.reverse:
        #         hardware_action = action.round()
        #         self.total_action += hardware_action
        #     else:
        #         hardware_action = action.round()
        #         self.total_action += hardware_action
        #     self.laser_simulation_system.drive_mirrors(self.total_action)
        #     print(f"total_action '{self.total_action}'。")
        # except Exception as e:
        #     print(f"发送电机执行时发生错误：{e}")

    def save_model(self, model, interrupt_model_path):
        # 保存模型的状态字典
        torch.save(model.state_dict(), interrupt_model_path)
        print("模型已保存。")  # 这里是示例，您可以调用torch.save等方法保存实际模型
