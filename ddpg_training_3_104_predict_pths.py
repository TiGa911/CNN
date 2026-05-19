import sys
import time
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from LaserAlignment_104 import LaserAlignmentEnv
import matplotlib.pyplot as plt
from tkinter import messagebox
import csv
import glob
from typing import List, Dict, Union
from MotorCalibrationProcessor import MotorCalibrationProcessor

# 定义DDPG的Actor和Critic（保持不变）
class DDPGActor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(DDPGActor, self).__init__()
        self.max_action = max_action
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        # self.fc5 = nn.Linear(256, 256)
        # self.fc6 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        # x = F.relu(self.fc5(x))
        # x = F.relu(self.fc6(x))
        x = self.fc5(x)
        x = self.max_action * torch.tanh(x)
        return x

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
  #正反转系数调整
   def __init__(self):
      # 初始化系数：每个位置有正系数和负系数
      # 格式: {位置索引: {"positive": 正系数, "negative": 负系数}}
      self.coefficients = {
          0: {"positive": 1.0, "negative": 1.0},
          1: {"positive": 1.0, "negative": 1.0},
          2: {"positive": 1.0, "negative": 1.0},
          3: {"positive": 1.0, "negative": 1.0},
          4: {"positive": 1.0, "negative": 1.0},
          5: {"positive": 1.0, "negative": 1.0}
      }
   def set_all_coefficients(self, positive_coeffs: List[float], negative_coeffs: List[float]):
     """一次性设置所有位置的系数"""
     if len(positive_coeffs) != 6 or len(negative_coeffs) != 6:
         raise ValueError("系数列表长度必须为6")

     for i in range(6):
         self.coefficients[i]["positive"] = positive_coeffs[i]
         self.coefficients[i]["negative"] = negative_coeffs[i]

     #print("所有位置的系数已更新")
     #self.print_coefficients()


   def apply_coefficients(self, vector: Union[List[float], np.ndarray]) -> np.ndarray:
     """对向量应用系数"""
     if len(vector) != 6:
        raise ValueError("输入向量长度必须为6")

     vector = np.array(vector)
     result = np.zeros(6)

     for i in range(6):
        value = vector[i]
        if value > 0:
            result[i] = value * self.coefficients[i]["positive"]
        elif value < 0:
            result[i] = value * self.coefficients[i]["negative"]
        else:
            result[i] = 0  # 零值保持不变

     return result

def predict_ddpg(model_path, save_dir, episodes, distribution_plot):
    """运行预测并返回done_num"""
    # 创建保存目录
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    output_dir = save_dir
    os.makedirs(output_dir, exist_ok=True)
    position_base = []
    # 创建处理器实例
    processor = MotorCalibrationProcessor("motor_calibration_results.txt")

    # 环境参数
    # state_dim = 14
    # action_dim = 12
    # max_action = 1000
    state_normalized_scale = 1000

    # 初始化环境和模型
    distances = np.array([928, 1237, 1986])
    # position_base = np.array([[0, 0], [0, 0], [0, 0], [0, 0]])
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

    plt_eval_total_reward = []
    plt_eval_total_steps = []
    plt_eval_last_reward = []
    plt_eval_average_reward = []

    # env_evaluate = LaserAlignmentEnv(distances, position_base, state_normalized_scale)
    ddpg_actor = load_ddpg_model(model_path)
    done_num = 0
    distribution = []

    for i in range(episodes):
        print("--------------------------------------------------")
        print(f"第{i + 1}次评估")
        env_evaluate = LaserAlignmentEnv(distances, position_base, state_normalized_scale)
        # 初始化时，随机一组电机行程，从而随机每面反射镜上光斑位置
        eval_state = env_evaluate.reset()

        #初始化时，每面镜子上光斑位置随机
        # min_values = -1000
        # max_values = 1000
        # eval_state = np.zeros((4, 2))
        # for j in range(3):
        #     for k in range(2):
        #         eval_state[j+1, k] = np.random.uniform(min_values, max_values)

        print(f"本次评估的初始状态是：{eval_state}")
        distribution.append(eval_state)
        eval_total_reward = 0
        eval_reward = 0
        eval_done = False
        eval_step = 0
        ddpg_interrupt_model = r"./"

       #每次清空txt
        with open('D:/deployment104_RL_3/output/array_log.txt', 'w') as f:
            pass

        while not eval_done:
            eval_step += 1
            print(f"本次评估的当前状态是：{eval_state}")

            eval_state = eval_state / state_normalized_scale

            eval_state_tensor = torch.FloatTensor(eval_state).unsqueeze(0)

            with torch.no_grad():
                action = ddpg_actor(eval_state_tensor.flatten()).numpy().flatten()

                # 创建权重向量
                weights = np.array([0.02, 0.02, 0.03, 0.03, 0.04, 0.04])
                # 计算加权后的new_action
                spot_movement = action * weights
                # 打印标定数据摘要
                new_action = processor.calculate_inverse_action(spot_movement)
                # 使用向量化操作确保符号一致性
                sign_mask = np.sign(action) != np.sign(new_action)
                new_action[sign_mask] = np.abs(new_action[sign_mask]) * np.sign(action[sign_mask])
                # new_action = action
                # processor = VectorCoefficientProcessor()
                # positive_coeffs = [0.74, 2, 0.81, 1.5, 2, 2.8]
                # negative_coeffs = [1.5, 2, 0.83, 1.7, 3, 4]
                # processor.set_all_coefficients(positive_coeffs, negative_coeffs)
                # 处理另一个向量
                # action = processor.apply_coefficients(action)
                #action = action*[2.6,5.8,1.3,1.9,3.4,4.3]*1
                print("***************")
                print(f"action:{action}")
                # print(f"spot_movement: {spot_movement}")
                print(f"new_action: {new_action}")
            if not np.any(np.isnan(new_action)):
                current_step = eval_step
                eval_state_, eval_reward, eval_done, _ = env_evaluate.step(
                    eval_state, new_action, current_step, ddpg_actor, ddpg_interrupt_model, process='eval'
                )

                if eval_done:
                    done_num += 1
                    print("done & states")
                    print(eval_state_)

                if not _ and not np.isnan(eval_reward):
                    eval_total_reward += eval_reward

                eval_state = eval_state_

                # 输出文本
                with open('D:/deployment104_RL_3/output/array_log.txt', 'ab') as f:
                    np.savetxt(f,
                               eval_state.reshape(1, -1),  # 将一维数组转换为二维的一行
                               fmt='%.2f',
                               delimiter=' ')

            if eval_step >= 100:
                eval_done = True

        # 收集指标数据
        plt_eval_total_reward.append(eval_total_reward)
        plt_eval_total_steps.append(eval_step)
        plt_eval_last_reward.append(eval_reward)
        plt_eval_average_reward.append(eval_total_reward / eval_step if eval_step != 0 else 0)

    total_steps = np.array(plt_eval_total_steps).sum()
    print(f"平均完成所需步数是{np.round(total_steps/len(plt_eval_total_steps), 2)}")
    # 保存评估图表
    fig_eval, axs_eval = plt.subplots(2, 2, figsize=(15, 10))
    axs_eval[0, 0].plot(range(len(plt_eval_total_reward)), plt_eval_total_reward, color='darkblue', linestyle='--')
    axs_eval[0, 0].set_title('Evaluation Total Reward per Episode')
    axs_eval[0, 1].scatter(range(len(plt_eval_total_steps)), plt_eval_total_steps, color='darkgreen', marker='o')
    axs_eval[0, 1].set_title('Evaluation Total Steps per Episode')
    axs_eval[1, 0].scatter(range(len(plt_eval_last_reward)), plt_eval_last_reward, color='crimson', linewidth=2)
    axs_eval[1, 0].set_title('Evaluation Last Reward per Episode')
    axs_eval[1, 1].scatter(range(len(plt_eval_average_reward)), plt_eval_average_reward, color='darkviolet',
                           linestyle='-.')
    axs_eval[1, 1].set_title('Evaluation Average Reward per Episode')

    plt.tight_layout(pad=3.0)
    pic_name = 'evaluation_metrics_' + model_name + '.png'
    plt.savefig(os.path.join(output_dir, pic_name))
    plt.close()

    if distribution_plot:
        print(f"distribution_plot is {distribution_plot}")
        distribution = np.array(distribution)
        print(distribution.shape)
        fig_eval, axs_eval = plt.subplots(1, 3, figsize=(15, 5))
        args = [-1200, 1200, -1200, 1200]
        axs_eval[0].scatter(distribution[:, 1, 0], distribution[:, 1, 1], color='red', marker='+')
        axs_eval[0].axis(args)
        axs_eval[0].set_title("M2 initialization")  # 索引1对应M2

        axs_eval[1].scatter(distribution[:, 2, 0], distribution[:, 2, 1], color='red', marker='+')
        axs_eval[1].axis(args)
        axs_eval[1].set_title("M3 initialization")  # 索引2对应M3

        axs_eval[2].scatter(distribution[:, 3, 0], distribution[:, 3, 1], color='red', marker='+')
        axs_eval[2].axis(args)
        axs_eval[2].set_title("M4 initialization")  # 索引3对应M4

        plt.tight_layout(pad=3.0)
        pic_name = 'mirrors_initialization' + model_name + '.png'
        plt.savefig(os.path.join(output_dir, pic_name))
        plt.close()

    return done_num

def main(model_dir, episodes):
    # 配置路径
    save_root = os.path.join(model_dir, "predict_pths_results")
    log_path = os.path.join(save_root, "prediction_log.csv")  # 日志文件路径

    # 获取所有pth文件
    model_paths = glob.glob(os.path.join(model_dir, "*.pth"))
    print(model_paths)
    if len(model_paths) == 1:
        distribution_plot = True
    else:
        distribution_plot = False
    # 准备日志文件
    os.makedirs(save_root, exist_ok=True)
    with open(log_path, 'w', newline='') as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["Model Name", "Done Num", "Timestamp"])

        for model_path in model_paths:
            try:
                start_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                model_name = os.path.basename(model_path)
                print("========================================================")
                print(f"\n{'=' * 56}")
                print(f"Processing model: {model_name}")

                # 运行预测
                done_num = predict_ddpg(model_path, save_root, episodes, distribution_plot)

                # 记录日志
                writer.writerow([model_name, done_num, start_time])
                print(f"Completed. Done num: {done_num}")

            except Exception as e:
                print(f"Error processing {model_path}: {str(e)}")
                writer.writerow([model_name, "ERROR", start_time])

if __name__ == "__main__":

    model_dir = "./models"  # 模型存放目录
    episodes = 1

    # model_dir = "./run143/10000test"  # 模型存放目录
    # episodes = 10000

    main(model_dir, episodes)
    print("All predictions completed.")