import numpy as np
import time
import re
import zmq
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import os
from datetime import datetime


class MotorCalibrator:
    def __init__(self):
        self.total_action = np.zeros(6)
        self.calibration_results = {}
        self.calibration_coefficients = {}  # 存储完整的拟合系数（斜率和截距）
        self.figures = []  # 存储图形对象
        self.data_log_file = None  # 数据记录文件

    def execute_motor_commands(self, action):
        """执行电机运动命令"""
        try:
            hardware_action = action.round()
            self.total_action += hardware_action
            action_str = ",".join(map(lambda x: str(int(x)), hardware_action))
            print(f'当前action_str是：{action_str}')

            context = zmq.Context()
            socket = context.socket(zmq.REP)
            socket.bind("tcp://*:5555")
            self.message = []

            while True:
                self.message = socket.recv_string()
                print(f"Received_from_TCP: {self.message}")
                if self.message == "request":
                    socket.send_string(action_str)
                    print(f"动作 '{action_str}' 已成功发送到电机执行。")
                    self.message = []
                    while True:
                        self.message = socket.recv_string()
                        if self.message == "request":
                            str0 = '0,0,0,0,0,0'
                            socket.send_string(str0)
                            print(f"电机已执行完毕。")
                            print(f"当前已执行的total_action是：{self.total_action}")
                            break
                    break

        except Exception as e:
            print(f"发送电机执行时发生错误：{e}")

    def read_spot_location(self, file_path: str = "./env/spot_location_rt.txt") -> Dict[
        str, Tuple[Optional[float], Optional[float]]]:
        """读取光斑位置文件"""
        try:
            with open(file_path, 'r') as f:
                content = f.read()

            spots = {}
            # 使用正则表达式匹配M1, M2, M3, M4的坐标
            pattern = r'M(\d+):\s*\(([^,]+),\s*([^)]+)\)'
            matches = re.findall(pattern, content)

            for match in matches:
                mirror_num = f"M{match[0]}"
                x_str = match[1].strip()
                y_str = match[2].strip()

                # 处理None值
                x = float(x_str) if x_str != 'None' else None
                y = float(y_str) if y_str != 'None' else None

                spots[mirror_num] = (x, y)

            # 确保所有镜子都有记录
            for i in range(1, 5):
                mirror_name = f"M{i}"
                if mirror_name not in spots:
                    spots[mirror_name] = (None, None)

            return spots

        except Exception as e:
            print(f"读取光斑位置文件时发生错误：{e}")
            return {"M1": (None, None), "M2": (None, None), "M3": (None, None), "M4": (None, None)}

    def get_affected_mirrors(self, motor_index: int) -> List[str]:
        """根据电机索引获取受影响的镜子列表"""
        if motor_index in [0, 1]:  # 控制M1，影响M2,M3,M4
            return ["M2", "M3", "M4"]
        elif motor_index in [2, 3]:  # 控制M2，影响M3,M4
            return ["M3", "M4"]
        elif motor_index in [4, 5]:  # 控制M3，影响M4
            return ["M4"]
        else:
            return []

    def initialize_data_log(self, motor_index: int):
        """初始化数据记录文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"motor_{motor_index}_calibration_data_{timestamp}.txt"

        mirrors_to_log = self.get_affected_mirrors(motor_index)

        # 写入文件头
        with open(filename, 'w') as f:
            f.write(f"Motor {motor_index} Calibration Data\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write("MotorPosition,Timestamp")
            for mirror in mirrors_to_log:
                f.write(f",{mirror}_X,{mirror}_Y")
            f.write("\n")

        self.data_log_file = filename
        print(f"数据记录文件已创建: {filename}")
        return mirrors_to_log

    def log_spot_data(self, motor_index: int, motor_position: int, spots: Dict, mirrors_to_log: List[str]):
        """记录光斑位置数据到文件"""
        if not self.data_log_file:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.data_log_file, 'a') as f:
            f.write(f"{motor_position},{timestamp}")
            for mirror in mirrors_to_log:
                if mirror in spots:
                    x, y = spots[mirror]
                    x_str = str(x) if x is not None else "None"
                    y_str = str(y) if y is not None else "None"
                    f.write(f",{x_str},{y_str}")
                else:
                    f.write(",None,None")
            f.write("\n")

    def move_to_position_and_measure_all_mirrors(self, motor_index: int, position: int, mirrors_to_log: List[str]) -> \
    Dict[str, Tuple[Optional[float], Optional[float]]]:
        """移动指定电机到指定位置并测量所有受影响镜子的光斑位置"""
        # 创建动作向量
        action = np.zeros(6)
        action[motor_index] = position

        print(f"移动电机 {motor_index} 继续移动步数： {position}")
        self.execute_motor_commands(action)

        # 等待系统稳定
        time.sleep(1.5)

        # 读取所有光斑位置
        spots = self.read_spot_location()

        # 记录所有需要的光斑位置
        self.log_spot_data(motor_index, position, spots, mirrors_to_log)

        # 返回所有受影响镜子的位置
        result = {}
        for mirror in mirrors_to_log:
            if mirror in spots:
                x, y = spots[mirror]
                result[mirror] = (x, y)
                print(f"{mirror} 光斑位置: ({x}, {y})")
            else:
                result[mirror] = (None, None)
                print(f"警告：无法读取 {mirror} 的光斑位置")

        return result

    def calibrate_single_motor(self, motor_index: int) -> Dict[
        str, Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]]:
        """标定单个电机，为每个受影响的镜子分别计算正转和反转的灵敏度系数"""
        print(f"\n开始标定电机 {motor_index}")

        # 获取受影响的镜子列表
        mirrors_to_calibrate = self.get_affected_mirrors(motor_index)
        print(f"电机 {motor_index} 影响的镜子: {mirrors_to_calibrate}")

        # 初始化数据记录
        self.initialize_data_log(motor_index)

        # 正转序列：0 → 1000 → 1000
        forward_positions = [0, 100, 500, 1000, 1000, 1000, 2000]
        # 反转序列：0 → -1000 → -1000
        reverse_positions = [0, -100, -500, -1000, -1000, -1000, -2000]

        # 为每个镜子存储参考位置
        reference_positions = {}

        # 记录初始位置
        initial_spots = self.move_to_position_and_measure_all_mirrors(motor_index, 0, mirrors_to_calibrate)
        for mirror in mirrors_to_calibrate:
            if mirror in initial_spots and initial_spots[mirror][0] is not None and initial_spots[mirror][
                1] is not None:
                reference_positions[mirror] = initial_spots[mirror]
            else:
                print(f"警告：无法读取 {mirror} 的初始光斑位置，跳过该镜子的标定")
                mirrors_to_calibrate.remove(mirror)

        if not mirrors_to_calibrate:
            print(f"警告：无法读取任何镜子的初始光斑位置，跳过电机 {motor_index} 的标定")
            return {}

        # 为每个镜子存储正转和反转的测量数据
        mirror_measurements = {mirror: {'forward': [], 'reverse': []} for mirror in mirrors_to_calibrate}

        print("=== 正转标定 ===")
        # 正转测量
        current_reference = reference_positions.copy()
        for pos in forward_positions:
            spots = self.move_to_position_and_measure_all_mirrors(motor_index, pos, mirrors_to_calibrate)

            for mirror in mirrors_to_calibrate:
                if mirror in spots and spots[mirror][0] is not None and spots[mirror][1] is not None:
                    x, y = spots[mirror]
                    ref_x, ref_y = current_reference[mirror]

                    delta_x = x - ref_x
                    delta_y = y - ref_y
                    mirror_measurements[mirror]['forward'].append((pos, delta_x, delta_y))
                    print(f"{mirror} 正转位置 {pos}: Δx={delta_x:.4f}, Δy={delta_y:.4f}")

                    # 更新参考位置
                    current_reference[mirror] = (x, y)

            time.sleep(1)

        print("=== 反转标定 ===")
        # 反转测量
        for pos in reverse_positions:
            spots = self.move_to_position_and_measure_all_mirrors(motor_index, pos, mirrors_to_calibrate)

            for mirror in mirrors_to_calibrate:
                if mirror in spots and spots[mirror][0] is not None and spots[mirror][1] is not None:
                    x, y = spots[mirror]
                    ref_x, ref_y = current_reference[mirror]

                    delta_x = x - ref_x
                    delta_y = y - ref_y
                    mirror_measurements[mirror]['reverse'].append((pos, delta_x, delta_y))
                    print(f"{mirror} 反转位置 {pos}: Δx={delta_x:.4f}, Δy={delta_y:.4f}")

                    # 更新参考位置
                    current_reference[mirror] = (x, y)

            time.sleep(1)

        # 为每个镜子计算灵敏度系数
        mirror_results = {}
        for mirror in mirrors_to_calibrate:
            print(f"\n计算 {mirror} 的标定参数...")

            # 分别计算正转和反转的灵敏度系数
            forward_sensitivity, forward_plot_data = self.calculate_sensitivity_coefficient(
                mirror_measurements[mirror]['forward'], "forward", motor_index, mirror)

            reverse_sensitivity, reverse_plot_data = self.calculate_sensitivity_coefficient(
                mirror_measurements[mirror]['reverse'], "reverse", motor_index, mirror)

            if forward_sensitivity is not None and reverse_sensitivity is not None:
                # 存储完整的拟合系数
                if motor_index not in self.calibration_coefficients:
                    self.calibration_coefficients[motor_index] = {}

                self.calibration_coefficients[motor_index][mirror] = {
                    'forward': forward_plot_data,
                    'reverse': reverse_plot_data
                }

                forward_sens_x, forward_sens_y = forward_sensitivity
                reverse_sens_x, reverse_sens_y = reverse_sensitivity

                print(f"{mirror} 标定结果:")
                print(f"  正转灵敏度系数 - X方向: {forward_sens_x:.6f}, Y方向: {forward_sens_y:.6f}")
                print(f"  反转灵敏度系数 - X方向: {reverse_sens_x:.6f}, Y方向: {reverse_sens_y:.6f}")

                # 存储结果
                mirror_results[mirror] = ((forward_sens_x, forward_sens_y), (reverse_sens_x, reverse_sens_y))
            else:
                print(f"警告：{mirror} 标定失败，无法计算灵敏度系数")
                mirror_results[mirror] = (None, None)

        # 绘制标定结果图（为每个镜子绘制）
        self.plot_calibration_results(motor_index, mirror_results, mirrors_to_calibrate)

        return mirror_results

    def calculate_sensitivity_coefficient(self, measurements: List[Tuple[int, float, float]], direction: str,
                                          motor_index: int, mirror: str) -> Tuple[Optional[Tuple[float, float]], Dict]:
        """计算灵敏度系数（像素/步长）并返回绘图数据"""
        if len(measurements) < 2:
            return None, {}

        positions = []
        delta_x_list = []
        delta_y_list = []

        for pos, delta_x, delta_y in measurements:
            if pos != 0:  # 跳过0位置，避免除以0
                positions.append(pos)
                delta_x_list.append(delta_x)
                delta_y_list.append(delta_y)

        if len(positions) < 2:
            return None, {}

        # 使用线性回归计算灵敏度系数
        try:
            # 将列表转换为NumPy数组以便进行向量运算
            pos_array = np.array(positions)
            new_vector = np.cumsum(pos_array)
            delta_x_array = np.array(delta_x_list)
            new_delta_x_vector = np.cumsum(delta_x_array)  # 累积X方向变化
            delta_y_array = np.array(delta_y_list)
            new_delta_y_vector = np.cumsum(delta_y_array)  # 累积Y方向变化

            # 灵敏度系数 = 位置变化量 / 电机步数
            sens_x_coeff = np.polyfit(new_vector, new_delta_x_vector, 1)
            sens_y_coeff = np.polyfit(new_vector, new_delta_y_vector, 1)

            sens_x = sens_x_coeff[0]  # 线性拟合的斜率
            sens_y = sens_y_coeff[0]  # 线性拟合的斜率

            # 准备绘图数据 - 包含累积变化量
            plot_data = {
                'new_vector': new_vector,
                'new_delta_x_vector': new_delta_x_vector,  # 累积X变化
                'new_delta_y_vector': new_delta_y_vector,  # 累积Y变化
                'sens_x_coeff': sens_x_coeff,
                'sens_y_coeff': sens_y_coeff,
                'direction': direction,
                'motor_index': motor_index,
                'mirror': mirror
            }

            return (sens_x, sens_y), plot_data
        except Exception as e:
            print(f"计算灵敏度系数时发生错误：{e}")
            return None, {}

    def plot_calibration_results(self, motor_index: int, mirror_results: Dict, mirrors_to_plot: List[str]):
        """绘制标定结果图：为每个镜子分别绘制X和Y方向的标定结果"""
        if not mirror_results:
            return

        # 为每个镜子创建图形
        for mirror in mirrors_to_plot:
            if mirror not in mirror_results or mirror_results[mirror] == (None, None):
                continue

            if motor_index not in self.calibration_coefficients or mirror not in self.calibration_coefficients[
                motor_index]:
                continue

            forward_data = self.calibration_coefficients[motor_index][mirror]['forward']
            reverse_data = self.calibration_coefficients[motor_index][mirror]['reverse']

            # 创建图形
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            fig.suptitle(f'Motor {motor_index} Calibration Results (Affects {mirror})', fontsize=16, fontweight='bold')

            # X方向标定结果
            self._plot_single_direction(ax1, forward_data, reverse_data, 'X', motor_index, mirror)

            # Y方向标定结果
            self._plot_single_direction(ax2, forward_data, reverse_data, 'Y', motor_index, mirror)

            plt.tight_layout()

            # 保存图形
            filename = f"motor_{motor_index}_{mirror}_calibration_plot.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"标定图已保存为: {filename}")

            # 存储图形对象
            self.figures.append(fig)

            plt.show()

    def _plot_single_direction(self, ax, forward_data: Dict, reverse_data: Dict, direction: str, motor_index: int,
                               mirror: str):
        """绘制单个方向的标定结果（正反向数据在同一子图）"""
        if direction == 'X':
            # 使用累积X方向变化量
            forward_delta = forward_data['new_delta_x_vector']
            reverse_delta = reverse_data['new_delta_x_vector']
            forward_coeff = forward_data['sens_x_coeff']
            reverse_coeff = reverse_data['sens_x_coeff']
            ylabel = 'Cumulative ΔX (pixels)'
        else:
            # 使用累积Y方向变化量
            forward_delta = forward_data['new_delta_y_vector']
            reverse_delta = reverse_data['new_delta_y_vector']
            forward_coeff = forward_data['sens_y_coeff']
            reverse_coeff = reverse_data['sens_y_coeff']
            ylabel = 'Cumulative ΔY (pixels)'

        # 获取电机累积步数
        forward_steps = forward_data['new_vector']
        reverse_steps = reverse_data['new_vector']

        # 绘制数据点
        ax.scatter(forward_steps, forward_delta, color='blue', s=50, alpha=0.7, label='Forward data')
        ax.scatter(reverse_steps, reverse_delta, color='red', s=50, alpha=0.7, label='Reverse data')

        # 绘制拟合直线
        forward_fit_x = np.linspace(min(forward_steps), max(forward_steps), 100)
        forward_fit_y = np.polyval(forward_coeff, forward_fit_x)

        reverse_fit_x = np.linspace(min(reverse_steps), max(reverse_steps), 100)
        reverse_fit_y = np.polyval(reverse_coeff, reverse_fit_x)

        # 生成拟合直线表达式
        forward_eq = f'y = {forward_coeff[0]:.6f}x + {forward_coeff[1]:.6f}'
        reverse_eq = f'y = {reverse_coeff[0]:.6f}x + {reverse_coeff[1]:.6f}'

        ax.plot(forward_fit_x, forward_fit_y, 'b-', linewidth=2, label=f'Forward fit')
        ax.plot(reverse_fit_x, reverse_fit_y, 'r-', linewidth=2, label=f'Reverse fit')

        ax.set_xlabel('Cumulative Motor Steps (new_vector)')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{direction}-Direction Calibration for {mirror}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加文本框显示拟合直线表达式
        textstr = f'Forward: {forward_eq}\nReverse: {reverse_eq}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

    def calibrate_all_motors(self) -> Dict[int, Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]]]:
        """标定所有电机"""
        print("开始标定所有电机...")

        # 首先将所有电机归零
        print("将所有电机归零...")
        self.execute_motor_commands(np.zeros(6))
        time.sleep(0.5)

        calibration_results = {}

        for motor_index in range(6):
            mirror_results = self.calibrate_single_motor(motor_index)
            if mirror_results:
                calibration_results[motor_index] = mirror_results

            # 标定完成后归零
            self.execute_motor_commands(np.zeros(6))
            time.sleep(0.5)

        # 保存标定结果
        self.calibration_results = calibration_results
        self.save_calibration_results()

        return calibration_results

    def save_calibration_results(self, filename: str = "motor_calibration_results.txt"):
        """保存标定结果到文件，格式为：电机索引,镜子,x正转k,x正转b,x反转k,x反转b,y正转k,y正转b,y反转k,y反转b"""
        try:
            with open(filename, 'w') as f:
                f.write("电机标定结果（正转和反转灵敏度系数k和截距b）\n")
                f.write("=" * 150 + "\n")
                f.write("电机索引,镜子,x正转k,x正转b,x反转k,x反转b,y正转k,y正转b,y反转k,y反转b\n")
                f.write("-" * 150 + "\n")

                for motor_index, mirror_results in self.calibration_results.items():
                    for mirror, (forward_sens, reverse_sens) in mirror_results.items():
                        if forward_sens is None or reverse_sens is None:
                            continue

                        # 获取存储的完整拟合系数
                        if (motor_index not in self.calibration_coefficients or
                                mirror not in self.calibration_coefficients[motor_index]):
                            continue

                        forward_data = self.calibration_coefficients[motor_index][mirror]['forward']
                        reverse_data = self.calibration_coefficients[motor_index][mirror]['reverse']

                        # 从拟合系数中获取斜率和截距
                        x_forward_k = forward_data['sens_x_coeff'][0]
                        x_forward_b = forward_data['sens_x_coeff'][1]
                        x_reverse_k = reverse_data['sens_x_coeff'][0]
                        x_reverse_b = reverse_data['sens_x_coeff'][1]

                        y_forward_k = forward_data['sens_y_coeff'][0]
                        y_forward_b = forward_data['sens_y_coeff'][1]
                        y_reverse_k = reverse_data['sens_y_coeff'][0]
                        y_reverse_b = reverse_data['sens_y_coeff'][1]

                        f.write(f"{motor_index},{mirror},")
                        f.write(f"{x_forward_k:.8f},{x_forward_b:.8f},")
                        f.write(f"{x_reverse_k:.8f},{x_reverse_b:.8f},")
                        f.write(f"{y_forward_k:.8f},{y_forward_b:.8f},")
                        f.write(f"{y_reverse_k:.8f},{y_reverse_b:.8f}\n")

                f.write("=" * 150 + "\n")
                f.write(f"标定时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("注：k为灵敏度系数（像素/步长），b为截距\n")
                f.write("注：方程形式为 y = kx + b，其中y表示累积光斑位置变化（像素），x表示累积电机步数\n")

            print(f"标定结果已保存到 {filename}")

        except Exception as e:
            print(f"保存标定结果时发生错误：{e}")

    def save_calibration_parameters(self, filename: str = "motor_calibration_parameters.txt"):
        """单独保存参数形式的结果，便于后续使用"""
        try:
            with open(filename, 'w') as f:
                f.write("电机标定参数结果\n")
                f.write("=" * 100 + "\n")
                f.write("每个电机的标定参数如下（格式：k为斜率，b为截距）：\n\n")

                f.write("格式说明：\n")
                f.write(
                    "电机索引,镜子,x_forward_k,x_forward_b,x_reverse_k,x_reverse_b,y_forward_k,y_forward_b,y_reverse_k,y_reverse_b\n\n")

                for motor_index, mirror_results in self.calibration_results.items():
                    for mirror, (forward_sens, reverse_sens) in mirror_results.items():
                        if forward_sens is None or reverse_sens is None:
                            continue

                        # 获取存储的完整拟合系数
                        if (motor_index not in self.calibration_coefficients or
                                mirror not in self.calibration_coefficients[motor_index]):
                            continue

                        forward_data = self.calibration_coefficients[motor_index][mirror]['forward']
                        reverse_data = self.calibration_coefficients[motor_index][mirror]['reverse']

                        # 从拟合系数中获取斜率和截距
                        x_forward_k = forward_data['sens_x_coeff'][0]
                        x_forward_b = forward_data['sens_x_coeff'][1]
                        x_reverse_k = reverse_data['sens_x_coeff'][0]
                        x_reverse_b = reverse_data['sens_x_coeff'][1]

                        y_forward_k = forward_data['sens_y_coeff'][0]
                        y_forward_b = forward_data['sens_y_coeff'][1]
                        y_reverse_k = reverse_data['sens_y_coeff'][0]
                        y_reverse_b = reverse_data['sens_y_coeff'][1]

                        f.write(f"电机 {motor_index} (影响 {mirror}):\n")
                        f.write(f"{motor_index},{mirror},")
                        f.write(f"{x_forward_k:.8f},{x_forward_b:.8f},")
                        f.write(f"{x_reverse_k:.8f},{x_reverse_b:.8f},")
                        f.write(f"{y_forward_k:.8f},{y_forward_b:.8f},")
                        f.write(f"{y_reverse_k:.8f},{y_reverse_b:.8f}\n")
                        f.write("-" * 80 + "\n")

                f.write(f"\n标定时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

            print(f"标定参数已保存到 {filename}")

        except Exception as e:
            print(f"保存标定参数时发生错误：{e}")

    def print_calibration_summary(self):
        """打印标定结果摘要"""
        if not self.calibration_results:
            print("没有可用的标定结果")
            return

        print("\n" + "=" * 150)
        print("电机标定结果摘要（正转和反转灵敏度系数k和截距b）")
        print("=" * 150)
        print("电机索引\t镜子\tx正转k\t\tx正转b\t\tx反转k\t\tx反转b\t\ty正转k\t\ty正转b\t\ty反转k\t\ty反转b")
        print("-" * 150)

        for motor_index, mirror_results in self.calibration_results.items():
            for mirror, (forward_sens, reverse_sens) in mirror_results.items():
                if forward_sens is None or reverse_sens is None:
                    continue

                # 获取存储的完整拟合系数
                if (motor_index not in self.calibration_coefficients or
                        mirror not in self.calibration_coefficients[motor_index]):
                    continue

                forward_data = self.calibration_coefficients[motor_index][mirror]['forward']
                reverse_data = self.calibration_coefficients[motor_index][mirror]['reverse']

                # 从拟合系数中获取斜率和截距
                x_forward_k = forward_data['sens_x_coeff'][0]
                x_forward_b = forward_data['sens_x_coeff'][1]
                x_reverse_k = reverse_data['sens_x_coeff'][0]
                x_reverse_b = reverse_data['sens_x_coeff'][1]

                y_forward_k = forward_data['sens_y_coeff'][0]
                y_forward_b = forward_data['sens_y_coeff'][1]
                y_reverse_k = reverse_data['sens_y_coeff'][0]
                y_reverse_b = reverse_data['sens_y_coeff'][1]

                print(f"{motor_index}\t{mirror}\t", end="")
                print(f"{x_forward_k:.8f}\t{x_forward_b:.8f}\t", end="")
                print(f"{x_reverse_k:.8f}\t{x_reverse_b:.8f}\t", end="")
                print(f"{y_forward_k:.8f}\t{y_forward_b:.8f}\t", end="")
                print(f"{y_reverse_k:.8f}\t{y_reverse_b:.8f}")

        print("=" * 150)
        print("注：k为灵敏度系数（像素/步长），b为截距，方程形式为 y = kx + b")

    def close_all_figures(self):
        """关闭所有图形"""
        for fig in self.figures:
            plt.close(fig)
        self.figures = []


# 使用示例
if __name__ == "__main__":
    calibrator = MotorCalibrator()

    try:
        # 执行标定
        results = calibrator.calibrate_all_motors()

        # 打印结果摘要
        calibrator.print_calibration_summary()

        # 保存参数形式的结果
        calibrator.save_calibration_parameters()

    except Exception as e:
        print(f"标定过程中发生错误：{e}")
    finally:
        # 程序结束时关闭所有图形
        calibrator.close_all_figures()