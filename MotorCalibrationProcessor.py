import numpy as np
import re


class MotorCalibrationProcessor:
    def __init__(self, calibration_file_path):
        self.calibration_file_path = calibration_file_path
        self.calibration_data = {}
        self.load_calibration_data()

    def load_calibration_data(self):
        """读取标定结果文件"""
        try:
            with open(self.calibration_file_path, 'r') as f:
                lines = f.readlines()

            # 跳过文件头，找到数据行
            data_started = False
            for line in lines:
                if line.startswith("电机索引"):
                    data_started = True
                    continue
                if line.startswith("=") or line.startswith("注：") or not line.strip():
                    continue
                if data_started and not line.startswith("-"):
                    # 解析数据行
                    parts = re.split(r'\s+', line.strip())
                    if len(parts) >= 9:
                        motor_index = int(parts[0])
                        self.calibration_data[motor_index] = {
                            'x_forward_k': float(parts[2]),
                            'x_forward_b': float(parts[3]),
                            'x_reverse_k': float(parts[4]),
                            'x_reverse_b': float(parts[5]),
                            'y_forward_k': float(parts[6]),
                            'y_forward_b': float(parts[7]),
                            'y_reverse_k': float(parts[8]),
                            'y_reverse_b': float(parts[9]) if len(parts) > 9 else 0.0
                        }

            print("标定数据加载成功!")
            # print(f"加载了 {len(self.calibration_data)} 个电机的标定数据")

        except Exception as e:
            print(f"读取标定文件时发生错误：{e}")

    def calculate_inverse_action(self, action):
        """
        根据action向量计算反向的action向量
        将action的每个元素作为y值，计算相应的x值

        参数:
        action: 1x6向量，包含0-5号电机的期望光斑位置变化

        返回:
        new_action: 1x6向量，包含每个电机需要实现的旋转量
        """
        if len(action) != 6:
            raise ValueError("action向量必须是1x6的向量")

        new_action = np.zeros(6)

        for i in range(6):
            # 获取当前电机的期望光斑位置变化
            delta_spot = action[i]

            # 如果期望变化为0，直接赋值为0，不进行计算
            if delta_spot == 0:
                new_action[i] = 0
                # print(f"电机 {i}: 期望变化=0, 新action值=0 (跳过计算)")
                continue

            if i not in self.calibration_data:
                print(f"警告：电机 {i} 的标定数据不存在")
                continue

            # 根据电机索引和期望变化符号选择参数
            if i % 2 == 0:  # 偶数索引电机 (0, 2, 4) - 使用x方向参数
                if delta_spot > 0:
                    k = self.calibration_data[i]['x_forward_k']
                    b = self.calibration_data[i]['x_forward_b']
                else:
                    k = self.calibration_data[i]['x_reverse_k']
                    b = self.calibration_data[i]['x_reverse_b']
            else:  # 奇数索引电机 (1, 3, 5) - 使用y方向参数
                if delta_spot > 0:
                    k = self.calibration_data[i]['y_forward_k']
                    b = self.calibration_data[i]['y_forward_b']
                else:
                    k = self.calibration_data[i]['y_reverse_k']
                    b = self.calibration_data[i]['y_reverse_b']

            # 检查斜率k是否为0，避免除以0的错误
            if abs(k) < 1e-10:
                print(f"警告：电机 {i} 的斜率k接近0，无法计算反向值")
                new_action[i] = 0
                continue

            # 反向计算：x = (y - b) / k
            new_action[i] = round((delta_spot - b) / k, 2)

            # print(f"电机 {i}: 期望变化={delta_spot}, 使用k={k:.6f}, b={b:.6f}, 新action值={new_action[i]:.6f}")

        return new_action

    def calculate_total_displacement(self, action):
        """
        计算总的光斑位置变化，将x和y方向的变化分别汇总

        参数:
        action: 1x6向量，包含0-5号电机的期望光斑位置变化

        返回:
        total_x: 所有偶数电机产生的x方向总变化
        total_y: 所有奇数电机产生的y方向总变化
        """
        # 这里我们直接使用输入的action，因为它已经是期望的光斑位置变化
        # 汇总x方向变化 (偶数电机)
        total_x = 0
        for i in range(0, 6, 2):  # 0, 2, 4
            total_x += action[i]

        # 汇总y方向变化 (奇数电机)
        total_y = 0
        for i in range(1, 6, 2):  # 1, 3, 5
            total_y += action[i]

        return total_x, total_y

    def print_calibration_summary(self):
        """打印标定数据摘要"""
        print("\n标定数据摘要:")
        print("电机索引\t参数类型\t正转k\t\t正转b\t\t反转k\t\t反转b")
        print("-" * 80)

        for i in range(6):
            if i in self.calibration_data:
                if i % 2 == 0:  # 偶数电机
                    print(f"{i}\tX方向\t", end="")
                    print(
                        f"{self.calibration_data[i]['x_forward_k']:.6f}\t{self.calibration_data[i]['x_forward_b']:.6f}\t",
                        end="")
                    print(
                        f"{self.calibration_data[i]['x_reverse_k']:.6f}\t{self.calibration_data[i]['x_reverse_b']:.6f}")
                else:  # 奇数电机
                    print(f"{i}\tY方向\t", end="")
                    print(
                        f"{self.calibration_data[i]['y_forward_k']:.6f}\t{self.calibration_data[i]['y_forward_b']:.6f}\t",
                        end="")
                    print(
                        f"{self.calibration_data[i]['y_reverse_k']:.6f}\t{self.calibration_data[i]['y_reverse_b']:.6f}")


# 使用示例
if __name__ == "__main__":
    # 创建处理器实例
    processor = MotorCalibrationProcessor("motor_calibration_results.txt")

    # 打印标定数据摘要
    processor.print_calibration_summary()

    # 示例1: 测试包含0元素的action
    print("\n示例1: 测试包含0元素的action")
    action1 = np.array([0, 0, 0, 0, -3, 0])  # 只期望电机5产生10个像素的变化
    new_action1 = processor.calculate_inverse_action(action1)
    print(f"期望光斑变化: {action1}")
    print(f"计算后的电机旋转量: {new_action1}")
    #
    # # 示例2: 测试正负混合的action
    # print("\n示例2: 测试正负混合的action")
    # action2 = np.array([5, -3, 0, 2, -1, 0])  # 混合正负期望变化
    # new_action2 = processor.calculate_inverse_action(action2)
    # print(f"期望光斑变化: {action2}")
    # print(f"计算后的电机旋转量: {new_action2}")
    #
    # # 示例3: 计算总位移
    # total_x, total_y = processor.calculate_total_displacement(action2)
    # print(f"\n总位移: X方向={total_x:.6f}, Y方向={total_y:.6f}")