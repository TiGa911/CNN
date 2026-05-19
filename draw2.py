import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime
import matplotlib.font_manager as fm
from scipy.ndimage import uniform_filter1d  # 导入均值滤波函数

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def detect_encoding(file_path):
    """检测文件编码"""
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'cp1252']
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                f.read()
            return encoding
        except UnicodeDecodeError:
            continue
    return 'utf-8'  # 默认使用utf-8


def read_base_coordinates(base_file_path):
    """读取基准坐标文件"""
    base_coords = {}
    try:
        # 检测文件编码
        encoding = detect_encoding(base_file_path)
        print(f"基准坐标文件编码: {encoding}")

        with open(base_file_path, 'r', encoding=encoding) as file:
            for line in file:
                line = line.strip()
                if line and ':' in line:
                    # 解析类似 "M2: (1400.9655456542969, 1011.8531723022461)" 的格式
                    parts = line.split(':')
                    if len(parts) == 2:
                        mirror = parts[0].strip()
                        coord_part = parts[1].strip()
                        # 提取坐标值
                        if coord_part.startswith('(') and coord_part.endswith(')'):
                            coord_values = coord_part[1:-1].split(',')
                            if len(coord_values) == 2:
                                try:
                                    x = float(coord_values[0].strip())
                                    y = float(coord_values[1].strip())
                                    base_coords[mirror] = {'x': x, 'y': y}
                                    print(f"读取到 {mirror} 的基准坐标: ({x}, {y})")
                                except ValueError:
                                    print(f"警告：无法解析 {mirror} 的基准坐标: {coord_part}")
        print(f"基准坐标读取完成: {base_coords}")
    except FileNotFoundError:
        print(f"警告：找不到基准坐标文件 {base_file_path}，将使用(0,0)作为基准")
        # 默认基准坐标为(0,0)
        for mirror in ['M2', 'M3', 'M4']:
            base_coords[mirror] = {'x': 0, 'y': 0}
    except Exception as e:
        print(f"警告：读取基准坐标文件时出错: {e}，将使用(0,0)作为基准")
        # 默认基准坐标为(0,0)
        for mirror in ['M2', 'M3', 'M4']:
            base_coords[mirror] = {'x': 0, 'y': 0}

    # 确保M2, M3, M4都有基准坐标
    for mirror in ['M2', 'M3', 'M4']:
        if mirror not in base_coords:
            print(f"警告：未找到 {mirror} 的基准坐标，将使用(0,0)作为基准")
            base_coords[mirror] = {'x': 0, 'y': 0}

    return base_coords


def read_and_process_data(file_path):
    """读取并处理数据文件"""
    # 检测文件编码
    encoding = detect_encoding(file_path)
    print(f"历史数据文件编码: {encoding}")

    # 读取数据
    data = []
    try:
        with open(file_path, 'r', encoding=encoding) as file:
            for line in file:
                line = line.strip()
                # 跳过空行和标题行
                if not line or line.startswith('时间戳') or line.startswith('==='):
                    continue
                # 分割数据
                parts = line.split(',')
                if len(parts) == 4:
                    timestamp, mirror, x, y = parts
                    # 忽略包含None的数据
                    if x != 'None' and y != 'None':
                        try:
                            data.append({
                                'timestamp': timestamp,
                                'mirror': mirror,
                                'x': float(x),
                                'y': float(y)
                            })
                        except ValueError:
                            # 如果转换失败，跳过这条数据
                            continue
    except Exception as e:
        print(f"读取文件时出错: {e}")

    return data


def calculate_relative_time(timestamps):
    """计算相对时间（秒）"""
    if not timestamps:
        return []

    # 转换为datetime对象
    datetime_objects = []
    for ts in timestamps:
        try:
            # 尝试不同的时间格式
            try:
                dt = datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')
            except ValueError:
                try:
                    dt = datetime.strptime(ts, '%Y/%m/%d %H:%M:%S')
                except ValueError:
                    # 如果无法解析，使用当前时间
                    dt = datetime.now()
            datetime_objects.append(dt)
        except Exception:
            # 如果解析失败，使用当前时间
            datetime_objects.append(datetime.now())

    # 计算相对于第一个时间点的秒数
    if datetime_objects:
        base_time = datetime_objects[0]
        relative_times = [(dt - base_time).total_seconds() for dt in datetime_objects]
        return relative_times
    else:
        return []


def calculate_euclidean_distance(x_vals, y_vals):
    """计算欧氏距离"""
    distances = []
    for x, y in zip(x_vals, y_vals):
        distance = np.sqrt(x ** 2 + y ** 2)
        distances.append(distance)
    return distances


def apply_mean_filter(data, window_size=3):
    """应用均值滤波，窗口大小为3"""
    if len(data) < window_size:
        return data  # 数据点太少，无法应用滤波

    # 使用uniform_filter1d进行均值滤波，mode='nearest'处理边界
    filtered_data = uniform_filter1d(data, size=window_size, mode='nearest')
    return filtered_data


def apply_median_filter(data, window_size=3):
    """应用中值滤波，窗口大小为3"""
    if len(data) < window_size:
        return data  # 数据点太少，无法应用滤波

    filtered_data = []
    half_window = window_size // 2

    for i in range(len(data)):
        # 确定窗口的起始和结束索引
        start = max(0, i - half_window)
        end = min(len(data), i + half_window + 1)

        # 提取窗口内的数据
        window = data[start:end]

        # 如果窗口大小不足，调整窗口
        while len(window) < window_size and start > 0:
            start -= 1
            window = data[start:end]

        # 计算中值
        sorted_window = sorted(window)
        median_index = len(sorted_window) // 2

        # 如果窗口大小是偶数，取中间两个数的平均值
        if len(sorted_window) % 2 == 0:
            median_value = (sorted_window[median_index - 1] + sorted_window[median_index]) / 2
        else:
            median_value = sorted_window[median_index]

        filtered_data.append(median_value)

    return filtered_data

def plot_mirror_data(mirror_data, mirror_name, base_coords, ax, x_lim=None, y_lim=None):
    """绘制单个镜子的数据（使用差值）"""
    if not mirror_data:
        ax.set_title(f'{mirror_name} (无数据)')
        return

    # 获取基准坐标
    base_x = base_coords.get(mirror_name, {}).get('x', 0)
    base_y = base_coords.get(mirror_name, {}).get('y', 0)

    # 提取数据并计算差值
    timestamps = [item['timestamp'] for item in mirror_data]
    x_vals = [item['x'] - base_x for item in mirror_data]  # 减去基准坐标
    y_vals = [item['y'] - base_y for item in mirror_data]  # 减去基准坐标

    # 应用均值滤波（窗口大小为3）
    if len(x_vals) >= 3:
        # x_vals_filtered = apply_mean_filter(x_vals, window_size=50)
        # y_vals_filtered = apply_mean_filter(y_vals, window_size=50)
        x_vals_filtered = apply_median_filter(x_vals, window_size=10)
        y_vals_filtered = apply_median_filter(y_vals, window_size=10)
    else:
        x_vals_filtered = x_vals
        y_vals_filtered = y_vals

    # 计算相对时间
    relative_times = calculate_relative_time(timestamps)

    # 计算欧氏距离（基于滤波后的差值）
    euclidean_distances = calculate_euclidean_distance(x_vals_filtered, y_vals_filtered)

    # 绘制三条曲线（使用滤波后的数据）
    ax.plot(relative_times, x_vals_filtered, label='X坐标差值(滤波后)', color='red', linewidth=1)
    ax.plot(relative_times, y_vals_filtered, label='Y坐标差值(滤波后)', color='blue', linewidth=1)
    ax.plot(relative_times, euclidean_distances, label='欧氏距离(滤波后)', color='yellow', linewidth=1)

    # 可选：绘制原始数据作为对比（透明度较低）
    # ax.plot(relative_times, x_vals, label='X坐标差值(原始)', color='red', linewidth=0.5, alpha=0.3)
    # ax.plot(relative_times, y_vals, label='Y坐标差值(原始)', color='blue', linewidth=0.5, alpha=0.3)
    # original_euclidean = calculate_euclidean_distance(x_vals, y_vals)
    # ax.plot(relative_times, original_euclidean, label='欧氏距离(原始)', color='yellow', linewidth=0.5, alpha=0.3)

    ax.set_title(f'{mirror_name} 坐标差值变化 (基准: ({base_x:.2f}, {base_y:.2f}))')
    ax.set_xlabel('相对时间 (秒)')
    ax.set_ylabel('坐标差值')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 设置统一的刻度范围
    if x_lim is not None:
        ax.set_xlim(x_lim)
    # if y_lim is not None:
    ax.set_ylim([-40, 40])


def main():
    # 文件路径
    history_file_path = 'spot_location_history.txt'
    base_file_path = r'D:\deployment104_RL_3\info\spot_location_base.txt'

    # 检查历史数据文件是否存在
    if not os.path.exists(history_file_path):
        print(f"错误：找不到历史数据文件 {history_file_path}")
        return

    # 读取基准坐标
    print("正在读取基准坐标...")
    base_coords = read_base_coordinates(base_file_path)

    # 读取并处理历史数据
    print("正在读取历史数据...")
    raw_data = read_and_process_data(history_file_path)

    if not raw_data:
        print("错误：没有有效的历史数据可供绘制")
        return

    print(f"共读取到 {len(raw_data)} 条有效历史数据")

    # 按镜子分组数据
    mirror_groups = {}
    for item in raw_data:
        mirror = item['mirror']
        if mirror not in mirror_groups:
            mirror_groups[mirror] = []
        mirror_groups[mirror].append(item)

    # 计算统一的刻度范围
    all_relative_times = []
    all_x_diffs = []
    all_y_diffs = []
    all_euclidean_dists = []

    # 要绘制的镜子
    mirrors_to_plot = ['M2', 'M3', 'M4']

    for mirror in mirrors_to_plot:
        if mirror in mirror_groups:
            mirror_data = mirror_groups[mirror]
            base_x = base_coords.get(mirror, {}).get('x', 0)
            base_y = base_coords.get(mirror, {}).get('y', 0)

            # 提取数据并计算差值
            timestamps = [item['timestamp'] for item in mirror_data]
            x_diffs = [item['x'] - base_x for item in mirror_data]
            y_diffs = [item['y'] - base_y for item in mirror_data]
            euclidean_dists = calculate_euclidean_distance(x_diffs, y_diffs)

            # 计算相对时间
            relative_times = calculate_relative_time(timestamps)

            # 收集所有数据
            all_relative_times.extend(relative_times)
            all_x_diffs.extend(x_diffs)
            all_y_diffs.extend(y_diffs)
            all_euclidean_dists.extend(euclidean_dists)

    # 计算统一的刻度范围（考虑所有数据）
    if all_relative_times:
        # X轴范围：所有相对时间的最小值和最大值，并增加5%的边距
        x_min = min(all_relative_times)
        x_max = max(all_relative_times)
        x_margin = (x_max - x_min) * 0.05
        x_lim = (x_min - x_margin, x_max + x_margin)

        # Y轴范围：所有差值（X、Y和欧氏距离）的最小值和最大值，并增加5%的边距
        all_values = all_x_diffs + all_y_diffs + all_euclidean_dists
        if all_values:
            y_min = min(all_values)
            y_max = max(all_values)
            y_margin = (y_max - y_min) * 0.05
            y_lim = (y_min - y_margin, y_max + y_margin)
        else:
            y_lim = (-1, 1)  # 默认范围
    else:
        x_lim = (0, 100)  # 默认范围
        y_lim = (-1, 1)  # 默认范围

    print(f"统一X轴范围: {x_lim}")
    print(f"统一Y轴范围: {y_lim}")

    # 创建图表
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle('M2, M3, M4 坐标差值变化图 (应用均值滤波，窗口大小=3)', fontsize=16)

    # 为每个镜子绘制数据（使用统一的刻度范围）
    for i, mirror in enumerate(mirrors_to_plot):
        if mirror in mirror_groups:
            plot_mirror_data(mirror_groups[mirror], mirror, base_coords, axes[i], x_lim, y_lim)
        else:
            axes[i].set_title(f'{mirror} (无数据)')
            # 即使没有数据，也设置统一的刻度范围
            axes[i].set_xlim(x_lim)
            axes[i].set_ylim(y_lim)
            axes[i].grid(True, alpha=0.3)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    output_file = 'mirror_coordinates_difference_plot_filtered2.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"图表已保存为 {output_file}")

    # 打印统计数据
    print("\n数据统计:")
    for mirror in mirrors_to_plot:
        if mirror in mirror_groups:
            count = len(mirror_groups[mirror])
            # 计算差值
            base_x = base_coords.get(mirror, {}).get('x', 0)
            base_y = base_coords.get(mirror, {}).get('y', 0)
            x_vals = [item['x'] - base_x for item in mirror_groups[mirror]]
            y_vals = [item['y'] - base_y for item in mirror_groups[mirror]]
            print(
                f"{mirror}: {count} 条数据, X差值范围: [{min(x_vals):.2f}, {max(x_vals):.2f}], Y差值范围: [{min(y_vals):.2f}, {max(y_vals):.2f}]")
        else:
            print(f"{mirror}: 无数据")


if __name__ == "__main__":
    main()