import numpy as np

def real_data_loading(data_name, seq_len):
    """Load, split (6:2:2) and preprocess real-world datasets. 
    Args:
      - data_name: 数据集的文件名
      - seq_len: 序列长度 
    Returns:
      - train_data, val_data, test_data: 预处理后的训练集、验证集、测试集
    """  
    file_path = f'data/{data_name}.csv'
    try:
        ori_data = np.loadtxt(file_path, delimiter=",", skiprows=1)
    except FileNotFoundError:
        raise FileNotFoundError(f"找不到文件: {file_path}。请确保文件存放在 data/ 目录下。") 
    
    # 1. 严格按时间先后顺序进行 6:2:2 划分
    total_len = len(ori_data)  # 你的数据应该是 60
    train_end = int(total_len * 0.6)  # 前 60% (前 36 行)
    val_end = int(total_len * 0.8)    # 前 80% (到第 48 行)

    train_raw = ori_data[:train_end]        # 训练集：0~35个月
    val_raw = ori_data[train_end:val_end]   # 验证集：36~47个月
    test_raw = ori_data[val_end:]           # 测试集：48~59个月

    # 注意：如果你未来需要加回归一化 (MinMaxScaler)
    # 必须只用 train_raw 的最大/最小值去 fit，然后再分别 transform 到 val_raw 和 test_raw 上
    # 不能对整体 ori_data 做归一化，否则也会引发数据泄露！

    # 2. 定义一个内部辅助函数，用来做滑动窗口和打乱
    def process_subset(data_subset):
        temp_data = []    
        # 按照 seq_len 滑动窗口切割数据
        for i in range(0, len(data_subset) - seq_len):
            _x = data_subset[i:i + seq_len]
            temp_data.append(_x)
            
        # 打乱数据集 (满足 i.i.d 假设)
        if len(temp_data) > 0:
            idx = np.random.permutation(len(temp_data))    
            return [temp_data[i] for i in idx]
        else:
            return [] # 防止切片后数据为空报错

    # 3. 分别对三个集合进行切片和打乱
    train_data = process_subset(train_raw)
    val_data = process_subset(val_raw)
    test_data = process_subset(test_raw)

    print(f"数据加载完毕！")
    print(f"原始数据总行数: {total_len}")
    print(f"切片后样本数 - 训练集: {len(train_data)}, 验证集: {len(val_data)}, 测试集: {len(test_data)}")

    return train_data, val_data, test_data