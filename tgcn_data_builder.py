import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler # 引入神器

def load_tgcn_data(matrix_path, seq_len=3, pre_len=1):
    print(f">>> 正在加载数据底座，当前注入知识矩阵: {matrix_path.split('/')[-1]}")
    
    # ✅ 正确写法：使用传进来的动态路径变量
    adj_df = pd.read_csv(matrix_path, header=None) 
    adj_matrix = np.array(adj_df, dtype=np.float32)
    
    # 2. 加载时间序列数据
    df_real = pd.read_csv('data/原始碳排放数据（共60个）.csv')
    df_tgan = pd.read_csv('data/TGAN后碳排放数据.csv')
    
    data_raw = df_real.values
    train_real_raw = data_raw[0:36]
    val_raw        = data_raw[36:48]
    test_raw       = data_raw[48:]
    train_tgan_raw = df_tgan.values
    
    # ================= 核心手术：Z-Score 标准化 =================
    scaler = StandardScaler()
    # 绝对纯净：只在真实的训练数据上寻找均值和方差
    train_real_scaled = scaler.fit_transform(train_real_raw)
    
    # 用训练集的标准去缩放其他所有数据
    val_scaled        = scaler.transform(val_raw)
    test_scaled       = scaler.transform(test_raw)
    train_tgan_scaled = scaler.transform(train_tgan_raw)
    
    # 3. 滑动窗口切片引擎
    def build_sliding_window(time_series, s_len, p_len):
        X, Y = [], []
        for i in range(len(time_series) - s_len - p_len + 1):
            X.append(time_series[i : i + s_len])
            Y.append(time_series[i + s_len : i + s_len + p_len])
        return np.array(X), np.array(Y)
    
    # 切割已经标准化后的数据
    X_train_real, Y_train_real = build_sliding_window(train_real_scaled, seq_len, pre_len)
    X_val, Y_val               = build_sliding_window(val_scaled, seq_len, pre_len)
    X_test, Y_test             = build_sliding_window(test_scaled, seq_len, pre_len)
    X_train_tgan, Y_train_tgan = build_sliding_window(train_tgan_scaled, seq_len, pre_len)
    
    # 4. 数据拼接
    X_train = np.concatenate([X_train_real, X_train_tgan], axis=0)
    Y_train = np.concatenate([Y_train_real, Y_train_tgan], axis=0)
    
    print(f"[OK] 训练集 (增广后): X={X_train.shape}, Y={Y_train.shape}")
    print(f"[OK] 验证集 (纯净):   X={X_val.shape}, Y={Y_val.shape}")
    print(f"[OK] 测试集 (纯净):   X={X_test.shape}, Y={Y_test.shape}")
    
    # 注意：我们现在返回的是 scaler 对象，而不是 max_value 了！
    return adj_matrix, X_train_real, Y_train_real, X_train, Y_train, X_val, Y_val, X_test, Y_test, scaler

if __name__ == '__main__':
    load_tgcn_data(seq_len=3, pre_len=1)