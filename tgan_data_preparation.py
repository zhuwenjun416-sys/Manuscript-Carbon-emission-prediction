import pandas as pd
import numpy as np
import os
from data_loading import real_data_loading
from timegan import timegan

def prepare_augmented_dataset():
    # 1. 基础配置
    data_name = '原始碳排放数据（共60个）'
    original_file_path = f'data/{data_name}.csv'
    seq_len = 3
    aug_ratio = 1.5
    
    # 锁定先前 Optuna 找出的最优参数
    best_parameters = {
        'module': 'gru', 'hidden_dim': 16, 'num_layer': 3, 
        'iterations': 1000, 'batch_size': 8, 'learning_rate': 0.003726,
        'aug_ratio': aug_ratio
    }
    
    print("================ 第一步：加载并切分原始真实数据 ================")
    # 读取原始数据（用于划分时间轴）
    df_ori = pd.read_csv(original_file_path)
    data_raw = df_ori.values  # shape: (60, 30)
    
    # 严格按照 6:2:2 划分原始时间轴（确保测试集绝对纯净）
    train_raw = data_raw[0:36]
    val_raw = data_raw[36:48]
    test_raw = data_raw[48:60]
    
    # 定义滑动窗口切分函数（输入前 seq_len-1 个月，预测第 seq_len 个月）
    def split_x_y(raw_subset, s_len=3):
        X_list, Y_list = [], []
        for i in range(len(raw_subset) - s_len + 1):
            X_list.append(raw_subset[i : i + s_len - 1]) # 取前2个月
            Y_list.append(raw_subset[i + s_len - 1])     # 取第3个月
        return np.array(X_list), np.array(Y_list)
    
    # 提取真实样本的 X 和 Y
    X_train_real, Y_train_real = split_x_y(train_raw, seq_len)
    X_val, Y_val = split_x_y(val_raw, seq_len)
    X_test, Y_test = split_x_y(test_raw, seq_len)
    
    print(f"真实训练集维度 -> X: {X_train_real.shape}, Y: {Y_train_real.shape} (共 {X_train_real.shape[0]} 个样本)")
    print(f"真实验证集维度 -> X: {X_val.shape}, Y: {Y_val.shape}")
    print(f"真实测试集维度 -> X: {X_test.shape}, Y: {Y_test.shape}")
    
    print("\n================ 第二步：启动最强工厂生成 3D 合成数据 ================")
    # 重新加载 TimeGAN 专用的数据格式
    ori_data_tgan, _, _ = real_data_loading(data_name, seq_len)
    # 生成 3D 合成数据
    synthetic_data_3d = np.asarray(timegan(ori_data_tgan, best_parameters))
    print(f"TimeGAN 成功生成 3D 合成数据，维度为: {synthetic_data_3d.shape} (99个样本，每个长3个月)")
    
    # 对合成数据进行同样的 X 和 Y 拆解
    X_train_gen = synthetic_data_3d[:, 0:seq_len-1, :] # 前2个月作为假特征
    Y_train_gen = synthetic_data_3d[:, seq_len-1, :]    # 第3个月作为假标签
    print(f"合成训练集拆解 -> X_gen: {X_train_gen.shape}, Y_gen: {Y_train_gen.shape}")
    
    print("\n================ 第三步：针对不同模型进行特征工程与拼接 ================")
    
    # --- 形式 1：针对传统机器学习模型（LR, RF, XGBoost, BP），需要将 3D 的 X 展平为 2D ---
    # 真实数据展平：(33, 2, 30) -> (33, 60)
    X_train_real_flat = X_train_real.reshape(X_train_real.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    # 合成数据展平：(99, 2, 30) -> (99, 60)
    X_train_gen_flat = X_train_gen.reshape(X_train_gen.shape[0], -1)
    
    # 【核心拼接点】：将 33 个真实样本与 99 个合成样本横向/纵向拼接
    X_train_augmented_flat = np.concatenate([X_train_real_flat, X_train_gen_flat], axis=0) # (132, 60)
    Y_train_augmented = np.concatenate([Y_train_real, Y_train_gen], axis=0)               # (132, 30)
    
    # --- 形式 2：针对深度学习模型（Transformer），需要保持 3D 序列结构 ---
    X_train_augmented_3d = np.concatenate([X_train_real, X_train_gen], axis=0)             # (132, 2, 30)
    
    print("【数据拼接大功告成！】")
    print(f"▶ 情景 A（无增广 - 传统模型输入）: X_train = {X_train_real_flat.shape}, Y_train = {Y_train_real.shape}")
    print(f"▶ 情景 B（有增广 - 传统模型输入）: X_train = {X_train_augmented_flat.shape}, Y_train = {Y_train_augmented.shape}")
    print(f"▶ 情景 B（有增广 - Transformer输入）: X_train = {X_train_augmented_3d.shape}, Y_train = {Y_train_augmented.shape}")
    print(f"▶ 纯净测试集（绝对不参与拼接）    : X_test = {X_test_flat.shape}, Y_test = {Y_test.shape}")
    
    # 返回所有拼接好的矩阵，方便直接引入预测脚本
    return (X_train_real_flat, X_train_augmented_flat, Y_train_real, Y_train_augmented, 
            X_val_flat, Y_val, X_test_flat, Y_test, X_train_augmented_3d, X_val, X_test)