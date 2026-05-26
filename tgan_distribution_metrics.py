import numpy as np
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon

def distribution_metrics(ori_data, generated_data):
    """
    计算真实数据与生成数据之间的 Wasserstein 距离 和 JS 散度
    """
    # 将 3D 的时间序列数据展平为 1D 数组，以便于比较整体数据分布
    ori_flat = np.asarray(ori_data).flatten()
    gen_flat = np.asarray(generated_data).flatten()
    
    # 1. 计算 Wasserstein 距离 (越小越好)
    wd = wasserstein_distance(ori_flat, gen_flat)
    
    # 2. 计算 JS 散度 (越小越好，0表示完全一致)
    # 计算 JS 散度需要先生成概率密度分布 (直方图)
    # 设定一个共同的区间范围
    min_val = min(np.min(ori_flat), np.min(gen_flat))
    max_val = max(np.max(ori_flat), np.max(gen_flat))
    bins = np.linspace(min_val, max_val, 100)
    
    # 计算直方图频数并转化为概率分布
    p, _ = np.histogram(ori_flat, bins=bins, density=True)
    q, _ = np.histogram(gen_flat, bins=bins, density=True)
    
    # 防止除0错误，加上极小值
    p = p + 1e-8
    q = q + 1e-8
    p = p / np.sum(p)
    q = q / np.sum(q)
    
    jsd = jensenshannon(p, q)
    
    return wd, jsd