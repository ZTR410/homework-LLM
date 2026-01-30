import json
import os
import numpy as np
from data_utils import set_seed


def split_data(dataset_name, seed):
    """
    将单个原始数据文件分割成专家轨迹数据、智能体探索数据和测试数据
    按照1/5:2/5:2/5的比例切分，确保每个子集的标签分布与原始数据一致
    
    参数:
    dataset_name: str, 数据集名称（对应data文件夹中的json文件）
    seed: int, 随机种子，用于数据分割
    """
    # 设置随机种子
    set_seed(seed)
    
    # 原始数据文件路径
    raw_data_path = f"data/{dataset_name}.json"
    
    # 检查原始数据文件是否存在
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"原始数据文件不存在: {raw_data_path}")
    
    # 加载原始数据
    with open(raw_data_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    # 创建目标目录
    target_dir = f"data/{dataset_name}"
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    
    # 按标签分组数据
    label_groups = {}
    for key, data in raw_data.items():
        label = data["label"]
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(key)
    
    # 初始化子集
    expert_keys = []
    env_keys = []
    test_keys = []
    
    # 对每个标签组进行分层抽样
    for label, keys in label_groups.items():
        # 打乱当前标签组的键
        np.random.shuffle(keys)
        total = len(keys)
        
        # 计算各子集大小
        expert_size = int(total * 0.2)  # 1/5用于专家轨迹
        env_size = int(total * 0.4)     # 2/5用于智能体探索
        test_size = total - expert_size - env_size  # 剩余用于测试
        
        # 确保比例正确，处理整数除法的误差
        if expert_size + env_size + test_size != total:
            test_size += 1
        
        # 切分当前标签组的数据
        expert_keys.extend(keys[:expert_size])
        env_keys.extend(keys[expert_size:expert_size+env_size])
        test_keys.extend(keys[expert_size+env_size:])
    
    # # 再次打乱每个子集，增加随机性
    # np.random.shuffle(expert_keys)
    # np.random.shuffle(env_keys)
    # np.random.shuffle(test_keys)
    
    # 创建训练和测试数据
    expert_data = {k: raw_data[k] for k in expert_keys}
    env_data = {k: raw_data[k] for k in env_keys}
    test_data = {k: raw_data[k] for k in test_keys}
    
    # 保存分割后的数据
    expert_path = f"data/{dataset_name}/d{seed}_expert_{dataset_name}.json"
    env_path = f"data/{dataset_name}/d{seed}_env_{dataset_name}.json"
    test_path = f"data/{dataset_name}/d{seed}_test_{dataset_name}.json"
    
    with open(expert_path, 'w') as f:
        json.dump(expert_data, f, indent=2)
    
    with open(env_path, 'w') as f:
        json.dump(env_data, f, indent=2)
    
    with open(test_path, 'w') as f:
        json.dump(test_data, f, indent=2)
    
    print(f"数据分割完成 (Few-Shot 设置)！")
    print(f"专家数据大小: {len(expert_data)}（用于轨迹生成）")
    print(f"环境数据大小: {len(env_data)}（用于智能体探索）")
    print(f"测试集大小: {len(test_data)}")
    print(f"专家数据保存到: {expert_path}")
    print(f"环境数据保存到: {env_path}")
    print(f"测试数据保存到: {test_path}")


if __name__ == "__main__":
    # 设置默认值或从命令行参数获取
    import argparse
    parser = argparse.ArgumentParser(description='Split data for Few-Shot Early Rumor Detection')
    parser.add_argument('--dataset', type=str, default='bostonbombings', help='Dataset name')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    dataset_name = args.dataset
    seed = args.seed
    
    # 调用数据分割函数
    split_data(dataset_name, seed)