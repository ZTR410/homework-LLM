import json
import os

# 检查数据文件的标签分布
def check_label_distribution(file_path):
    """检查数据文件的标签分布"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    labels = [int(item["label"]) for item in data.values()]
    total = len(labels)
    label_counts = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    
    print(f"文件: {file_path}")
    print(f"总样本数: {total}")
    for label, count in label_counts.items():
        percentage = (count / total) * 100
        print(f"标签 {label}: {count} ({percentage:.2f}%)")
    print()

# 检查原始数据
print("=== 原始数据标签分布 ===")
original_file = "data/charliehebdo.json"
check_label_distribution(original_file)

# 检查分割后的数据
print("=== 分割后的数据标签分布 ===")
seed = 42
dataset = "charliehebdo"

expert_file = f"data/{dataset}/d{seed}_expert_{dataset}.json"
env_file = f"data/{dataset}/d{seed}_env_{dataset}.json"
test_file = f"data/{dataset}/d{seed}_test_{dataset}.json"

check_label_distribution(expert_file)
check_label_distribution(env_file)
check_label_distribution(test_file)
