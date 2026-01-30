import csv
import numpy as np
import json
import glob
import os
import sys
import subprocess
import pickle

# 定义10个不同的seed值
SEEDS = [42, 123, 456, 789, 1000]
LLM_ID = "mistralai/Mistral-7B-Instruct-v0.1"

# 主结果目录和CSV文件
MAIN_RESULTS_DIR = "results/gail-ppo"
MAIN_CSV_FILE = "results/gail-ppo/all_datasets_summary.csv"

def run_command(command, cwd=None):
    """执行命令并返回输出"""
    print(f"执行命令: {command}")
    result = subprocess.run(command, cwd=cwd, shell=True, capture_output=True, text=True, encoding='utf-8')
    print(f"命令执行结果: {result.returncode}")
    if result.stderr:
        print(f"错误输出: {result.stderr}")
    return result

def split_data(dataset_name, seed):
    """使用指定的seed切分数据"""
    command = f"{sys.executable} split_data.py --dataset {dataset_name} --seed {seed}"
    return run_command(command, cwd=os.path.dirname(os.path.abspath(__file__)))

def gen_exp_trajs(dataset_name, seed):
    """使用指定的seed生成路径"""
    # 动态获取专家轨迹数量，而不是使用硬编码的数值
    # 首先获取原始数据文件，计算专家轨迹数量
    raw_data_path = f"data/{dataset_name}.json"
    if os.path.exists(raw_data_path):
        with open(raw_data_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        total = len(raw_data)
        expert_size = int(total * 0.2)  # 与split_data.py中保持一致的比例
    else:
        expert_size = 50  # 默认值
    
    command = f"{sys.executable} gen_exp_trajs.py --dataset {dataset_name} --seed {seed} --model_id {LLM_ID} --n_sample {expert_size}"
    return run_command(command, cwd=os.path.dirname(os.path.abspath(__file__)))

def run_main(dataset_name, seed):
    """使用指定的seed执行main.py"""
    command = f"{sys.executable} main.py --dataset {dataset_name} --seed {seed} --llm_id {LLM_ID}"
    return run_command(command, cwd=os.path.dirname(os.path.abspath(__file__)))

def collect_results(dataset_name):
    """收集所有结果文件的acc、F1、ER值"""
    results = []
    
    # 动态生成结果目录
    results_dir = os.path.join(MAIN_RESULTS_DIR, dataset_name)
    
    # 确保结果目录存在
    if not os.path.exists(results_dir):
        print(f"结果目录不存在: {results_dir}")
        return results
    
    # 遍历结果目录中的所有文件
    for filename in os.listdir(results_dir):
        if filename.endswith(".pkl"):
            file_path = os.path.join(results_dir, filename)
            try:
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                
                # 计算评估指标
                if isinstance(data, dict):
                    # 初始化计数器
                    total = len(data)
                    correct = 0
                    all_labels = []
                    all_preds = []
                    
                    # 遍历所有预测结果
                    for trajectory_id, pred_data in data.items():
                        if isinstance(pred_data, dict) and "label" in pred_data and "pred_label" in pred_data:
                            label = pred_data["label"]
                            pred_label = pred_data["pred_label"]
                            
                            # 统一标签格式：将pred_label转换为整数
                            try:
                                # 尝试将pred_label转换为整数
                                pred_label_int = int(pred_label)
                            except (ValueError, TypeError):
                                # 如果转换失败，跳过该样本
                                continue
                            
                            # 确保label也是整数
                            label_int = int(label) if isinstance(label, str) else label
                            
                            # 计算准确率
                            if label_int == pred_label_int:
                                correct += 1
                            
                            # 保存所有标签和预测值用于计算macro-F1
                            all_labels.append(label_int)
                            all_preds.append(pred_label_int)
                    
                    # 计算准确率
                    acc = correct / total if total > 0 else 0
                    
                    # 计算macro-F1值
                    if len(all_labels) > 0:
                        from sklearn.metrics import f1_score
                        f1 = f1_score(all_labels, all_preds, average='macro')
                    else:
                        f1 = 0.0
                    
                    # 计算ER值 (Early Rate)
                    total_decision_steps = 0
                    total_posts = 0
                    for trajectory_id, pred_data in data.items():
                        if isinstance(pred_data, dict) and "decision_step" in pred_data and "total_posts" in pred_data:
                            total_decision_steps += pred_data["decision_step"]
                            total_posts += pred_data["total_posts"]
                    er = (1 - (total_decision_steps / total_posts)) if total_posts > 0 else 0
                    
                    results.append({
                        "dataset": dataset_name,
                        "filename": filename,
                        "acc": acc,
                        "f1": f1,
                        "er": er
                    })
                else:
                    print(f"文件 {filename} 数据结构不正确")
            except Exception as e:
                print(f"读取文件 {filename} 时出错: {e}")
    
    return results

def calculate_average(results):
    """计算评估指标的平均值"""
    if not results:
        return None
    
    avg_acc = np.mean([r["acc"] for r in results])
    avg_f1 = np.mean([r["f1"] for r in results])
    avg_er = np.mean([r["er"] for r in results])
    
    return {
        "avg_acc": avg_acc,
        "avg_f1": avg_f1,
        "avg_er": avg_er
    }

def save_to_csv(all_results):
    """保存所有数据集的结果到csv文件"""
    # 确保csv文件所在目录存在
    csv_dir = os.path.dirname(MAIN_CSV_FILE)
    if not os.path.exists(csv_dir):
        os.makedirs(csv_dir)
    
    with open(MAIN_CSV_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(["dataset", "filename", "acc", "f1", "er"])
        # 写入每个结果
        for result in all_results:
            writer.writerow([result["dataset"], result["filename"], result["acc"], result["f1"], result["er"]])
        
        # 按数据集分组计算平均值
        dataset_groups = {}
        for result in all_results:
            dataset = result["dataset"]
            if dataset not in dataset_groups:
                dataset_groups[dataset] = []
            dataset_groups[dataset].append(result)
        
        writer.writerow([])  # 空行
        writer.writerow(["Dataset", "Average acc", "Average f1", "Average er"])
        
        # 写入每个数据集的平均值
        for dataset, dataset_results in dataset_groups.items():
            avg_acc = np.mean([r["acc"] for r in dataset_results])
            avg_f1 = np.mean([r["f1"] for r in dataset_results])
            avg_er = np.mean([r["er"] for r in dataset_results])
            writer.writerow([dataset, avg_acc, avg_f1, avg_er])
    
    print(f"所有结果已保存到: {MAIN_CSV_FILE}")

def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description='Run multiple seeds and collect results')
    parser.add_argument('--collect-only', action='store_true', help='Only collect and analyze results, do not run training')
    args = parser.parse_args()
    
    # 获取指定的5个JSON文件
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    json_files = [
        os.path.join(data_dir, "bostonbombings.json"),
        # os.path.join(data_dir, "charliehebdo.json"),
        # os.path.join(data_dir, "ferguson.json"),
        # os.path.join(data_dir, "germanwings-crash.json"),
        # os.path.join(data_dir, "ottawashooting.json"),
        # os.path.join(data_dir, "sydneysiege.json")
    ]
    
    if not json_files:
        print(f"在 {data_dir} 目录下没有找到JSON文件")
        return
    
    # 收集所有结果
    all_results = []
    
    # 遍历每个JSON文件（即每个数据集）
    for json_file in json_files:
        # 提取数据集名称（文件名不包含扩展名）
        dataset_name = os.path.splitext(os.path.basename(json_file))[0]
        print(f"\n\n=====================================")
        print(f"开始处理数据集: {dataset_name}")
        print(f"=====================================")
        
        # 动态生成结果目录
        results_dir = os.path.join(MAIN_RESULTS_DIR, dataset_name)
        
        # 确保结果目录存在
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        # 如果不是只收集结果，则执行完整流程
        if not args.collect_only:
            # 对每个seed执行流程
            for seed in SEEDS:
                print(f"\n========== 处理 seed={seed} ==========")
                
                # 1. 切分数据
                print("1. 切分数据...")
                split_data(dataset_name, seed)
                
                # 2. 生成路径
                print("2. 生成路径...")
                gen_exp_trajs(dataset_name, seed)
                
                # 3. 执行main.py
                print("3. 执行main.py...")
                run_main(dataset_name, seed)
        
        # 4. 收集结果
        print(f"\n========== 收集数据集 {dataset_name} 的结果 ==========")
        dataset_results = collect_results(dataset_name)
        
        if dataset_results:
            all_results.extend(dataset_results)
            print(f"成功收集到 {len(dataset_results)} 个结果文件")
        else:
            print(f"没有找到数据集 {dataset_name} 的有效结果文件")
    
    if not all_results:
        print("\n没有找到任何有效的结果文件")
        return
    
    # 6. 保存所有结果到一个CSV文件
    print("\n\n========== 保存所有结果 ==========")
    save_to_csv(all_results)
    print("\n所有数据集处理完成！")

if __name__ == "__main__":
    main()
