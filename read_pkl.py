import pickle
import os
from sklearn.metrics import f1_score

def calculate_metrics(labels, predictions):
    """计算准确率和Macro-F1 Score"""
    # 确保标签和预测值都是字符串类型
    labels = [str(l) for l in labels]
    predictions = [str(p) for p in predictions]
    
    # 计算准确率
    correct = sum(1 for l, p in zip(labels, predictions) if l == p)
    acc = correct / len(labels) if len(labels) > 0 else 0.0
    
    # 计算Macro-F1 Score
    # 转换为二分类标签：1表示正类，0表示负类
    y_true = [1 if l == '1' else 0 for l in labels]
    y_pred = [1 if p == '1' else 0 for p in predictions]
    
    macro_f1 = f1_score(y_true, y_pred, average='macro') if len(y_true) > 0 else 0.0
    
    return acc, macro_f1

def calculate_early_rate(entries):
    """计算Early Rate (ER)"""
    early_rates = []
    problematic_entries = []
    
    for entry in entries:
        # 检查是否有决策时间步信息
        if 'decision_step' in entry and 'total_posts' in entry:
            decision_step = entry['decision_step']
            total_posts = entry['total_posts']
            
            if total_posts > 0:
                # 确保决策步不超过总帖子数
                # 注意：这里添加了安全检查，确保计算的ER在合理范围内
                safe_decision_step = min(decision_step, total_posts)
                
                # 计算该实例的早期率：决策步索引 / 总帖子数
                er = safe_decision_step / total_posts
                early_rates.append(er)
                
                # 记录有问题的条目（如果决策步超过总帖子数）
                if decision_step > total_posts:
                    problematic_entries.append({
                        'cid': entry['cid'],
                        'decision_step': decision_step,
                        'total_posts': total_posts
                    })
    
    # 打印有问题的条目
    if problematic_entries:
        print("\n=== 检测到有问题的条目 ===")
        for i, entry in enumerate(problematic_entries, 1):
            print(f"{i}. cid: '{entry['cid']}', decision_step: {entry['decision_step']}, total_posts: {entry['total_posts']}")
            print(f"   警告：决策步 ({entry['decision_step']}) 超过总帖子数 ({entry['total_posts']})")
    
    # 计算平均早期率
    avg_er = sum(early_rates) / len(early_rates) if len(early_rates) > 0 else 0.0
    
    return avg_er, early_rates

def find_and_print_cid_label_entries(data):
    """查找并打印包含cid、label、pred_label字段的条目，计算准确率、Macro-F1 Score和Early Rate"""
    entries = []
    
    def search_in_dict(d, path=""):
        if isinstance(d, dict):
            if 'cid' in d and 'label' in d and 'pred_label' in d:
                entry = {
                    'cid': d['cid'],
                    'label': d['label'],
                    'pred_label': d['pred_label']
                }
                if 'raw_response' in d:
                    entry['raw_response'] = d['raw_response']
                # 添加决策时间步和总帖子数信息（如果有）
                if 'decision_step' in d:
                    entry['decision_step'] = d['decision_step']
                if 'total_posts' in d:
                    entry['total_posts'] = d['total_posts']
                entries.append(entry)
            for key, value in d.items():
                search_in_dict(value, f"{path}.{key}" if path else key)
        elif isinstance(d, list):
            for i, item in enumerate(d):
                search_in_dict(item, f"{path}[{i}]" if path else f"[{i}]")
    
    search_in_dict(data)
    
    print("\n=== 所有条目的 cid、label、pred_label、raw_response ===")
    for i, entry in enumerate(entries, 1):
        match = "✓" if str(entry['label']) == str(entry['pred_label']) else "✗"
        raw_response = entry.get('raw_response', 'N/A')
        print(f"{i}. cid: '{entry['cid']}', label: '{entry['label']}', pred_label: '{entry['pred_label']}', raw_response: '{raw_response}' {match}")
    
    if len(entries) > 0:
        # 提取标签和预测值
        labels = [entry['label'] for entry in entries]
        predictions = [entry['pred_label'] for entry in entries]
        
        # 计算准确率和Macro-F1 Score
        acc, macro_f1 = calculate_metrics(labels, predictions)
        
        # 计算Early Rate
        avg_er, _ = calculate_early_rate(entries)
        
        print(f"\n=== 评估指标 ===")
        print(f"总数: {len(entries)}")
        print(f"准确率: {acc:.4f} ({acc*100:.2f}%)")
        print(f"Macro-F1 Score: {macro_f1:.4f}")
        print(f"Early Rate (ER): {avg_er:.4f}")
        print(f"注: ER越低，表示模型越早做出检测决策")
    else:
        print("未找到包含所有三个字段的条目")
    
    return entries

def read_pkl_file(file_path):
    """读取并显示pkl文件内容"""
    print(f"读取文件: {file_path}")
    
    if not os.path.exists(file_path):
        print("错误: 文件不存在!")
        return
    
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        print(f"文件类型: {type(data)}")
        
        # 根据数据类型显示内容
        if isinstance(data, dict):
            print(f"字典键数量: {len(data)}")
            print("字典键:")
            for key in data.keys():
                print(f"  - {key}")
            print("\n示例值:")
            for key, value in list(data.items())[:3]:  # 只显示前3个值
                print(f"  {key}: {value}")
                if isinstance(value, (dict, list)):
                    print(f"    类型: {type(value)}, 长度: {len(value)}")
        
        elif isinstance(data, list):
            print(f"列表长度: {len(data)}")
            print("前3个元素:")
            for i, item in enumerate(data[:3]):
                print(f"  {i}: {item}")
        
        elif isinstance(data, (str, int, float, bool)):
            print(f"值: {data}")
        
        else:
            print(f"未知类型: {type(data)}")
            print(f"内容: {data}")
        
        # 查找并打印包含cid、label、pred_label的条目
        find_and_print_cid_label_entries(data)
            
    except Exception as e:
        print(f"读取错误: {e}")

if __name__ == "__main__":

    pkl_file = r"results/gail-ppo/charliehebdo/d123_charliehebdo_gail-ppo_Mistral-7B-Instruct-v0.1_20260119_182820.pkl"
    read_pkl_file(pkl_file)