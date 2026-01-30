import torch
import numpy as np

# 基于DST的专家不确定性建模工具

class ExpertBPA:
    def __init__(self, K_list=[2,3,4,5], omega_weight=0.05):
        self.K_list = K_list  # 最近K个时间步用于计算稳定性，支持多个K值
        self.omega_weight = omega_weight  # 分配给全集Ω的固定质量
    
    def calculate_stability_score(self, predictions, K=None):
        """计算最近K个时间步内预测一致性的比例作为稳定性得分"""
        if len(predictions) < 2:
            return 0.0
        
        # 使用指定的K值或默认值
        use_K = K if K is not None else self.K_list[0] if self.K_list else 5
        
        # 取最近K个预测
        recent_preds = predictions[-use_K:] if len(predictions) >= use_K else predictions
        
        # 计算一致性比例
        consistency = 0
        for i in range(1, len(recent_preds)):
            if recent_preds[i] == recent_preds[i-1]:
                consistency += 1
        
        return consistency / (len(recent_preds) - 1) if len(recent_preds) > 1 else 0.0
    
    def conservative_expert_bpa(self, stability_score):
        """构造Conservative Expert的BPA"""
        # 将大部分质量分配给{stop}，小部分分配给{continue}，保留一小部分给全集Ω
        m_stop = stability_score * (1 - self.omega_weight)
        m_continue = (1 - stability_score) * (1 - self.omega_weight)
        m_omega = self.omega_weight
        
        return {
            "stop": m_stop,
            "continue": m_continue,
            "omega": m_omega
        }
    
    def conservative_expert_bpa_multi_k(self, predictions):
        """为每个K值构造Conservative Expert的BPA并组合"""
        bpa_list = []
        for K in self.K_list:
            stability_score = self.calculate_stability_score(predictions, K)
            bpa = self.conservative_expert_bpa(stability_score)
            bpa_list.append(bpa)
        
        # 使用Dempster组合规则组合所有BPA
        return dempster_combination(bpa_list) if bpa_list else None
    
    def early_action_expert_bpa(self, current_pred, true_label, confidence):
        """构造Early-Action Expert的BPA"""
        if current_pred == true_label:
            # 预测正确时，对stopping赋予正质量，与置信度成正比
            m_stop = confidence * (1 - self.omega_weight)
            m_continue = 0.0  # 不显式支持continue
            m_omega = 1 - m_stop  # 剩余质量分配给全集Ω
        else:
            # 预测错误时，不对stopping形成支持
            m_stop = 0.0
            m_continue = 0.0  # 不显式支持continue
            m_omega = 1.0  # 所有质量分配给全集Ω
        
        return {
            "stop": m_stop,
            "continue": m_continue,
            "omega": m_omega
        }
    
    def early_action_expert_bpa_multi_k(self, predictions, current_pred, true_label, confidence):
        """为每个K值构造Early-Action Expert的BPA并组合"""
        # Early-Action专家主要依赖当前预测和置信度，与K值关系不大
        # 但为了保持一致性，仍然使用所有K值计算（尽管结果相同）
        bpa_list = []
        for _ in self.K_list:
            bpa = self.early_action_expert_bpa(current_pred, true_label, confidence)
            bpa_list.append(bpa)
        
        # 使用Dempster组合规则组合所有BPA
        return dempster_combination(bpa_list) if bpa_list else None
    
    def misleading_expert_bpa(self, stability_score, is_correct):
        """构造Misleading Expert的BPA"""
        if not is_correct:
            # 预测错误且高度稳定时，对continue赋予质量
            m_stop = 0.0  # 不对stop分配任何信任
            m_continue = stability_score * (1 - self.omega_weight)
            m_omega = 1 - m_continue  # 剩余质量分配给全集Ω
        else:
            # 预测正确时，不形成反向证据
            m_stop = 0.0
            m_continue = 0.0
            m_omega = 1.0
        
        return {
            "stop": m_stop,
            "continue": m_continue,
            "omega": m_omega
        }
    
    def misleading_expert_bpa_multi_k(self, predictions, is_correct):
        """为每个K值构造Misleading Expert的BPA并组合"""
        bpa_list = []
        for K in self.K_list:
            stability_score = self.calculate_stability_score(predictions, K)
            bpa = self.misleading_expert_bpa(stability_score, is_correct)
            bpa_list.append(bpa)
        
        # 使用Dempster组合规则组合所有BPA
        return dempster_combination(bpa_list) if bpa_list else None

class DSTToSoftPolicy:
    def __init__(self):
        pass
    
    def bpa_to_soft_policy(self, bpa):
        """将BBA映射为soft expert policy，输出合法概率分布"""
        # 基于Dempster-Shafer理论的决策规则，将BPA转换为概率分布
        # 这里使用Pignistic概率转换
        
        # 计算各单元素集合的Pignistic概率
        m_stop = bpa["stop"]
        m_continue = bpa["continue"]
        m_omega = bpa["omega"]
        
        # 全集Ω的质量按1:2比例分配给stop和continue
        p_stop = m_stop + m_omega * (1/3)
        p_continue = m_continue + m_omega * (2/3)
        
        # 确保概率和为1
        total = p_stop + p_continue
        p_stop /= total
        p_continue /= total
        
        return {
            "stop": p_stop,
            "continue": p_continue
        }
    
    def sample_action(self, soft_policy):
        """根据soft policy采样动作"""
        actions = [0, 1]  # 0: stop, 1: continue
        probs = [soft_policy["stop"], soft_policy["continue"]]
        action = np.random.choice(actions, p=probs)
        return action

# Dempster组合规则函数
def dempster_combination(bpa_list):
    """
    使用Dempster组合规则组合多个BPA
    
    Args:
        bpa_list: BPA字典列表，每个BPA包含"stop", "continue", "omega"三个键
        
    Returns:
        combined_bpa: 组合后的BPA字典
    """
    if not bpa_list:
        return None
    
    # 从第一个BPA开始，逐步与其他BPA组合
    combined_bpa = bpa_list[0].copy()
    
    for i in range(1, len(bpa_list)):
        current_bpa = bpa_list[i]
        new_combined = {}
        conflict = 0.0
        
        # 组合规则：计算所有可能的交集
        # 定义所有可能的子集组合
        subsets = ["stop", "continue", "omega"]
        
        for a in subsets:
            for b in subsets:
                # 计算交集
                if a == "omega":
                    # omega与任何集合的交集是该集合本身
                    intersection = b
                elif b == "omega":
                    # 任何集合与omega的交集是该集合本身
                    intersection = a
                elif a == b:
                    # 相同集合的交集是该集合本身
                    intersection = a
                else:
                    # stop和continue的交集为空，属于冲突
                    conflict += combined_bpa[a] * current_bpa[b]
                    continue
                
                # 累加交集的质量
                if intersection not in new_combined:
                    new_combined[intersection] = 0.0
                new_combined[intersection] += combined_bpa[a] * current_bpa[b]
        
        # 归一化（排除冲突质量）
        if conflict < 1.0:  # 避免除以0
            normalization_factor = 1.0 / (1.0 - conflict)
            for key in new_combined:
                new_combined[key] *= normalization_factor
        else:
            # 完全冲突，返回默认BPA
            new_combined = {"stop": 0.0, "continue": 0.0, "omega": 1.0}
        
        combined_bpa = new_combined
    
    return combined_bpa

# 专家类型映射
expert_types = {
    "strict": "conservative",
    "venture": "early_action",
    "incorrect": "misleading"
}

# 获取专家类型对应的BPA构造函数
def get_bpa_constructor(expert_type, multi_k=False):
    expert_bpa = ExpertBPA()
    if multi_k:
        # 返回多K值版本的BPA构造函数
        if expert_type == "conservative":
            return expert_bpa.conservative_expert_bpa_multi_k
        elif expert_type == "early_action":
            return expert_bpa.early_action_expert_bpa_multi_k
        elif expert_type == "misleading":
            return expert_bpa.misleading_expert_bpa_multi_k
        else:
            raise ValueError(f"Unknown expert type: {expert_type}")
    else:
        # 返回单K值版本的BPA构造函数
        if expert_type == "conservative":
            return expert_bpa.conservative_expert_bpa
        elif expert_type == "early_action":
            return expert_bpa.early_action_expert_bpa
        elif expert_type == "misleading":
            return expert_bpa.misleading_expert_bpa
        else:
            raise ValueError(f"Unknown expert type: {expert_type}")

# 从BPA生成soft policy并采样动作
def generate_soft_expert_action(expert_type, state_info, multi_k=False):
    """
    根据专家类型和状态信息生成soft expert action
    
    Args:
        expert_type: 专家类型 (conservative, early_action, misleading)
        state_info: 状态信息字典，包含生成BPA所需的所有信息
            - 对于conservative: {"stability_score": float, "predictions": list} (multi_k=True需要predictions)
            - 对于early_action: {"current_pred": int, "true_label": int, "confidence": float, "predictions": list} (multi_k=True需要predictions)
            - 对于misleading: {"stability_score": float, "is_correct": bool, "predictions": list} (multi_k=True需要predictions)
        multi_k: 是否使用多K值BPA计算
    
    Returns:
        action: 采样的动作 (0: stop, 1: continue)
        soft_policy: 生成的soft policy
    """
    # 获取BPA构造函数
    bpa_constructor = get_bpa_constructor(expert_type, multi_k)
    
    # 构造BPA
    if multi_k:
        if expert_type == "conservative":
            bpa = bpa_constructor(state_info["predictions"])
        elif expert_type == "early_action":
            bpa = bpa_constructor(
                state_info["predictions"],
                state_info["current_pred"],
                state_info["true_label"],
                state_info["confidence"]
            )
        elif expert_type == "misleading":
            bpa = bpa_constructor(
                state_info["predictions"],
                state_info["is_correct"]
            )
    else:
        if expert_type == "conservative":
            bpa = bpa_constructor(state_info["stability_score"])
        elif expert_type == "early_action":
            bpa = bpa_constructor(
                state_info["current_pred"],
                state_info["true_label"],
                state_info["confidence"]
            )
        elif expert_type == "misleading":
            bpa = bpa_constructor(
                state_info["stability_score"],
                state_info["is_correct"]
            )
    
    # 转换为soft policy
    dst_to_soft = DSTToSoftPolicy()
    soft_policy = dst_to_soft.bpa_to_soft_policy(bpa)
    
    # 采样动作
    action = dst_to_soft.sample_action(soft_policy)
    
    return action, soft_policy