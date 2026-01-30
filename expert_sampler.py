import torch
import numpy as np
import random
from dst_utils import generate_soft_expert_action, expert_types

class ExpertSampler:
    def __init__(self, temperature=0.05, k=5):
        """
        初始化专家采样器
        
        Args:
            temperature: 温度参数，用于控制采样的随机性
            k: 计算稳定性得分时考虑的最近时间步数
        """
        self.temperature = temperature
        self.k = k
        # 从dst_utils导入ExpertBPA
        from dst_utils import ExpertBPA
        self.expert_bpa = ExpertBPA(K_list=[k])  # 使用单个K值

class SoftExpertSampler:
    def __init__(self, expert_data, config):
        """
        初始化soft expert sampler
        
        Args:
            expert_data: 原始专家数据
            config: 配置字典
        """
        self.expert_data = expert_data
        self.config = config
        # 从dst_utils导入ExpertBPA并配置多K值
        self.expert_bpa = ExpertBPA(K_list=config.get('K_list', [3, 5, 7]))
    
    def generate_soft_trajectory(self, expert_type, trajectory):
        """
        生成soft expert trajectory，替换原有的deterministic action
        
        Args:
            expert_type: 专家类型 (strict, venture, incorrect)
            trajectory: 原始轨迹数据，包含obs, acts, lengths, infos等
        
        Returns:
            soft_trajectory: 带有soft expert action的轨迹
        """
        # 将轨迹类型映射到DST专家类型
        dst_expert_type = expert_types[expert_type]
        
        soft_acts = []
        soft_policies = []
        
        # 获取轨迹的预测历史（用于计算稳定性得分）
        predictions = []
        
        for step in range(len(trajectory['obs'])):
            # 从轨迹信息中提取当前状态信息
            state = trajectory['obs'][step]
            current_act = trajectory['acts'][step]
            
            # 获取预测信息（这里假设轨迹信息中包含预测数据）
            # 实际实现中，可能需要根据具体数据结构调整
            pred_info = trajectory['infos'][step] if 'infos' in trajectory and step < len(trajectory['infos']) else {}
            
            # 更新预测历史
            current_pred = pred_info.get('pred', 0) if isinstance(pred_info, dict) else 0
            predictions.append(current_pred)
            
            # 计算稳定性得分
            stability_score = self.expert_bpa.calculate_stability_score(predictions)
            
            # 构造状态信息字典
            state_info = {
                "stability_score": stability_score,
                "current_pred": current_pred,
                "true_label": pred_info.get('true_label', 0) if isinstance(pred_info, dict) else 0,
                "confidence": pred_info.get('confidence', 0.5) if isinstance(pred_info, dict) else 0.5,
                "is_correct": (current_pred == pred_info.get('true_label', 0)) if isinstance(pred_info, dict) else False,
                "predictions": predictions  # 传递完整预测历史用于多K值计算
            }
            
            # 生成soft expert action（使用多K值BPA）
            soft_act, soft_policy = generate_soft_expert_action(dst_expert_type, state_info, multi_k=True)
            
            soft_acts.append(soft_act)
            soft_policies.append(soft_policy)
        
        # 构建soft trajectory
        soft_trajectory = {
            'obs': trajectory['obs'],
            'acts': soft_acts,
            'lengths': trajectory['lengths'],
            'infos': trajectory['infos'],
            'soft_policies': soft_policies
        }
        
        return soft_trajectory
    
    def generate_soft_trajectories(self):
        """
        为所有专家类型生成soft trajectories
        
        Returns:
            soft_trajectories: 包含所有专家类型的soft trajectories
        """
        soft_trajectories = {
            'strict': [],
            'venture': [],
            'incorrect': []
        }
        
        # 遍历原始专家数据中的所有轨迹
        for expert_type in ['strict', 'venture', 'incorrect']:
            if expert_type in self.expert_data:
                for i in range(len(self.expert_data[expert_type]['obs'])):
                    # 提取单个轨迹
                    trajectory = {
                        'obs': self.expert_data[expert_type]['obs'][i],
                        'acts': self.expert_data[expert_type]['acts'][i],
                        'lengths': self.expert_data[expert_type]['lengths'][i],
                        'infos': self.expert_data[expert_type]['infos'][i] if 'infos' in self.expert_data[expert_type] else []
                    }
                    
                    # 生成soft trajectory
                    soft_trajectory = self.generate_soft_trajectory(expert_type, trajectory)
                    soft_trajectories[expert_type].append(soft_trajectory)
        
        return soft_trajectories

# 扩展ExpertDataset类，支持soft expert trajectory sampling
class SoftExpertDataset(torch.utils.data.Dataset):
    def __init__(self, original_trajectories, num_trajectories=10, ratios=(0.5, 0.3, 0.2)):
        """
        初始化SoftExpertDataset
        
        Args:
            original_trajectories: 原始轨迹数据（从缓存加载的格式）
            num_trajectories: 轨迹数量
            ratios: 不同专家类型的比例
        """
        from a2c_ppo_acktr.algo.gail import subset_parts_by_ratio_and_count
        
        # 首先使用原始轨迹结构调用subset_parts_by_ratio_and_count
        all_subsets = subset_parts_by_ratio_and_count(original_trajectories, ratios, int(num_trajectories / ratios[0]), num_trajectories)
        
        self.trajectories = {
            'strict': {},
            'venture': {},
            'incorrect': {}
        }
        
        # 初始化SoftExpertSampler
        sampler = SoftExpertSampler(all_subsets, {})
        
        for subset_name in ["incorrect", "strict", "venture"]:
            subset_data = all_subsets[subset_name]
            
            idx = list(range(len(subset_data['obs'])))
            random.shuffle(idx)
            
            # 生成soft trajectories
            soft_trajectories = []
            for i in idx[:min(num_trajectories, len(subset_data['obs']))]:
                trajectory = {
                    'obs': subset_data['obs'][i],
                    'acts': subset_data['acts'][i],
                    'lengths': subset_data['lengths'][i],
                    'infos': subset_data['infos'][i] if 'infos' in subset_data else []
                }
                soft_trajectory = sampler.generate_soft_trajectory(subset_name, trajectory)
                soft_trajectories.append(soft_trajectory)
            
            # 处理数据格式，与原ExpertDataset保持一致
            if soft_trajectories:  # 检查是否有生成的软轨迹
                for k in ['obs', 'acts', 'lengths', 'infos']:
                    if k not in ['lengths', 'infos']:
                        samples = []
                        for traj in soft_trajectories:
                            tmp = torch.tensor(traj[k])
                            samples.append(tmp)
                        if samples:  # 检查samples列表是否为空
                            samples = torch.cat(samples, dim=0)
                            self.trajectories[subset_name][k] = samples
                        else:
                            self.trajectories[subset_name][k] = torch.empty(0)  # 空张量作为默认值
                    else:
                        self.trajectories[subset_name][k] = [traj[k] for traj in soft_trajectories]
                
                self.trajectories[subset_name]['length'] = sum(self.trajectories[subset_name]['lengths'])
            else:
                # 如果没有生成软轨迹，初始化空数据
                for k in ['obs', 'acts', 'lengths', 'infos']:
                    if k not in ['lengths', 'infos']:
                        self.trajectories[subset_name][k] = torch.empty(0)
                    else:
                        self.trajectories[subset_name][k] = []
                
                self.trajectories[subset_name]['length'] = 0
        
        self.length = sum(self.trajectories['strict']['lengths'])
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, i):
        # 与原ExpertDataset保持相同的数据结构
        # 检查数据是否为空，避免索引错误
        if self.length == 0 or len(self.trajectories["strict"]['obs']) == 0:
            raise IndexError("Dataset is empty")
        
        if i >= len(self.trajectories["strict"]['obs']):
            raise IndexError("Index out of range")
        
        strict_obs = self.trajectories["strict"]['obs'][i]
        strict_acts = torch.tensor([self.trajectories["strict"]['acts'][i]])
        
        # 检查venture数据是否为空
        if len(self.trajectories["venture"]['obs']) > 0:
            venture_idx = random.randint(0, len(self.trajectories["venture"]['obs']) - 1)
            venture_obs = self.trajectories["venture"]['obs'][venture_idx]
            venture_acts = torch.tensor([self.trajectories["venture"]['acts'][venture_idx]])
        else:
            # 如果venture数据为空，使用strict数据作为替代
            venture_obs = strict_obs
            venture_acts = strict_acts
        
        # 检查incorrect数据是否为空
        if len(self.trajectories["incorrect"]['obs']) > 0:
            incorrect_idx = random.randint(0, len(self.trajectories["incorrect"]['obs']) - 1)
            incorrect_obs = self.trajectories["incorrect"]['obs'][incorrect_idx]
            incorrect_acts = torch.tensor([self.trajectories["incorrect"]['acts'][incorrect_idx]])
        else:
            # 如果incorrect数据为空，使用strict数据作为替代
            incorrect_obs = strict_obs
            incorrect_acts = strict_acts
        
        return (strict_obs, strict_acts), (venture_obs, venture_acts), (incorrect_obs, incorrect_acts)

# 从dst_utils导入ExpertBPA类（需要确保dst_utils.py已正确实现）
from dst_utils import ExpertBPA