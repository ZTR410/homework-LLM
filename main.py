import os
import json
import pickle
import datetime
import torch

# 显式创建CUDA上下文，确保在所有CUDA操作之前执行
if torch.cuda.is_available():
    torch.cuda.init()
    # 设置默认CUDA设备
    torch.cuda.set_device(torch.cuda.device(0))

from a2c_ppo_acktr import algo, utils
from a2c_ppo_acktr.algo import gail
from a2c_ppo_acktr.arguments import get_args
from a2c_ppo_acktr.envs import VecNormalize
from a2c_ppo_acktr.model import Policy
from a2c_ppo_acktr.storage import RolloutStorage

from inference import infer_mistral, infer_llama, infer_gpt

from data_utils import *
from env import ENV
from expert_sampler import ExpertSampler


def main(config):

    TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Start Training: {TIMESTAMP}")

    # 移除get_args()调用，避免参数解析冲突
    # args = get_args()

    torch.manual_seed(config['training']['seed'])
    torch.cuda.manual_seed_all(config['training']['seed'])

    if config['training']['cuda'] and torch.cuda.is_available() and config['training']['cuda_deterministic']:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    torch.set_num_threads(1)
    device = torch.device("cuda" if config['training']['cuda'] else "cpu")
    # ！！！！！！！！！！！！！
    actor_critic = Policy(
        config['model']['OBS_DIM'],
        config['model']['ACT_DIM'],
        base_kwargs={'recurrent': False})
    actor_critic.to(device)

    agent = algo.PPO(
        actor_critic,
        config['training']['clip_param'],
        config['training']['ppo_epoch'],
        config['training']['num_mini_batch'],
        config['training']['value_loss_coef'],
        config['training']['entropy_coef'],
        lr=config['training']['lr'],
        eps=config['training']['eps'],
        max_grad_norm=config['training']['max_grad_norm'])

    if config['training']['gail']:
        discr = gail.Discriminator(
            config['model']['OBS_DIM']+1, 100,
            config['training']['trajs_ratios'], config['training']['temp'], 
            device)

        set_seed(config['training']['seed'])
        cache_file = config['paths']['cache_file'].format(
            dataset_split=config['dataset']['dataset_split'],
            dataset_type=config['dataset']['dataset_type'],
            expert_llm = config['training']['expert_llm'].split("/")[-1]
        )
        
        # # 创建专家采样器
        # expert_sampler = ExpertSampler(
        #     temperature=config['training']['temp'],
        #     k=5  # 计算稳定性得分时考虑的最近时间步数
        # )
        
        # 生成与gen_exp_trajs.py完全相同格式的缓存键
        # 注意：在Windows系统上，os.path.join()会生成反斜杠路径
        # 而split("/")不会分割反斜杠，所以会返回完整路径作为第一个元素
        expert_file_path = os.path.join("data", config['dataset']['dataset_type'], f"d{config['dataset']['dataset_split']}_expert_{config['dataset']['dataset_type']}.json")
        # 这与gen_exp_trajs.py中的行为完全一致
        cache_key_prefix = expert_file_path.split("/")[-1].split(".")[0]
        
        # 生成软专家轨迹
        # 注意：这里需要使用与原始轨迹相同的数据结构
        # 为了保持兼容性，我们仍然从缓存中加载数据，但使用专家采样器生成软轨迹
        with open(cache_file, 'rb') as f:
            cached_results = pickle.load(f)
        
        # 获取原始轨迹数据结构
        cache_key = (cache_key_prefix, 
                     f"seed{config['training']['seed']}", f"n_sample{config['dataset']['n_sample']}", "expert", "formatted")
        original_trajectories = cached_results[cache_key]["trajectories"]
        
        # 生成与gen_exp_trajs.py相同格式的向量缓存键
        cache_key_vec = (cache_key_prefix, 
                         f"seed{config['training']['seed']}", f"n_sample{config['dataset']['n_sample']}", "expert", "vec")
        
        exp_cids = set([k.split("_")[0] for k in cached_results[cache_key_vec].keys()])
    
        # 使用SoftExpertDataset替代ExpertDataset，直接传递原始轨迹
        # SoftExpertDataset内部会处理软专家轨迹的生成
        from expert_sampler import SoftExpertDataset
        
        # 动态获取实际的专家轨迹数量，而不是使用硬编码的数值
        actual_trajectories_count = len(original_trajectories.get('obs', []))
        num_trajectories = min(actual_trajectories_count, config['training']['num_trajectories'])
        
        expert_dataset = SoftExpertDataset(
            original_trajectories,
            num_trajectories=num_trajectories,
            ratios=config['training']["trajs_ratios"])
        
        drop_last = len(expert_dataset) > config['training']['gail_batch_size']
        gail_bs = min([len(expert_dataset), config['training']['gail_batch_size']])
# ！！！！！！！！！！！！！
        gail_train_loader = torch.utils.data.DataLoader(
            dataset=expert_dataset,
            batch_size=gail_bs,
            shuffle=True,
            drop_last=drop_last)

    normalizer = VecNormalize((config['model']['OBS_DIM'],),norm_obs=config['training']['norm_obs'])
    # 生成与gen_exp_trajs.py完全相同格式的环境缓存键
    # 注意：在gen_exp_trajs.py中，环境缓存键是基于专家文件路径生成的
    # 而不是基于环境文件路径生成的
    cache_key_env = (cache_key_prefix, 
                     f"seed{config['training']['seed']}", f"n_sample{config['dataset']['n_sample']}", "env", "vec")
    env = ENV(normalizer, config['training']['seed'], cache_file, cache_key_env, exp_cids)

    num_iteration = config['training']['num_iteration']
    num_step = config['training']['num_steps']
    total_num_steps = []
    # ！！！！！！！！！！！！！！！！！
    for j in range(num_iteration):

        obs = env.reset()

        rollouts = RolloutStorage(num_step, config['training']['num_processes'],
                                (config['model']['OBS_DIM'],), config['model']['ACT_DIM'],
                                actor_critic.recurrent_hidden_state_size)

        rollouts.obs[0].copy_(obs)
        rollouts.to(device)


        if config['training']['use_linear_lr_decay']:
            utils.update_linear_schedule(
                agent.optimizer, j, num_iteration,
                agent.optimizer.lr if config['training']['algo'] == "acktr" else config['training']['lr'])

        for step in range(num_step):
          
            with torch.no_grad():

                value, action, action_log_prob, recurrent_hidden_states = actor_critic.act(
                    rollouts.obs[step], rollouts.recurrent_hidden_states[step],
                    rollouts.masks[step]) 

            obs, reward, done, infos = env.step(action)


            masks = torch.FloatTensor(
                [[0.0] if done_ else [1.0] for done_ in done])
            bad_masks = torch.FloatTensor(
                [[0.0] if 'bad_transition' in info.keys() else [1.0]
                 for info in infos])

            rollouts.insert(obs, recurrent_hidden_states, action,
                            action_log_prob, value, reward, masks, bad_masks)
            
            
            if done[0]:
                obs = env.reset()
                rollouts.obs[rollouts.step].copy_(obs)


        with torch.no_grad():
            next_value = actor_critic.get_value(
                rollouts.obs[-1], rollouts.recurrent_hidden_states[-1],
                rollouts.masks[-1]).detach()

        if config['training']['lr']:
            if j >= config['training']["num_warmup_iteration"]:
                normalizer.eval() 

            gail_epoch = config['training']["gail_epoch"]
            if j < config['training']["num_warmup_iteration"]:
                gail_epoch = config['training']["gail_warm_up_epoch"]
            for _ in range(gail_epoch):
                discr.update(gail_train_loader, rollouts,
                             normalizer._obfilt)

            for step in range(num_step):
                rollouts.rewards[step] = discr.predict_reward(
                    rollouts.obs[step], rollouts.actions[step], config['training']['gamma'],
                    rollouts.masks[step])

        rollouts.compute_returns(next_value, config['training']['use_gae'], config['training']['gamma'],
                                 config['training']['gae_lambda'], config['training']['use_proper_time_limits'])

        agent.num_mini_batch = config['training']['num_mini_batch']
# ！！！！！！！！！！！！！！！！！！！！
        agent.update(rollouts)
        total_num_steps.append(num_step)

        if (j % config['training']['save_interval'] == 0 
                or j == num_iteration - 1 and j != 0) and config['paths']['save_dir'] != "":
            mode_save_dir = config['paths']['save_dir'].format(
                expert_llm = config['training']['expert_llm'].split("/")[-1],
            )
            model_save_path = os.path.join(mode_save_dir, config['training']['model_type'],config['dataset']['dataset_type'],f"d{config['dataset']['dataset_split']}",str(TIMESTAMP))
        
            cache_key_save = (f"d{config['dataset']['dataset_split']}_expert_{config['dataset']['dataset_type']}", 
                             f"seed{config['training']['seed']}", f"n_sample{config['dataset']['n_sample']}", "expert", f"iteration{j}")
            save_prefix = "_".join(cache_key_save)
            try:
                os.makedirs(model_save_path)
            except OSError:
                pass

            torch.save([
                actor_critic,
                getattr(normalizer, 'obs_rms', None)
            ], os.path.join(model_save_path, save_prefix + ".pt"))

        if j==num_iteration-1:

            obs_rms = normalizer.obs_rms

            test_data_path = config['paths']["test_data_vec_path"].format(
                dataset_type=config['dataset']['dataset_type'],
                dataset_split=config['dataset']['dataset_split']
            )
            
            save_path = config['paths']['save_path'].format(
                dataset_split=config['dataset']['dataset_split'],
                dataset_type=config['dataset']['dataset_type'],
                model_type = config['training']['model_type'],
                TIMESTAMP=TIMESTAMP,
                expert_llm = config['training']['expert_llm'].split("/")[-1],
            )
            save_dir = "/".join(save_path.split("/")[:-1])
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            print("Save path: {}".format(save_path))
            
            cache_key_env = (f"d{config['dataset']['dataset_split']}_test_{config['dataset']['dataset_type']}", 
                    f"seed{config['dataset']['dataset_split']}", "eval_vec")
            
            num_processes = 1

            print("agent has finished")
            print("\n=== Inference Parameters ===")
            print(f"test_data_path: {test_data_path}")
            print(f"save_path: {save_path}")
            print(f"cache_key_env: {cache_key_env}")
            print(f"actor_critic: {type(actor_critic).__name__}")
            print(f"obs_rms: {type(obs_rms).__name__ if obs_rms else None}")
            print(f"seed: {config['training']['seed']}")
            print(f"num_processes: {num_processes}")
            print(f"device: {device}")
            print(f"model_id: {config['training']['expert_llm']}")
            print(f"norm_obs: {config['training']['norm_obs']}")
            print("============================\n")
            
            if "mistral" in config['training']['expert_llm'].lower():
                print("Calling infer_mistral...")
                infer_mistral(test_data_path, save_path, cache_key_env,
                        actor_critic, obs_rms, config['training']['seed'], num_processes, device, model_id=config['training']['expert_llm'], norm_obs=config['training']['norm_obs'])
            elif "gpt" in config['training']['expert_llm'].lower():
                print("Calling infer_gpt...")
                infer_gpt(test_data_path, save_path, cache_key_env,
                        actor_critic, obs_rms, config['training']['seed'], num_processes, device, model_id=config['training']['expert_llm'], norm_obs=config['training']['norm_obs'])
            elif "llama" in config['training']['expert_llm'].lower():
                print("Calling infer_llama...")
                infer_llama(test_data_path, save_path, cache_key_env,
                        actor_critic, obs_rms, config['training']['seed'], num_processes, device, model_id=config['training']['expert_llm'], norm_obs=config['training']['norm_obs'])
            else:
                print(f"No inference function found for expert_llm: {config['training']['expert_llm']}")


if __name__ == "__main__":
    # 设置默认值或从命令行参数获取
    import argparse
    parser = argparse.ArgumentParser(description='Few-Shot Early Rumor Detection')
    parser.add_argument('--dataset', type=str, default='bostonbombings', help='Dataset name')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--llm_id', type=str, default='mistralai/Mistral-7B-Instruct-v0.1', help='LLM model ID')
    args = parser.parse_args()
    
    dataset_name = args.dataset
    seed = args.seed
    llm_id = args.llm_id
    config = {
        "model": {
        "OBS_DIM": 1024,
        "ACT_DIM": 2
        },
        "training": {
        "expert_llm": llm_id,
        "seed": seed,
        "num_iteration": 1000,
        "num_warmup_iteration": 10,
        "num_steps":200,
        "norm_obs":True,
        "algo": "ppo",
        "model_type": "gail-ppo",
        "gail": True,
        "gail_batch_size": 64,
        "gail_epoch": 5,
        "gail_warm_up_epoch": 10,
        "num_trajectories":50,
        "trajs_ratios":[0.7,0.15,0.15],
        "temp":0.05,
        "lr": 3e-4,
        "eps": 1e-5,
        "alpha": 0.99,
        "gamma": 0.99,
        "use_gae": True,
        "gae_lambda": 0.97,
        "entropy_coef": 0.01,
        "value_loss_coef": 0.5,
        "max_grad_norm": 0.5,
        "cuda": True,
        "cuda_deterministic": True,
        "num_processes": 1,
        "ppo_epoch": 4,
        "num_mini_batch": 4,
        "clip_param": 0.1,
        "save_interval": 1000,
        "use_linear_lr_decay": True,
        "use_proper_time_limits": False
    },
        "dataset": {
        "dataset_type": dataset_name,
        "dataset_split": seed,
        "n_sample": 50
        },
        "paths": {
        "cache_file": "data/d{dataset_split}_train_{dataset_type}_{expert_llm}.pkl",
        "save_dir": "trained_models/{expert_llm}",
        "test_data_vec_path": "data/d{dataset_split}_test_{dataset_type}_vec.pkl",
        "save_path": "results/{model_type}/{dataset_type}/d{dataset_split}_{dataset_type}_{model_type}_{expert_llm}_{TIMESTAMP}.pkl"
        }
    }

    json_formatted_str = json.dumps(config, indent=2)

    print(json_formatted_str)
    
    main(config)