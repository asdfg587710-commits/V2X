import os
import sys
import json
import time
import shutil
import random
import argparse
from datetime import datetime

# Ensure stdout is line-buffered so prints appear promptly even when piped
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
import torch

from Environment import Environ
from agent import Agent
from gat_a2c_agent import GATA2CAgent


PAPER_EXACT_PROFILES = {
    'graphsage_ddqn': {
        'agent': {
            'learning_rate': 0.01,
            'learning_rate_minimum': 0.0005,
            'learning_rate_decay': 0.96,
            'learning_rate_decay_step': 500000,
            'target_q_update_step': 100,
            'discount': 0.5,
            'replay_memory_size': 1000000,
            'batch_size': 2000,
        },
        'env': {
            'fc': 2.0,
            'V2I_power_dB': 23.0,
            'V2V_power_dB': 23.0,
            'V2V_power_dB_List': [23, 10, 5],
            'demand_amount': 30.0,
            'V2V_limit': 0.05,
            'communication_range': 150.0,
            'update_time_train': 0.01,
            'update_time_test': 0.002,
            'update_time_asyn': 0.0002,
        },
    },
    'gat_a2c': {
        'agent': {
            'learning_rate': 0.005,
            'gamma': 0.5,
            'value_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5,
            'gat_heads': 8,
            'gat_hidden_dim': 32,
            'gat_dropout': 0.6,
            'a2c_hidden_dim': 256,
        },
        'env': {
            'fc': 2.0,
            'V2I_power_dB': 26.0,
            'V2V_power_dB': 23.0,
            'V2V_power_dB_List': [23, 10, 5],
            'demand_amount': 30.0,
            'V2V_limit': 0.1,
            'communication_range': 150.0,
            'update_time_train': 0.01,
            'update_time_test': 0.002,
            'update_time_asyn': 0.0002,
        },
    },
}


def get_lanes_and_map():
    up_lanes = [3.5 / 2, 3.5 / 2 + 3.5, 250 + 3.5 / 2, 250 + 3.5 + 3.5 / 2, 500 + 3.5 / 2, 500 + 3.5 + 3.5 / 2]
    down_lanes = [250 - 3.5 - 3.5 / 2, 250 - 3.5 / 2, 500 - 3.5 - 3.5 / 2, 500 - 3.5 / 2, 750 - 3.5 - 3.5 / 2, 750 - 3.5 / 2]
    left_lanes = [3.5 / 2, 3.5 / 2 + 3.5, 433 + 3.5 / 2, 433 + 3.5 + 3.5 / 2, 866 + 3.5 / 2, 866 + 3.5 + 3.5 / 2]
    right_lanes = [433 - 3.5 - 3.5 / 2, 433 - 3.5 / 2, 866 - 3.5 - 3.5 / 2, 866 - 3.5 / 2, 1299 - 3.5 - 3.5 / 2, 1299 - 3.5 / 2]
    width = 750
    height = 1299
    return down_lanes, up_lanes, left_lanes, right_lanes, width, height


def make_env(env_profile=None):
    down_lanes, up_lanes, left_lanes, right_lanes, width, height = get_lanes_and_map()
    env = Environ(down_lanes, up_lanes, left_lanes, right_lanes, width, height)
    if env_profile and hasattr(env, 'configure_experiment'):
        env.configure_experiment(env_profile)
    return env


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv_vector(path, values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    np.savetxt(path, arr, delimiter=',')


def save_csv_matrix(path, values):
    arr = np.asarray(values, dtype=np.float64)
    np.savetxt(path, arr, delimiter=',')


def copy_if_exists(src, dst):
    if os.path.exists(src):
        ensure_dir(os.path.dirname(dst))
        shutil.copy2(src, dst)
        return True
    return False


def evaluate_agent(agent, n_veh):
    if len(agent.env.vehicles) == 0:
        agent.env.new_random_game(n_veh)
    if hasattr(agent, 'reset_action_buffers') and getattr(agent, 'action_all_with_power', None) is not None:
        if agent.action_all_with_power.shape[0] != len(agent.env.vehicles):
            agent.reset_action_buffers(len(agent.env.vehicles))
    agent.training = False
    if hasattr(agent, 'GraphSAGE'):
        agent.GraphSAGE = False
    if hasattr(agent, 'initial_better_state') and hasattr(agent, 'G'):
        agent.initial_better_state(0, agent.GraphSAGE)
    mean_v2i, fail_percent = agent.test_environment()
    return float(mean_v2i), float(fail_percent)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_agent(architecture, env, agent_profile=None):
    cfg = {'profile': dict(agent_profile or {})}
    if architecture == 'graphsage_ddqn':
        return Agent(cfg, env)
    if architecture == 'gat_a2c':
        return GATA2CAgent(cfg, env)
    raise ValueError(f'Unknown architecture: {architecture}')


def evaluate_saved_model(architecture, mode_cfg, weight_dir, seed, n_veh, paper_profile=None, paper_eval=False):
    set_all_seeds(seed)
    env_profile = (paper_profile or {}).get('env', {})
    agent_profile = (paper_profile or {}).get('agent', {})

    env_eval = make_env(env_profile=env_profile)
    if hasattr(env_eval, 'set_reward_weighting'):
        env_eval.set_reward_weighting(**mode_cfg)
    agent_eval = create_agent(architecture, env_eval, agent_profile=agent_profile)
    if hasattr(agent_eval, 'load_weights'):
        agent_eval.load_weights(weight_dir)

    # Standard single-shot evaluation (default)
    if not paper_eval:
        mean_v2i, fail_percent = evaluate_agent(agent_eval, n_veh)
        return {'mean_v2i': float(mean_v2i), 'fail_percent': float(fail_percent), 'per_reset': None}

    # Paper‑style evaluation: 100 independent environment resets × 200 samples each
    per_reset_v2i = []
    per_reset_fail = []
    for r in range(100):
        # start a fresh random scenario for each reset
        env_eval.new_random_game(n_veh)
        mv, fp = evaluate_agent(agent_eval, n_veh)
        per_reset_v2i.append(float(mv))
        per_reset_fail.append(float(fp))

    return {
        'mean_v2i': float(np.mean(per_reset_v2i)),
        'fail_percent': float(np.mean(per_reset_fail)),
        'per_reset': {
            'v2i_rates': per_reset_v2i,
            'fail_percents': per_reset_fail
        }
    }


def parse_csv_list(text, cast_fn=str):
    return [cast_fn(x.strip()) for x in text.split(',') if x.strip()]


def summarize_list(values):
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {'count': 0}
    return {
        'count': int(arr.size),
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr))
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1000, help='Training steps per mode')
    parser.add_argument('--seed', type=int, default=123, help='Random seed')
    parser.add_argument('--repeats', type=int, default=3, help='Number of repeated runs per mode')
    parser.add_argument('--output_dir', type=str, default='experiments', help='Root output directory')
    parser.add_argument('--communication_range', type=float, default=150.0, help='R for node-degree density')
    parser.add_argument('--k', type=float, default=5.0, help='Sigmoid k')
    parser.add_argument('--rho0', type=float, default=0.5, help='Sigmoid rho0')
    parser.add_argument('--a', type=float, default=0.6, help='Linear a')
    parser.add_argument('--b', type=float, default=0.2, help='Linear b')
    parser.add_argument('--lambda_fixed', type=float, default=0.3, help='Fixed lambda')
    parser.add_argument('--learn_weight_lr', type=float, default=0.005, help='Learned-weight learning rate')
    parser.add_argument('--learn_weight_min', type=float, default=0.1, help='Learned-weight min clamp')
    parser.add_argument('--learn_weight_max', type=float, default=0.9, help='Learned-weight max clamp')
    parser.add_argument('--modes', type=str, default='fixed,adaptive_sigmoid,adaptive_linear,learned',
                        help='Comma-separated modes to run')
    parser.add_argument('--architectures', type=str, default='graphsage_ddqn,gat_a2c',
                        help='Comma-separated architectures: graphsage_ddqn,gat_a2c')
    parser.add_argument('--vehicle_counts', type=str, default='20',
                        help='Comma-separated vehicle counts. Example: 40,60,80,100')
    parser.add_argument('--paper_exact', action='store_true',
                        help='Use architecture-specific paper exact profile overrides')
    parser.add_argument('--reset_every', type=int, default=0,
                        help='Reset environment during training every N steps (0 = disabled)')
    parser.add_argument('--save_interval', type=int, default=200,
                        help='Checkpoint save interval (steps). Use larger value to reduce I/O frequency.')
    parser.add_argument('--randomize_seeds', action='store_true',
                        help='Use a random seed for each run instead of seed+run_idx')
    parser.add_argument('--paper_eval', action='store_true',
                        help='Run paper-style evaluation: 100 env resets × 200 samples per reset')
    args = parser.parse_args()

    set_all_seeds(args.seed)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_root = os.path.join(args.output_dir, f'density_compare_{timestamp}')
    ensure_dir(exp_root)

    system_info = {
        'python': sys.version,
        'torch_version': torch.__version__,
        'torch_cuda_available': torch.cuda.is_available(),
        'torch_cuda_device_count': torch.cuda.device_count(),
        'seed': args.seed,
        'steps': args.steps,
        'repeats': args.repeats,
        'reset_every': int(args.reset_every),
        'randomize_seeds': bool(args.randomize_seeds),
        'architectures': args.architectures,
        'vehicle_counts': args.vehicle_counts,
        'paper_exact': bool(args.paper_exact)
    }
    save_json(os.path.join(exp_root, 'system_info.json'), system_info)

    modes = [
        {
            'name': 'fixed',
            'reward_weight_cfg': {
                'mode': 'fixed',
                'density_method': 'node_degree',
                'weight_function': 'sigmoid',
                'lambda_fixed': args.lambda_fixed,
                'communication_range': args.communication_range,
                'k': args.k,
                'rho0': args.rho0,
                'a': args.a,
                'b': args.b
            }
        },
        {
            'name': 'adaptive_sigmoid',
            'reward_weight_cfg': {
                'mode': 'adaptive',
                'density_method': 'node_degree',
                'weight_function': 'sigmoid',
                'lambda_fixed': args.lambda_fixed,
                'communication_range': args.communication_range,
                'k': args.k,
                'rho0': args.rho0,
                'a': args.a,
                'b': args.b
            }
        },
        {
            'name': 'adaptive_linear',
            'reward_weight_cfg': {
                'mode': 'adaptive',
                'density_method': 'node_degree',
                'weight_function': 'linear',
                'lambda_fixed': args.lambda_fixed,
                'communication_range': args.communication_range,
                'k': args.k,
                'rho0': args.rho0,
                'a': args.a,
                'b': args.b
            }
        },
        {
            'name': 'learned',
            'reward_weight_cfg': {
                'mode': 'learned',
                'density_method': 'node_degree',
                'weight_function': 'sigmoid',
                'lambda_fixed': args.lambda_fixed,
                'communication_range': args.communication_range,
                'k': args.k,
                'rho0': args.rho0,
                'a': args.a,
                'b': args.b,
                'learn_weight_lr': args.learn_weight_lr,
                'learn_weight_min': args.learn_weight_min,
                'learn_weight_max': args.learn_weight_max
            }
        }
    ]

    requested_modes = set([m.strip() for m in args.modes.split(',') if m.strip()])
    modes = [m for m in modes if m['name'] in requested_modes]
    if len(modes) == 0:
        raise ValueError('No valid modes selected. Use --modes with any of: fixed,adaptive_sigmoid,adaptive_linear,learned')

    architectures = parse_csv_list(args.architectures, str)
    valid_arch = {'graphsage_ddqn', 'gat_a2c'}
    architectures = [a for a in architectures if a in valid_arch]
    if len(architectures) == 0:
        raise ValueError('No valid architecture selected. Use --architectures with graphsage_ddqn,gat_a2c')

    vehicle_counts = parse_csv_list(args.vehicle_counts, int)
    if len(vehicle_counts) == 0:
        raise ValueError('No valid vehicle count selected. Use --vehicle_counts with values like 40,60,80,100')

    results = []
    detailed_rows = []

    for architecture in architectures:
        arch_dir = os.path.join(exp_root, architecture)
        ensure_dir(arch_dir)
        for n_veh in vehicle_counts:
            veh_dir = os.path.join(arch_dir, f'veh_{n_veh}')
            ensure_dir(veh_dir)
            for mode in modes:
                mode_name = mode['name']
                mode_dir = os.path.join(veh_dir, mode_name)
                ensure_dir(mode_dir)

                save_json(os.path.join(mode_dir, 'config.json'), {
                    'architecture': architecture,
                    'vehicle_count': int(n_veh),
                    'mode': mode
                })
                mode_run_rows = []
                for run_idx in range(args.repeats):
                    if args.randomize_seeds:
                        run_seed = random.randint(0, 2**31 - 1)
                    else:
                        run_seed = args.seed + run_idx
                    run_name = f'run_{run_idx + 1:02d}'
                    run_dir = os.path.join(mode_dir, run_name)
                    weights_dir = os.path.join(run_dir, 'weights')
                    raw_dir = os.path.join(run_dir, 'raw')
                    ensure_dir(run_dir)
                    ensure_dir(weights_dir)
                    ensure_dir(raw_dir)

                    save_json(os.path.join(run_dir, 'run_config.json'), {
                        'architecture': architecture,
                        'vehicle_count': int(n_veh),
                        'mode': mode_name,
                        'run': run_name,
                        'seed': run_seed,
                        'steps': int(args.steps),
                        'reset_every': int(args.reset_every),
                        'reward_weight_cfg': mode['reward_weight_cfg']
                    })

                    print(f"\n===== Running architecture: {architecture} | veh={n_veh} | mode: {mode_name} | {run_name} | seed={run_seed} =====")
                    set_all_seeds(run_seed)
                    paper_profile = PAPER_EXACT_PROFILES.get(architecture, {}) if args.paper_exact else {}
                    env_profile = paper_profile.get('env', {})
                    agent_profile = dict(paper_profile.get('agent', {}) if args.paper_exact else {})
                    # respect CLI --save_interval so agents mirror the requested checkpoint cadence
                    agent_profile['save_interval'] = int(args.save_interval)

                    env = make_env(env_profile=env_profile)
                    agent = create_agent(architecture, env, agent_profile=agent_profile)
                    # mark run_dir on agent so it can mirror periodic checkpoints into the experiment folder
                    agent.run_dir = run_dir

                    run_reward_cfg = dict(mode['reward_weight_cfg'])
                    if args.paper_exact and 'communication_range' in env_profile:
                        run_reward_cfg['communication_range'] = float(env_profile['communication_range'])
                    if args.paper_exact and architecture == 'gat_a2c' and mode_name == 'fixed':
                        run_reward_cfg['lambda_fixed'] = 0.3

                    train_start = time.time()
                    agent.train(max_steps=args.steps, reward_weight_cfg=run_reward_cfg, n_veh=n_veh, reset_every=(int(args.reset_every) if int(args.reset_every) > 0 else None))
                    train_seconds = time.time() - train_start

                    if hasattr(agent, 'save_weights'):
                        agent.save_weights(weights_dir)

                    copied = {
                        'dqn_weights': os.path.exists(os.path.join(weights_dir, 'dqn_weights.h5')),
                        'gnn_weights': os.path.exists(os.path.join(weights_dir, 'GNN_weights.h5')),
                        'gat_weights': os.path.exists(os.path.join(weights_dir, 'gat_weights.pt')),
                        'a2c_weights': os.path.exists(os.path.join(weights_dir, 'a2c_weights.pt')),
                        'reward_weight_state': os.path.exists(os.path.join(weights_dir, 'reward_weight_state.json'))
                    }

                    reward_state = None
                    reward_state_path = os.path.join(weights_dir, 'reward_weight_state.json')
                    if os.path.exists(reward_state_path):
                        with open(reward_state_path, 'r', encoding='utf-8') as f:
                            reward_state = json.load(f)

                    # Evaluate by reloading saved weights into a fresh env/agent
                    test_start = time.time()
                    eval_result = evaluate_saved_model(
                        architecture,
                        run_reward_cfg,
                        weights_dir,
                        run_seed,
                        int(n_veh),
                        paper_profile=paper_profile,
                        paper_eval=bool(args.paper_eval)
                    )
                    test_seconds = time.time() - test_start

                    mean_v2i = float(eval_result.get('mean_v2i', float('nan')))
                    fail_percent = float(eval_result.get('fail_percent', float('nan')))

                    # If paper-style evaluation was requested, persist per-reset traces
                    if args.paper_eval and eval_result.get('per_reset') is not None:
                        per_v2i = eval_result['per_reset'].get('v2i_rates', [])
                        per_fail = eval_result['per_reset'].get('fail_percents', [])
                        if len(per_v2i) > 0:
                            save_csv_vector(os.path.join(raw_dir, 'paper_per_reset_v2i_rates.csv'), per_v2i)
                            np.save(os.path.join(raw_dir, 'paper_per_reset_v2i_rates.npy'), np.asarray(per_v2i, dtype=np.float64))
                        if len(per_fail) > 0:
                            save_csv_vector(os.path.join(raw_dir, 'paper_per_reset_fail_percents.csv'), per_fail)
                            np.save(os.path.join(raw_dir, 'paper_per_reset_fail_percents.npy'), np.asarray(per_fail, dtype=np.float64))

                    row = {
                        'architecture': architecture,
                        'vehicle_count': int(n_veh),
                        'mode': mode_name,
                        'run': run_name,
                        'seed': run_seed,
                        'train_seconds': round(train_seconds, 4),
                        'test_seconds': round(test_seconds, 4),
                        'paper_exact': bool(args.paper_exact),
                        'mean_v2i_rate': mean_v2i,
                        'fail_percent': fail_percent,
                        'copied_files': copied,
                        'reward_weight_state': reward_state
                    }

                    dqn_like_loss = getattr(agent, 'dqn_loss_history', [])
                    graph_like_loss = []
                    if hasattr(agent, 'G') and hasattr(agent.G, 'loss'):
                        graph_like_loss = agent.G.loss
                    elif hasattr(agent, 'graph_loss_history'):
                        graph_like_loss = agent.graph_loss_history

                    diagnostics = {
                        'architecture': architecture,
                        'vehicle_count': int(n_veh),
                        'density_weighting': {
                            'mode': env.adaptive_weight_mode,
                            'density_method': env.density_method,
                            'weight_function': env.weight_function,
                            'communication_range': float(env.communication_range),
                            'last_density': None if env.last_density is None else float(np.asarray(env.last_density)),
                            'last_weight': None if env.last_weight is None else float(np.asarray(env.last_weight)),
                            'training_reward_snapshots': env.training_reward_snapshots[-100:]
                        },
                        'training_rewards': {
                            'trace_count': int(env.training_trace_count),
                            'mean_v2i_reward_norm': float(env.training_v2i_reward_sum / max(env.training_trace_count, 1)),
                            'mean_v2v_reward_norm': float(env.training_v2v_reward_sum / max(env.training_trace_count, 1)),
                            'mean_combined_reward': float(env.training_combined_reward_sum / max(env.training_trace_count, 1)),
                            'last_v2i_reward_norm': env.last_v2i_reward_norm,
                            'last_v2v_reward_norm': env.last_v2v_reward_norm,
                            'last_train_reward': env.last_train_reward
                        },
                        'loss': {
                            'primary_loss_summary': summarize_list(dqn_like_loss),
                            'graph_loss_summary': summarize_list(graph_like_loss),
                            'policy_loss_summary': summarize_list(getattr(agent, 'policy_loss_history', [])),
                            'value_loss_summary': summarize_list(getattr(agent, 'value_loss_history', [])),
                            'entropy_summary': summarize_list(getattr(agent, 'entropy_history', []))
                        },
                        'v2x': {
                            'last_v2i_rate_summary': summarize_list(env.last_v2i_rate_vector),
                            'last_v2v_rate_summary': summarize_list(env.last_v2v_rate_matrix),
                            'last_v2i_reward_grid_summary': summarize_list(env.last_v2i_reward_list),
                            'last_v2v_reward_grid_summary': summarize_list(env.last_v2v_reward_list)
                        }
                    }

                    if len(dqn_like_loss) > 0:
                        np.savetxt(os.path.join(run_dir, 'primary_loss_history.csv'), np.asarray(dqn_like_loss, dtype=np.float64), delimiter=',')
                    if len(graph_like_loss) > 0:
                        np.savetxt(os.path.join(run_dir, 'graph_loss_history.csv'), np.asarray(graph_like_loss, dtype=np.float64), delimiter=',')
                    if len(getattr(agent, 'policy_loss_history', [])) > 0:
                        np.savetxt(os.path.join(run_dir, 'policy_loss_history.csv'), np.asarray(agent.policy_loss_history, dtype=np.float64), delimiter=',')
                    if len(getattr(agent, 'value_loss_history', [])) > 0:
                        np.savetxt(os.path.join(run_dir, 'value_loss_history.csv'), np.asarray(agent.value_loss_history, dtype=np.float64), delimiter=',')
                    if len(getattr(agent, 'entropy_history', [])) > 0:
                        np.savetxt(os.path.join(run_dir, 'entropy_history.csv'), np.asarray(agent.entropy_history, dtype=np.float64), delimiter=',')

                    # Save raw data artifacts for detailed analysis/reporting.
                    if env.last_v2i_rate_vector is not None:
                        save_csv_vector(os.path.join(raw_dir, 'last_v2i_rate_vector.csv'), env.last_v2i_rate_vector)
                        np.save(os.path.join(raw_dir, 'last_v2i_rate_vector.npy'), np.asarray(env.last_v2i_rate_vector, dtype=np.float64))
                    if env.last_v2v_rate_matrix is not None:
                        save_csv_matrix(os.path.join(raw_dir, 'last_v2v_rate_matrix.csv'), env.last_v2v_rate_matrix)
                        np.save(os.path.join(raw_dir, 'last_v2v_rate_matrix.npy'), np.asarray(env.last_v2v_rate_matrix, dtype=np.float64))
                    if env.last_v2i_reward_list is not None:
                        save_csv_vector(os.path.join(raw_dir, 'last_v2i_reward_list.csv'), env.last_v2i_reward_list)
                        np.save(os.path.join(raw_dir, 'last_v2i_reward_list.npy'), np.asarray(env.last_v2i_reward_list, dtype=np.float64))
                    if env.last_v2v_reward_list is not None:
                        save_csv_vector(os.path.join(raw_dir, 'last_v2v_reward_list.csv'), env.last_v2v_reward_list)
                        np.save(os.path.join(raw_dir, 'last_v2v_reward_list.npy'), np.asarray(env.last_v2v_reward_list, dtype=np.float64))
                    if len(env.training_reward_snapshots) > 0:
                        save_json(os.path.join(raw_dir, 'training_reward_snapshots.json'), env.training_reward_snapshots)

                    save_json(os.path.join(raw_dir, 'scalar_trace.json'), {
                        'architecture': architecture,
                        'vehicle_count': int(n_veh),
                        'training_trace_count': int(env.training_trace_count),
                        'training_v2i_reward_sum': float(env.training_v2i_reward_sum),
                        'training_v2v_reward_sum': float(env.training_v2v_reward_sum),
                        'training_combined_reward_sum': float(env.training_combined_reward_sum),
                        'last_density': None if env.last_density is None else float(np.asarray(env.last_density)),
                        'last_weight': None if env.last_weight is None else float(np.asarray(env.last_weight)),
                        'last_v2i_reward_norm': env.last_v2i_reward_norm,
                        'last_v2v_reward_norm': env.last_v2v_reward_norm,
                        'last_train_reward': env.last_train_reward,
                        'eval_mean_v2i_rate': mean_v2i,
                        'eval_fail_percent': fail_percent
                    })

                    save_json(os.path.join(run_dir, 'diagnostics.json'), diagnostics)
                    save_json(os.path.join(run_dir, 'metrics.json'), row)

                    # --- duplicate key artifacts with a clear, searchable filename ---
                    named_dir = os.path.join(exp_root, 'named_results')
                    ensure_dir(named_dir)
                    base_name = f"{architecture}_{mode_name}_veh{n_veh}_{run_name}"

                    # copy weight files (if present)
                    weight_files = {
                        'dqn_weights.h5': f"{base_name}_dqn_weights.h5",
                        'GNN_weights.h5': f"{base_name}_GNN_weights.h5",
                        'gat_weights.pt': f"{base_name}_gat_weights.pt",
                        'a2c_weights.pt': f"{base_name}_a2c_weights.pt",
                        'reward_weight_state.json': f"{base_name}_reward_weight_state.json",
                    }
                    for src_name, target_name in weight_files.items():
                        src = os.path.join(weights_dir, src_name)
                        if os.path.exists(src):
                            shutil.copy2(src, os.path.join(named_dir, target_name))

                    # copy run-level JSONs
                    shutil.copy2(os.path.join(run_dir, 'metrics.json'), os.path.join(named_dir, f"{base_name}_metrics.json"))
                    shutil.copy2(os.path.join(run_dir, 'diagnostics.json'), os.path.join(named_dir, f"{base_name}_diagnostics.json"))

                    # copy any paper-eval per-reset traces if present
                    per_v2i_csv = os.path.join(raw_dir, 'paper_per_reset_v2i_rates.csv')
                    per_fail_csv = os.path.join(raw_dir, 'paper_per_reset_fail_percents.csv')
                    if os.path.exists(per_v2i_csv):
                        shutil.copy2(per_v2i_csv, os.path.join(named_dir, f"{base_name}_paper_per_reset_v2i_rates.csv"))
                    if os.path.exists(per_fail_csv):
                        shutil.copy2(per_fail_csv, os.path.join(named_dir, f"{base_name}_paper_per_reset_fail_percents.csv"))

                    mode_run_rows.append(row)
                    detailed_rows.append(row)

                v2i_arr = np.asarray([r['mean_v2i_rate'] for r in mode_run_rows], dtype=np.float64)
                fail_arr = np.asarray([r['fail_percent'] for r in mode_run_rows], dtype=np.float64)
                train_arr = np.asarray([r['train_seconds'] for r in mode_run_rows], dtype=np.float64)
                test_arr = np.asarray([r['test_seconds'] for r in mode_run_rows], dtype=np.float64)

                mode_result = {
                    'architecture': architecture,
                    'vehicle_count': int(n_veh),
                    'mode': mode_name,
                    'repeats': int(args.repeats),
                    'mean_v2i_rate_mean': float(np.mean(v2i_arr)),
                    'mean_v2i_rate_std': float(np.std(v2i_arr)),
                    'fail_percent_mean': float(np.mean(fail_arr)),
                    'fail_percent_std': float(np.std(fail_arr)),
                    'train_seconds_mean': float(np.mean(train_arr)),
                    'test_seconds_mean': float(np.mean(test_arr)),
                    'runs': mode_run_rows
                }
                save_json(os.path.join(mode_dir, 'mode_summary.json'), mode_result)
                results.append(mode_result)

    summary_csv = os.path.join(exp_root, 'summary.csv')
    with open(summary_csv, 'w', encoding='utf-8') as f:
        f.write('architecture,vehicle_count,mode,repeats,train_seconds_mean,test_seconds_mean,mean_v2i_rate_mean,mean_v2i_rate_std,fail_percent_mean,fail_percent_std\n')
        for row in results:
            f.write(f"{row['architecture']},{row['vehicle_count']},{row['mode']},{row['repeats']},{row['train_seconds_mean']},{row['test_seconds_mean']},{row['mean_v2i_rate_mean']},{row['mean_v2i_rate_std']},{row['fail_percent_mean']},{row['fail_percent_std']}\n")

    runs_csv = os.path.join(exp_root, 'all_runs.csv')
    with open(runs_csv, 'w', encoding='utf-8') as f:
        f.write('architecture,vehicle_count,mode,run,seed,train_seconds,test_seconds,mean_v2i_rate,fail_percent\n')
        for row in detailed_rows:
            f.write(f"{row['architecture']},{row['vehicle_count']},{row['mode']},{row['run']},{row['seed']},{row['train_seconds']},{row['test_seconds']},{row['mean_v2i_rate']},{row['fail_percent']}\n")

    best_v2i = max(results, key=lambda x: x['mean_v2i_rate_mean'])
    best_fail = min(results, key=lambda x: x['fail_percent_mean'])
    compare = {
        'results': results,
        'best_mean_v2i_rate': {
            'architecture': best_v2i['architecture'],
            'vehicle_count': best_v2i['vehicle_count'],
            'mode': best_v2i['mode']
        },
        'best_fail_percent': {
            'architecture': best_fail['architecture'],
            'vehicle_count': best_fail['vehicle_count'],
            'mode': best_fail['mode']
        },
        'total_train_seconds': round(sum(x['train_seconds_mean'] * x['repeats'] for x in results), 4),
        'total_test_seconds': round(sum(x['test_seconds_mean'] * x['repeats'] for x in results), 4)
    }
    save_json(os.path.join(exp_root, 'comparison.json'), compare)

    print('\n===== Experiment Completed =====')
    print('Output:', exp_root)
    print('Summary CSV:', summary_csv)
    print('Best V2I:', best_v2i['architecture'], best_v2i['vehicle_count'], best_v2i['mode'])
    print('Best Fail:', best_fail['architecture'], best_fail['vehicle_count'], best_fail['mode'])


if __name__ == '__main__':
    main()
