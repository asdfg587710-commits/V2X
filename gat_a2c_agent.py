from __future__ import print_function, division
import os
import numpy as np
import torch
import torch.nn.functional as F

from Environment import *
from base import BaseModel
from gat_model import GATModel
from a2c_model import ActorCriticNet


class GATA2CAgent(BaseModel):
    def __init__(self, config, environment):
        config = config if isinstance(config, dict) else {}
        profile = config.get('profile', {}) if isinstance(config, dict) else {}

        self.weight_dir = 'weight'
        self.env = environment
        self.RB_number = int(getattr(self.env, 'n_RB', 20))
        self.num_vehicle = int(getattr(self.env, 'n_Veh', 20))
        self.num_links_per_vehicle = 3
        self.action_dim = self.RB_number * 3

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        gat_hidden_dim = int(profile.get('gat_hidden_dim', 32))
        gat_heads = int(profile.get('gat_heads', 4))
        gat_dropout = float(profile.get('gat_dropout', 0.0))
        self.gat = GATModel(in_features=60, hidden_features=gat_hidden_dim, out_features=20, num_heads=gat_heads, dropout=gat_dropout).to(self.device)

        a2c_hidden_dim = int(profile.get('a2c_hidden_dim', 256))
        self.actor_critic = ActorCriticNet(state_dim=102, action_dim=self.action_dim, hidden_dim=a2c_hidden_dim).to(self.device)

        self.learning_rate = float(profile.get('learning_rate', 3e-4))
        self.optimizer = torch.optim.Adam(
            list(self.gat.parameters()) + list(self.actor_critic.parameters()),
            lr=self.learning_rate,
        )

        self.training = True
        self.GraphSAGE = False
        self.gamma = float(profile.get('gamma', 0.99))
        self.value_coef = float(profile.get('value_coef', 0.5))
        self.entropy_coef = float(profile.get('entropy_coef', 0.01))
        self.max_grad_norm = float(profile.get('max_grad_norm', 0.5))

        self.policy_loss_history = []
        self.value_loss_history = []
        self.entropy_history = []
        self.total_loss_history = []
        self.dqn_loss_history = []
        self.graph_loss_history = []

        self.reset_action_buffers(self.num_vehicle)

    def reset_action_buffers(self, n_vehicle):
        self.num_vehicle = int(n_vehicle)
        self.action_all_with_power = np.zeros((self.num_vehicle, self.num_links_per_vehicle, 2), dtype='int32')
        self.action_all_with_power_training = np.zeros((self.num_vehicle, self.num_links_per_vehicle, 2), dtype='int32')

    def _safe_torch_load(self, path):
        try:
            return torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            return torch.load(path, map_location=self.device)

    def save_weights(self, weight_dir='weight'):
        os.makedirs(weight_dir, exist_ok=True)
        # atomic save for both GAT and A2C weights
        for name, state in (('gat_weights.pt', self.gat.state_dict()), ('a2c_weights.pt', self.actor_critic.state_dict())):
            path = os.path.join(weight_dir, name)
            tmp = f"{path}.tmp-{os.getpid()}"
            last_exc = None
            for i in range(5):
                try:
                    torch.save(state, tmp)
                    os.replace(tmp, path)
                    break
                except (OSError, RuntimeError) as e:
                    last_exc = e
                    try:
                        if os.path.exists(tmp):
                            os.remove(tmp)
                    except Exception:
                        pass
                    time.sleep(0.2 * (2 ** i))
            else:
                raise last_exc if last_exc is not None else RuntimeError(f"failed to save weights to {path}")
        if hasattr(self.env, 'save_reward_weight_state'):
            self.env.save_reward_weight_state(os.path.join(weight_dir, 'reward_weight_state.json'))

    def load_weights(self, weight_dir='weight'):
        gat_path = os.path.join(weight_dir, 'gat_weights.pt')
        a2c_path = os.path.join(weight_dir, 'a2c_weights.pt')
        if os.path.exists(gat_path):
            try:
                state = self._safe_torch_load(gat_path)
                self.gat.load_state_dict(state, strict=False)
            except Exception:
                print(f"[WARN] Skip loading non-PyTorch GAT weights: {gat_path}")
        if os.path.exists(a2c_path):
            try:
                state = self._safe_torch_load(a2c_path)
                self.actor_critic.load_state_dict(state, strict=False)
            except Exception:
                print(f"[WARN] Skip loading non-PyTorch A2C weights: {a2c_path}")
        reward_state = os.path.join(weight_dir, 'reward_weight_state.json')
        if hasattr(self.env, 'load_reward_weight_state') and os.path.exists(reward_state):
            self.env.load_reward_weight_state(reward_state)

    def _build_state_for_link(self, i, j):
        v2v_channel = (self.env.V2V_channels_with_fastfading[i, self.env.vehicles[i].destinations[j], :] - 80) / 60
        v2i_channel = (self.env.V2I_channels_with_fastfading[i, :] - 80) / 60
        v2v_interference = (-self.env.V2V_Interference_all[i, j, :] - 60) / 60
        nei_selection = np.zeros(self.RB_number)
        time_remaining = np.asarray([self.env.demand[i, j] / self.env.demand_amount])
        load_remaining = np.asarray([self.env.individual_time_limit[i, j] / self.env.V2V_limit])
        return np.concatenate((v2i_channel, v2v_interference, v2v_channel, nei_selection, time_remaining, load_remaining))

    def _build_all_link_states(self):
        n_veh = len(self.env.vehicles)
        states = np.zeros((n_veh * self.num_links_per_vehicle, 82), dtype=np.float32)
        for i in range(n_veh):
            for j in range(self.num_links_per_vehicle):
                states[self.num_links_per_vehicle * i + j] = self._build_state_for_link(i, j)
        return states

    def _build_link_adjacency(self):
        n_veh = len(self.env.vehicles)
        n_links = n_veh * self.num_links_per_vehicle
        adj = np.zeros((n_links, n_links), dtype=np.float32)

        if hasattr(self.env, 'Distance') and self.env.Distance is not None and np.asarray(self.env.Distance).shape == (n_veh, n_veh):
            distance = np.asarray(self.env.Distance)
        else:
            positions = np.array([complex(v.position[0], v.position[1]) for v in self.env.vehicles])
            distance = np.abs(positions[:, None] - positions[None, :])

        radius = float(getattr(self.env, 'communication_range', 100.0))
        connected = distance <= radius

        for veh_a in range(n_veh):
            idx_a_start = veh_a * self.num_links_per_vehicle
            idx_a_end = idx_a_start + self.num_links_per_vehicle
            for veh_b in range(n_veh):
                if connected[veh_a, veh_b]:
                    idx_b_start = veh_b * self.num_links_per_vehicle
                    idx_b_end = idx_b_start + self.num_links_per_vehicle
                    adj[idx_a_start:idx_a_end, idx_b_start:idx_b_end] = 1.0

        np.fill_diagonal(adj, 1.0)
        return adj

    def _forward_policy(self):
        states_np = self._build_all_link_states()
        adj_np = self._build_link_adjacency()

        states_t = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        node_feats_t = states_t[:, :60]
        adj_t = torch.as_tensor(adj_np, dtype=torch.float32, device=self.device)

        node_embed_t = self.gat(node_feats_t, adj_t)
        policy_state_t = torch.cat([node_embed_t, states_t], dim=1)
        logits_t, values_t = self.actor_critic(policy_state_t)
        return states_np, logits_t, values_t

    def _decode_actions_to_matrix(self, actions):
        action_mat = np.zeros((len(self.env.vehicles), self.num_links_per_vehicle, 2), dtype='int32')
        for link_idx, action in enumerate(actions):
            veh = link_idx // self.num_links_per_vehicle
            link = link_idx % self.num_links_per_vehicle
            action_mat[veh, link, 0] = int(action % self.RB_number)
            action_mat[veh, link, 1] = int(action // self.RB_number)
        return action_mat

    def train(self, max_steps=50001, reward_weight_cfg=None, n_veh=None, reset_every=None):
        if hasattr(self.env, 'set_reward_weighting'):
            if reward_weight_cfg is None:
                self.env.set_reward_weighting(mode='learned', density_method='node_degree', weight_function='sigmoid', lambda_fixed=0.3)
            else:
                self.env.set_reward_weighting(**reward_weight_cfg)

        vehicle_count = int(n_veh) if n_veh is not None else int(self.num_vehicle)
        self.env.new_random_game(vehicle_count)
        self.reset_action_buffers(len(self.env.vehicles))

        self.gat.train()
        self.actor_critic.train()
        self.training = True

        for step in range(max_steps):
            # paper-style optional reset every `reset_every` steps (if provided)
            if reset_every and reset_every > 0 and step > 0 and (step % reset_every) == 0:
                print(f'reset environment (train) at step {step}')
                self.env.new_random_game(vehicle_count)
                self.reset_action_buffers(len(self.env.vehicles))
            elif step % 2000 == 1 and step > 1:
                self.env.new_random_game(vehicle_count)
                self.reset_action_buffers(len(self.env.vehicles))

            _, logits_t, values_t = self._forward_policy()
            dist = torch.distributions.Categorical(logits=logits_t)
            action_t = dist.sample()
            log_prob_t = dist.log_prob(action_t)
            entropy_t = dist.entropy()

            actions_np = action_t.detach().cpu().numpy()
            rewards = []
            for link_idx, action in enumerate(actions_np):
                veh = link_idx // self.num_links_per_vehicle
                link = link_idx % self.num_links_per_vehicle
                self.action_all_with_power_training[veh, link, 0] = int(action % self.RB_number)
                self.action_all_with_power_training[veh, link, 1] = int(action // self.RB_number)
                reward = self.env.act_for_training(self.action_all_with_power_training, [veh, link])
                rewards.append(float(reward))

            rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            advantages_t = rewards_t - values_t.detach()

            policy_loss = -(log_prob_t * advantages_t).mean()
            value_loss = F.mse_loss(values_t, rewards_t)
            entropy_loss = entropy_t.mean()
            total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.gat.parameters()) + list(self.actor_critic.parameters()),
                self.max_grad_norm,
            )
            self.optimizer.step()

            self.policy_loss_history.append(float(policy_loss.item()))
            self.value_loss_history.append(float(value_loss.item()))
            self.entropy_history.append(float(entropy_loss.item()))
            self.total_loss_history.append(float(total_loss.item()))
            self.dqn_loss_history.append(float(total_loss.item()))

            if step % 100 == 0:
                print(step, flush=True)

    def test_environment(self, test_sample=200):
        if len(self.env.vehicles) == 0:
            self.env.new_random_game(self.num_vehicle)
        if self.action_all_with_power.shape[0] != len(self.env.vehicles):
            self.reset_action_buffers(len(self.env.vehicles))

        self.gat.eval()
        self.actor_critic.eval()
        self.training = False

        rate_list = []
        percent = 1.0
        with torch.no_grad():
            for _ in range(test_sample):
                _, logits_t, _ = self._forward_policy()
                action_t = torch.argmax(logits_t, dim=1)
                action_mat = self._decode_actions_to_matrix(action_t.detach().cpu().numpy())
                self.action_all_with_power = action_mat
                reward, percent = self.env.act_asyn(action_mat)
                rate_list.append(float(np.sum(reward)))

        mean_v2i_rate = float(np.mean(rate_list)) if len(rate_list) > 0 else 0.0
        print('Mean of the V2I rate is that ', mean_v2i_rate)
        print('Mean of Fail percent is that ', float(percent))
        return mean_v2i_rate, float(percent)
