import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCriticNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, states):
        features = self.shared(states)
        logits = self.policy_head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values


class A2CModel:
    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=256,
        learning_rate=3e-4,
        gamma=0.99,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        device=None,
    ):
        self.device = torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = ActorCriticNet(state_dim, action_dim, hidden_dim=hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)

        self.gamma = gamma
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

    def to_tensor(self, x, dtype=torch.float32):
        if isinstance(x, torch.Tensor):
            return x.to(self.device, dtype=dtype)
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def act(self, state):
        state_t = self.to_tensor(state).view(1, -1)
        logits, value = self.net(state_t)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return int(action.item()), log_prob.squeeze(0), value.squeeze(0), entropy.squeeze(0)

    def evaluate_actions(self, states, actions):
        logits, values = self.net(states)
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values, entropy

    def compute_returns(self, rewards, dones, last_value=0.0):
        returns = []
        ret = torch.as_tensor(last_value, dtype=torch.float32, device=self.device)
        for reward, done in zip(reversed(rewards), reversed(dones)):
            reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
            done_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)
            ret = reward_t + self.gamma * ret * (1.0 - done_t)
            returns.append(ret)
        returns.reverse()
        return torch.stack(returns)

    def update(self, states, actions, rewards, dones, last_value=0.0):
        states_t = self.to_tensor(states)
        actions_t = self.to_tensor(actions, dtype=torch.long)
        returns_t = self.compute_returns(rewards, dones, last_value=last_value)

        log_probs, values, entropy = self.evaluate_actions(states_t, actions_t)
        advantages = returns_t - values

        policy_loss = -(log_probs * advantages.detach()).mean()
        value_loss = advantages.pow(2).mean()
        entropy_loss = entropy.mean()

        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return {
            'loss': float(loss.item()),
            'policy_loss': float(policy_loss.item()),
            'value_loss': float(value_loss.item()),
            'entropy': float(entropy_loss.item()),
            'mean_return': float(returns_t.mean().item()),
        }

    def save_weights(self, path):
        # atomic save with retries
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}"
        last_exc = None
        for i in range(5):
            try:
                torch.save(self.net.state_dict(), tmp)
                os.replace(tmp, path)
                return
            except (OSError, RuntimeError) as e:
                last_exc = e
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
                time.sleep(0.2 * (2 ** i))
        raise last_exc if last_exc is not None else RuntimeError(f"failed to save weights to {path}")

    def load_weights(self, path, strict=True):
        state = torch.load(path, map_location=self.device)
        self.net.load_state_dict(state, strict=strict)
