import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DQNNet(nn.Module):
    def __init__(self, n_input=102, n_output=60):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_input, 500),
            nn.ReLU(),
            nn.Linear(500, 250),
            nn.ReLU(),
            nn.Linear(250, 120),
            nn.ReLU(),
            nn.Linear(120, n_output),
            nn.ReLU()
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.1)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)

    def save_weights(self, path):
        # atomic save with retries to avoid intermittent file-open/lock errors
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}"
        last_exc = None
        for i in range(5):
            try:
                torch.save(self.state_dict(), tmp)
                os.replace(tmp, path)
                return
            except (OSError, RuntimeError) as e:
                last_exc = e
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
                # exponential backoff: 0.2s, 0.4s, 0.8s, ...
                time.sleep(0.2 * (2 ** i))
        raise last_exc if last_exc is not None else RuntimeError(f"failed to save weights to {path}")

    def load_weights(self, path):
        if not os.path.exists(path):
            return
        try:
            try:
                state = torch.load(path, map_location='cpu', weights_only=True)
            except TypeError:
                state = torch.load(path, map_location='cpu')
            if isinstance(state, dict):
                self.load_state_dict(state, strict=False)
        except Exception:
            print(f"[WARN] Skip loading non-PyTorch DQN weights: {path}")


class DQNModel:
    def __init__(self):
        self.learning_rate = 0.01
        self.learning_rate_minimum = 0.0005
        self.learning_rate_decay = 0.96
        self.learning_rate_decay_step = 500000
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.global_step = 0
        self.initialize_network()
        self.compile_model()

    def initialize_network(self):
        self.model = _DQNNet().to(self.device)
        self.target_model = _DQNNet().to(self.device)

    def _to_tensor(self, inputs):
        if isinstance(inputs, torch.Tensor):
            return inputs.to(self.device, dtype=torch.float32).view(-1, 102)
        arr = np.asarray(inputs, dtype=np.float32).reshape(-1, 102)
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    def forward(self, inputs):
        x = self._to_tensor(inputs)
        return self.model(x)

    def forward_target(self, inputs):
        x = self._to_tensor(inputs)
        with torch.no_grad():
            return self.target_model(x)

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def compile_model(self):
        self.optimizer = torch.optim.RMSprop(
            self.model.parameters(),
            lr=self.learning_rate,
            alpha=0.95,
            eps=0.01
        )

    def _set_learning_rate(self):
        decay_factor = self.learning_rate_decay ** (self.global_step // self.learning_rate_decay_step)
        lr = max(self.learning_rate * decay_factor, self.learning_rate_minimum)
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    def train_step(self, inputs, targets, actions):
        self.model.train()
        x = self._to_tensor(inputs)
        target_tensor = torch.as_tensor(np.asarray(targets, dtype=np.float32), device=self.device)
        action_tensor = torch.as_tensor(np.asarray(actions, dtype=np.int64), device=self.device)

        self._set_learning_rate()
        self.optimizer.zero_grad(set_to_none=True)
        q_values = self.model(x)
        q_acted = q_values.gather(1, action_tensor.view(-1, 1)).squeeze(1)
        loss = F.mse_loss(q_acted, target_tensor)
        loss.backward()
        self.optimizer.step()
        self.global_step += 1

        return float(loss.item()), q_values.detach().cpu().numpy()
