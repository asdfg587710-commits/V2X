import os
import time
import numpy as np
import torch
import torch.nn as nn


class GraphModel(nn.Module):
    def __init__(self, sample_num=5, depth=2, dims=20, gcn=True, concat=True, dims_first_agg=[20],
                 dims_second_agg=[20], num_classes=20):
        super().__init__()
        self.sample_num = sample_num
        self.depth = depth
        self.dims = dims
        self.gcn = gcn
        self.concat = concat

        self.dense_layers_first_agg = nn.ModuleList()
        in_dim = 60
        for out_dim in dims_first_agg:
            self.dense_layers_first_agg.append(nn.Linear(in_dim, out_dim))
            in_dim = out_dim

        self.dense_layers_second_agg = nn.ModuleList()
        if depth == 2:
            in_dim = dims_first_agg[-1] if len(dims_first_agg) > 0 else dims
            for out_dim in dims_second_agg:
                self.dense_layers_second_agg.append(nn.Linear(in_dim, out_dim))
                in_dim = out_dim

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def save_weights(self, path):
        # atomic save with retries to reduce chance of file-lock/IO errors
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
            print(f"[WARN] Skip loading non-PyTorch GNN weights: {path}")

    def _to_device_tensor(self, data, dtype=torch.float32):
        if isinstance(data, torch.Tensor):
            return data.to(next(self.parameters()).device, dtype=dtype)
        return torch.as_tensor(np.asarray(data), dtype=dtype, device=next(self.parameters()).device)

    def aggregator(self, node_features, neigh_features, dense_layers, concat=True):
        if concat:
            node_embed = node_features.unsqueeze(1)
            to_feats = torch.cat([neigh_features, node_embed], dim=1)
        else:
            to_feats = neigh_features
        for layer in dense_layers:
            to_feats = torch.relu(layer(to_feats))
        combined = torch.mean(to_feats, dim=1)
        return combined

    def call(self, inputs):
        if len(inputs) == 6:
            features, batch_nodes, s1_neighs, s2_neighs, s1_weights, s2_weights = inputs
            s1_weights = self._to_device_tensor(s1_weights, dtype=torch.float32)
            s2_weights = self._to_device_tensor(s2_weights, dtype=torch.float32)
        else:
            features, batch_nodes, s1_neighs, s2_neighs = inputs
            s1_weights = None
            s2_weights = None

        features = self._to_device_tensor(features, dtype=torch.float32)
        batch_nodes = self._to_device_tensor(batch_nodes, dtype=torch.long)
        s1_neighs = self._to_device_tensor(s1_neighs, dtype=torch.long)
        s2_neighs = self._to_device_tensor(s2_neighs, dtype=torch.long)

        if self.depth == 1:
            node_fea = features[batch_nodes]
            neigh_1_fea = features[s1_neighs]
            if s1_weights is not None:
                neigh_1_fea = neigh_1_fea * s1_weights.unsqueeze(-1)
            return self.aggregator(node_fea, neigh_1_fea, self.dense_layers_first_agg, self.concat)

        node_fea = features[batch_nodes]
        neigh_1_fea = features[s1_neighs]
        if s1_weights is not None:
            weighted_features_s1 = neigh_1_fea * s1_weights.unsqueeze(-1)
        else:
            weighted_features_s1 = neigh_1_fea

        agg_node = self.aggregator(node_fea, weighted_features_s1, self.dense_layers_first_agg, self.concat)
        neigh_2_fea = features[s2_neighs]
        if s2_weights is not None:
            weighted_features_s2 = neigh_2_fea * s2_weights.unsqueeze(-1)
        else:
            weighted_features_s2 = neigh_2_fea

        agg_neigh1 = self.aggregator(weighted_features_s1, weighted_features_s2, self.dense_layers_first_agg, self.concat)
        agg_result = self.aggregator(agg_node, agg_neigh1, self.dense_layers_second_agg, self.concat)
        return agg_result

    def forward(self, inputs):
        return self.call(inputs)

    def call_without_weights(self, inputs):
        return self.call(inputs)
