import networkx as nx
from Environment import *
import torch
from model_Graph import GraphModel
import re
import os
class GraphSAGE_sup:
    def __init__(self, environment):
        super().__init__()
        self.env = environment
        self.weight_dir = 'weight'
        self.G_model = GraphModel(sample_num=5, depth=2, dims=20, gcn=True, concat=True)
        self.G_model_target = GraphModel(sample_num=5, depth=2, dims=20, gcn=True, concat=True)
        self.dims = self.G_model.dims
        self.num_vehicle = len(self.env.vehicles)
        self.s_neighs = []
        self.s1_neighs = []
        self.s2_neighs = []
        self.loss = []
        self.saver = None
        self.features = np.zeros((3*self.num_vehicle, 60))
        self.learning_rate = 0.01
        self.learning_rate_minimum = 0.0001
        self.learning_rate_decay = 0.96
        self.learning_rate_decay_step = 1000000
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.G_model = self.G_model.to(self.device)
        self.G_model_target = self.G_model_target.to(self.device)
        self.global_step = 0
        self.compile_model()
        self.num_V2V_list = np.zeros((len(self.env.vehicles), len(self.env.vehicles)))
        self.link = np.zeros((3*self.num_vehicle, 2))

    def update_target_network(self):
        self.G_model_target.load_state_dict(self.G_model.state_dict())

    def compile_model(self):
        self.optimizer = torch.optim.RMSprop(
            self.G_model.parameters(),
            lr=self.learning_rate,
            alpha=0.95,
            eps=0.01
        )

    def _set_learning_rate(self):
        decay_factor = self.learning_rate_decay ** (self.global_step // self.learning_rate_decay_step)
        lr = max(self.learning_rate * decay_factor, self.learning_rate_minimum)
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    def build_graph(self, num_V2V_list):
        G = nx.Graph()  # 无向图
        added_nodes_order = []
        #print('vehicles', self.env.vehicles)
        n = np.max(self.env.Distance)
        # 添加节点
        for i in range(len(self.env.vehicles)):
            for j in range(3):
                if num_V2V_list[i, self.env.vehicles[i].destinations[j]] == 1:
                    label = f"{i} to {self.env.vehicles[i].destinations[j]}"
                    self.link[3*i+j, 0] = i
                    self.link[3*i+j, 1] = self.env.vehicles[i].destinations[j]
                    G.add_node(label, features=self.features[3*i+j, :])  # 使用label作为节点的键
                    # 记录添加顺序
                    added_nodes_order.append(label)
        self.link = self.link.astype(int)
        nodes_idx = []
        for m, node_label in enumerate(added_nodes_order):
            nodes_idx.append(m)
        #ordered_node_data = [G.nodes[node_label] for node_label in added_nodes_order]


        # 构建图的结构
        for i in range(len(self.env.vehicles)):
            for j in range(3):
                node_label = f"{i} to {self.env.vehicles[i].destinations[j]}"
                pattern1 = re.compile(rf"\b{i}\b")
                pattern2 = re.compile(rf"\b{self.env.vehicles[i].destinations[j]}\b")
                #if node_label in G:  # 检查节点是否存在于图中
                    #filtered_labels1 = [label for label in G.nodes if str(i) in label]
                    #filtered_labels2 = [label for label in G.nodes if
                                        #str(self.env.vehicles[i].destinations[j]) in label]
                if node_label in G:  # 检查节点是否存在于图中
                    filtered_labels1 = [label for label in G.nodes if pattern1.search(label)]
                    filtered_labels2 = [label for label in G.nodes if pattern2.search(label)]
                    for label in filtered_labels1:
                        if label != node_label:  # 排除自环
                            m_str, _ = label.split(" to ", 1)
                            m = int(m_str)
                            if m == i:
                                edge_weight = 1.0
                            else:
                                Distance1 = self.env.Distance[m, i]
                                edge_weight = (n - Distance1) / n
                            G.add_edge(node_label, label, weight=edge_weight)  # 添加边
                    for label in filtered_labels2:
                        if label != node_label:  # 排除自环
                            m_str, _ = label.split(" to ", 1)
                            m = int(m_str)
                            if m == i:
                                edge_weight = 1.0
                            else:
                                Distance2 = self.env.Distance[m, i]
                                edge_weight = (n - Distance2) / n
                            G.add_edge(node_label, label, weight=edge_weight)  # 添加边
        return G, added_nodes_order, nodes_idx





    def sample(self, all_nodes, nodes, idx):
        s_neighs = []
        s_neighs_idx = []
        s_weights = []
        # print('idx', idx)
        for node_index in idx:
            #print('nodes', nodes)
            node_label = all_nodes[node_index]  # 根据节点索引获取节点标签
            neighs = list(nx.neighbors(self.graph, node_label))  # 根据节点标签获取邻居
            weights = []

            for neighbor in neighs:
                edge_data = self.graph.get_edge_data(node_label, neighbor)
                weight = edge_data['weight'] if 'weight' in edge_data else None
                weights.append(weight)

            #print('neighs', neighs)
            # 采样逻辑
            if self.G_model.sample_num > len(neighs):
                # sampled_neighs = list(np.random.choice(neighs, self.G_model.sample_num, replace=True))
                sampled_indices = np.random.choice(len(neighs), self.G_model.sample_num, replace=True)
                # 根据采样索引获取采样的邻居和权重
                sampled_neighs = [neighs[i] for i in sampled_indices]
                sampled_weights = [weights[i] for i in sampled_indices]

            else:
                # sampled_neighs = list(np.random.choice(neighs, self.G_model.sample_num, replace=False))
                sampled_indices = np.random.choice(len(neighs), self.G_model.sample_num, replace=False)
                # 根据采样索引获取采样的邻居和权重
                sampled_neighs = [neighs[i] for i in sampled_indices]
                sampled_weights = [weights[i] for i in sampled_indices]
            if self.G_model.gcn:
                sampled_neighs.append(node_label)
                sampled_weights.append(1.0)
            s_neighs.append(sampled_neighs)
            s_weights.append(sampled_weights)
            s_neighs_idx.append([all_nodes.index(neigh) for neigh in sampled_neighs])
        return s_neighs, s_neighs_idx, s_weights

    def fetch_batch(self, nodes, idx):
        #print('nodes', nodes)
        self.s1_neighs = []
        self.s2_neighs = []
        self.s2_neighs_idx = []
        self.s2_weights = []
        s1_neighs, s1_neighs_idx, s1_weights= self.sample(nodes, nodes, idx)
        #print('s1_neighs', s1_neighs_idx)
        #print('idx2', len(s1_neighs_idx))
        for neigh in s1_neighs_idx:
            s2_neighs, s2_neighs_idx, s2_weights= self.sample(nodes, s1_neighs, neigh)
            self.s2_neighs.append(s2_neighs)
            self.s2_neighs_idx.append(s2_neighs_idx)
            self.s2_weights.append(s2_weights)

        return s1_neighs_idx, self.s2_neighs_idx, s1_weights, self.s2_weights


    def load_graph(self, graph, order_nodes):
        self.graph = graph
        self.order_nodes = order_nodes

    def test_Complete(self, channel_reward, step, idx, train_flag = True):
        first_order_neighs = np.arange(3*self.num_vehicle)
        second_order_neighs = np.arange(3*self.num_vehicle)
        second_order_neighs = np.tile(second_order_neighs, (3*self.num_vehicle, 1))
        first_order_neighs = first_order_neighs.reshape(1, -1)  # -1告诉NumPy自动计算这个维度的大小
        second_order_neighs = second_order_neighs.reshape(1,60,-1)
        # print('idx', idx)
        inputs = (self.features, idx, first_order_neighs, second_order_neighs)
        with torch.no_grad():
            agg_result = self.G_model.call_without_weights(inputs).detach().cpu().numpy()
        print(agg_result)
        return agg_result

    def get_all_weights(self, node_indices, added_nodes_order):
        all_first_layer_weights = []
        all_second_layer_weights = []

        for node_index in node_indices:
            node_label = added_nodes_order[node_index]
            n = len(added_nodes_order)
            first_layer_weights = []
            second_layer_weights = []

        return all_first_layer_weights, all_second_layer_weights

    def test_get_neighs(self,idx):
        first_order_neighs, second_order_neighs, s1_weights, s2_weights = self.fetch_batch(self.order_nodes, idx)
        return first_order_neighs, second_order_neighs
    def test_unComplete(self, idx, first_order_neighs, second_order_neighs):
        inputs = (self.features, idx, first_order_neighs, second_order_neighs)
        with torch.no_grad():
            agg_result = self.G_model.call_without_weights(inputs).detach().cpu().numpy()
        return agg_result

    def get_edge_weights(self, idx, neighs):
        extracted_data = self.distance[idx, neighs]

    def use_GraphSAGE(self, channel_reward, step, idx, train_flag = True):
        channel_reward = torch.as_tensor(channel_reward, dtype=torch.float32, device=self.device)
        first_order_neighs, second_order_neighs, s1_weights, s2_weights = self.fetch_batch(self.order_nodes, idx)
        # print("first_order_neighs:", first_order_neighs)
        # print("second_order_neighs:", second_order_neighs)
        # print("s1_weights:", s1_weights)
        # print("s2_weights:", s2_weights)
        inputs = (self.features, idx, first_order_neighs, second_order_neighs, s1_weights, s2_weights)
        if train_flag == True and step % 50 == 0 and step > 0 :
            self._set_learning_rate()
            self.optimizer.zero_grad(set_to_none=True)
            agg_result = self.G_model.call(inputs)
            with torch.no_grad():
                agg_result_target = self.G_model_target.call(inputs)
            difference = agg_result - 0.5 * agg_result_target - 0.5 * channel_reward
            loss = torch.mean(torch.square(difference))
            loss.backward()
            self.optimizer.step()
            self.global_step += 1
            self.loss.append(float(loss.item()))
        else:
            with torch.no_grad():
                agg_result = self.G_model.call(inputs)
        if step % 100 == 99 :
            self.update_target_network()
            self.G_model.save_weights('weight/GNN_weights.h5')
        agg_result = agg_result.detach().cpu().numpy()

        return agg_result









