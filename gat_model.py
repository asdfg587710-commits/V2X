import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.0, alpha=0.2, concat=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.concat = concat

        self.W = nn.Parameter(torch.empty(in_features, out_features))
        self.a_src = nn.Parameter(torch.empty(out_features, 1))
        self.a_dst = nn.Parameter(torch.empty(out_features, 1))
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, adj):
        h = torch.matmul(x, self.W)
        src_scores = torch.matmul(h, self.a_src)
        dst_scores = torch.matmul(h, self.a_dst)
        e = self.leakyrelu(src_scores + dst_scores.transpose(0, 1))

        if adj.dtype != torch.bool:
            mask = adj > 0
        else:
            mask = adj

        eye = torch.eye(mask.size(0), device=mask.device, dtype=torch.bool)
        mask = mask | eye

        e = e.masked_fill(~mask, float('-inf'))
        attention = F.softmax(e, dim=1)
        attention = F.dropout(attention, p=self.dropout, training=self.training)

        h_prime = torch.matmul(attention, h)
        if self.concat:
            return F.elu(h_prime)
        return h_prime


class GATModel(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, num_heads=4, dropout=0.0, alpha=0.2):
        super().__init__()
        self.dropout = dropout

        self.attentions = nn.ModuleList([
            GraphAttentionLayer(in_features, hidden_features, dropout=dropout, alpha=alpha, concat=True)
            for _ in range(num_heads)
        ])

        self.out_att = GraphAttentionLayer(
            hidden_features * num_heads,
            out_features,
            dropout=dropout,
            alpha=alpha,
            concat=False,
        )

    def forward(self, x, adj):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.out_att(x, adj)
        return x


class GATQNetwork(nn.Module):
    def __init__(self, node_feature_dim, hidden_dim, graph_out_dim, action_dim, num_heads=4, dropout=0.0):
        super().__init__()
        self.gat = GATModel(
            in_features=node_feature_dim,
            hidden_features=hidden_dim,
            out_features=graph_out_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(graph_out_dim, graph_out_dim),
            nn.ReLU(),
            nn.Linear(graph_out_dim, action_dim),
        )

    def forward(self, x, adj):
        node_embed = self.gat(x, adj)
        q_values = self.head(node_embed)
        return q_values
