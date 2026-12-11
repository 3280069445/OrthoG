import torch
from torch import nn
from torch.nn import Parameter
from OrthoG.layer import SAGEConv_Encoder, SAGEConv_Decoder, GCNConv_Encoder, GCNConv_Decoder, GCN2Conv_Encoder, \
    GCN2Conv_Decoder, GATConv_Encoder, GATConv_Decoder, GraphConv_Encoder, GraphConv_Decoder
import torch.nn.functional as F
from torch.autograd import Function

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None

class OrthoG(torch.nn.Module):

    def __init__(self, hidden_dims, device, fusion='concat',
                 Conv_Encoder=SAGEConv_Encoder, Conv_Decoder=SAGEConv_Decoder,
                 n_clusters=None):
        super(OrthoG, self).__init__()
        out_dim = hidden_dims[-1]
        self.num_mods = len(hidden_dims) - 1
        self.fusion = fusion
        self.n_clusters = n_clusters

        self.private_encoders = nn.ModuleList()
        self.shared_encoders = nn.ModuleList()
        self.private_decoders = nn.ModuleList()

        for in_dim in hidden_dims[:-1]:
            self.private_encoders.append(Conv_Encoder(in_dim, out_dim).to(device))
            self.shared_encoders.append(Conv_Encoder(in_dim, out_dim).to(device))
            self.private_decoders.append(Conv_Decoder(out_dim, in_dim).to(device))

        if fusion == 'concat':
            fc_in = self.num_mods * out_dim
        elif fusion == 'add':
            fc_in = out_dim
        else:
            raise ValueError("fusion must be 'concat' or 'add'")
        self.fc = nn.Linear(fc_in, out_dim)

        if n_clusters is not None:
            self.cluster_centers = nn.Parameter(torch.Tensor(n_clusters, out_dim))
            nn.init.xavier_uniform_(self.cluster_centers)
        else:
            self.cluster_centers = None

    def forward(self, features, edge_indexs):
        z_priv_list = []
        z_shared_list = []
        x_rec_list = []

        for i, (feature, edge) in enumerate(zip(features, edge_indexs)):
            z_priv = self.private_encoders[i](feature, edge)
            z_priv_list.append(z_priv)

            z_shared = self.shared_encoders[i](feature, edge)
            z_shared_list.append(z_shared)

            x_rec = self.private_decoders[i](z_priv + z_shared, edge)
            x_rec_list.append(x_rec)

        if self.fusion == 'concat':
            if self.num_mods == 1:
                z_concat = z_shared_list[0]
            else:
                z_concat = torch.cat(z_shared_list, dim=1)
        elif self.fusion == 'add':
            z_concat = torch.stack(z_shared_list, dim=0).mean(dim=0)
        else:
            raise ValueError("fusion must be 'concat' or 'add'")

        z_shared_final = z_concat
        return z_shared_final, z_priv_list, z_shared_list, x_rec_list

    def get_cluster_q(self, z):
        z_expand = z.unsqueeze(1)
        centers = self.cluster_centers.unsqueeze(0)
        dist = torch.sum((z_expand - centers) ** 2, dim=2)

        q = 1.0 / (1.0 + dist)
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q

    def dynamic_orthogonal_loss(self, z_private, z_share, epoch, total_epochs, alignment_score=None):
        phase_weight = min(1.0, epoch / (total_epochs * 0.5))
        z1_norm = F.normalize(z_private, p=2, dim=1)
        z2_norm = F.normalize(z_share, p=2, dim=1)
        base_loss = torch.mean((z1_norm * z2_norm).sum(dim=1).pow(2))

        if alignment_score is not None:
            sample_weight = torch.sigmoid(alignment_score - 0.5)
            loss = torch.mean(sample_weight * (z1_norm * z2_norm).sum(dim=1).pow(2))
            return loss * phase_weight
        return base_loss * phase_weight