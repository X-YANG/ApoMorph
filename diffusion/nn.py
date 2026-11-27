import torch
import math
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_sum
from torch_scatter.composite import scatter_softmax
from torch.nn import ModuleList, Linear

from utils.general_utils import normalize_emb
from utils.constants import INT_TYPE

NONLINEARITIES = {
    "tanh": torch.nn.Tanh(),
    "relu": torch.nn.ReLU(),
    "softplus": torch.nn.Softplus(),
    "elu": torch.nn.ELU(),
    'silu': torch.nn.SiLU()
}


class GaussianSmearing(torch.nn.Module):
    # used to embed the edge distances
    def __init__(self, start=0.0, stop=5.0, num_gaussians=50):
        super().__init__()
        self.stop = stop
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer('offset', offset)

    def forward(self, dist):
        dist = dist.clamp_max(self.stop)
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))


class MLP(torch.nn.Module):
    """MLP with the same hidden dim across all layers."""

    def __init__(self, in_dim, out_dim, hidden_dim, num_layer=2, norm=True, act_fn='relu', act_last=False,
                 final_norm=False):
        super().__init__()
        layers = []
        for layer_idx in range(num_layer):
            if layer_idx == 0:
                layers.append(torch.nn.Linear(in_dim, hidden_dim))
            elif layer_idx == num_layer - 1:
                layers.append(torch.nn.Linear(hidden_dim, out_dim))
            else:
                layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
            if layer_idx < num_layer - 1 or act_last:
                if norm:
                    layers.append(torch.nn.LayerNorm(hidden_dim))
                layers.append(NONLINEARITIES[act_fn])

        if final_norm:
            layers.append(torch.nn.LayerNorm(out_dim))

        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResidualHead(torch.nn.Module):
    def __init__(self, in_dim, num_class, hidden_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_dim, hidden_dim)
        self.norm1 = torch.nn.LayerNorm(hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = torch.nn.LayerNorm(hidden_dim)
        self.drop = torch.nn.Dropout(0.3)
        self.fc3 = torch.nn.Linear(hidden_dim, num_class)

    def forward(self, x):
        h = F.silu(self.norm1(self.fc1(x)))
        h = F.silu(self.norm2(self.fc2(h))) + h
        h = self.drop(h)
        out = self.fc3(h)
        return out


class CatEmbedding(torch.nn.Module):
    def __init__(self,
                 num_lig_types,
                 dim,
                 cat_emb_init_sigma=0.01,
                 node_edge_noise_std=0.01,
                 bias=False,
                 ):
        super().__init__()

        self.categories = num_lig_types

        self.dim = torch.tensor(dim)

        self.cat_emb = torch.nn.Embedding(num_lig_types, dim)
        torch.nn.init.normal_(self.cat_emb.weight, std=cat_emb_init_sigma)

        self.bias = bias
        if self.bias:
            self.cat_bias = torch.nn.Parameter(torch.zeros(1, dim))

        self.node_edge_noise_std = node_edge_noise_std

    def forward(self, x, using_node_edge_noise=False):
        x = self.cat_emb(x)
        if self.bias:
            x += self.cat_bias

        # l2 normalize embedding
        x = normalize_emb(x, dim=-1) * self.dim.sqrt()

        if using_node_edge_noise:
            embedding_noise = torch.randn_like(x) * self.node_edge_noise_std
            x = x + embedding_noise

        return x

    def get_all_feat_emb(self):
        emb_idx = torch.arange(self.categories,
                               device=self.cat_emb.weight.device)
        x = self.cat_emb(emb_idx)
        if self.bias:
            x += self.cat_bias

        x = normalize_emb(x, dim=1) * self.dim.sqrt()

        return x


class FinalLayer(torch.nn.Module):
    def __init__(self, dim_in, dim_out, bias_init=None):
        super().__init__()
        self.linear = torch.nn.Linear(dim_in, dim_out)

        torch.nn.init.zeros_(self.linear.weight)
        if bias_init is None:
            torch.nn.init.zeros_(self.linear.bias)
        else:
            self.linear.bias = torch.nn.Parameter(bias_init)

    def forward(self, x):
        x = self.linear(x)
        return x


class RecAtomEncoder(torch.nn.Module):
    def __init__(self, emb_dim, feature_dims, plm_embedding_type=None):
        # first element of feature_dims tuple is a list with the lenght of each categorical feature and the second is the number of scalar features
        super().__init__()
        self.atom_embedding_list = torch.nn.ModuleList()
        self.num_categorical_features = len(feature_dims)
        if plm_embedding_type is not None:
            if plm_embedding_type == 'esm':
                plm_embedding_dim = 1280
            else:
                raise ValueError('LM Embedding type was not correctly determined. LM embedding type: ',
                                 plm_embedding_type)
        else:
            plm_embedding_dim = 0
        self.additional_features_dim = plm_embedding_dim
        for i, dim in enumerate(feature_dims):
            emb = torch.nn.Embedding(dim, emb_dim)
            torch.nn.init.xavier_uniform_(emb.weight.data)
            self.atom_embedding_list.append(emb)

        if self.additional_features_dim > 0:
            self.additional_features_embedder = torch.nn.Linear(self.additional_features_dim, emb_dim)

    def forward(self, x):
        x_embedding = 0

        assert x.shape[1] == self.num_categorical_features + self.additional_features_dim
        for i in range(self.num_categorical_features):
            x_embedding += self.atom_embedding_list[i](x[:, i].to(dtype=INT_TYPE))

        if self.additional_features_dim > 0:
            x_embedding += self.additional_features_embedder(x[:, self.num_categorical_features:])
        return x_embedding


class TorsionUpdateBlock(torch.nn.Module):
    def __init__(self, node_dim, hidden_dim=None,
                 act_fn=torch.nn.SiLU(), max_angle_step=0.3):  # 0.2–0.4 rad（10–20°）
        super().__init__()
        h = hidden_dim or node_dim

        self.mlp = MLP(node_dim, 4, h, act_fn=act_fn)  # Δlpha for 4 chis

        self.max_angle_step = max_angle_step

    def forward(self, residue_feat, chi_valid_mask):
        d_alpha = self.mlp(residue_feat)  # [Nres,4]

        d_alpha = torch.tanh(d_alpha) * self.max_angle_step

        d_alpha = d_alpha * chi_valid_mask.to(d_alpha.dtype)
        return d_alpha


class NodeBlock(torch.nn.Module):
    def __init__(self, node_dim, edge_dim, sigma_emb_dim, hidden_dim, use_gate, act_fn,
                 use_protein=False):
        super().__init__()

        self.use_gate = use_gate
        self.use_sigma_emb = True if sigma_emb_dim is not None else False
        self.use_protein = use_protein

        self.node_linear = Linear(node_dim, hidden_dim, bias=False)
        self.edge_linear = Linear(edge_dim, hidden_dim, bias=False)
        self.msg_net_target = MLP(hidden_dim, hidden_dim, hidden_dim, act_fn=act_fn)

        if self.use_gate:
            gate_in_dim = edge_dim + node_dim + (sigma_emb_dim if self.use_sigma_emb else 0)
            self.gate_target = MLP(gate_in_dim, hidden_dim, hidden_dim, act_fn=act_fn)

        if self.use_protein:
            self.node_linear_cross = Linear(node_dim, hidden_dim, bias=False)
            self.edge_linear_cross = Linear(edge_dim, hidden_dim, bias=False)
            self.msg_net_cross = MLP(hidden_dim, hidden_dim, hidden_dim, act_fn=act_fn)
            if self.use_gate:
                self.gate_cross = MLP(edge_dim + node_dim + sigma_emb_dim, hidden_dim, hidden_dim, act_fn=act_fn)

        self.self_ffn = Linear(node_dim, hidden_dim)

        out_in_dim = hidden_dim * (3 if self.use_protein else 2)
        self.out_transform = MLP(out_in_dim, node_dim, hidden_dim, act_fn=act_fn)

    def forward(
            self,
            node_attr_target,
            edge_index_target,
            edge_attr_target,
            node_time_target,
            node_attr_environment=None,
            edge_index_cross=None,
            edge_attr_cross=None,
            node_time_environment=None
    ):

        assert (node_time_target is not None) == self.use_sigma_emb

        N_target = node_attr_target.size(0)
        row_target, col_target = edge_index_target  # (E,) , (E,)

        h_node_target = self.node_linear(node_attr_target)
        h_edge_target = self.edge_linear(edge_attr_target)

        msg_j_target = self.msg_net_target(h_edge_target * h_node_target[col_target])

        if self.use_gate:
            features = [edge_attr_target, node_attr_target[col_target]]
            if self.use_sigma_emb:
                features.append(node_time_target[col_target])
            gate_target = self.gate_target(torch.cat(features, dim=-1))
            msg_j_target = msg_j_target * torch.sigmoid(gate_target)

        aggr_msg_target = scatter_sum(msg_j_target, row_target, dim=0, dim_size=N_target)

        # from cross
        if self.use_protein:
            row_cross, col_cross = edge_index_cross
            h_node_environment = self.node_linear_cross(node_attr_environment)
            h_edge_cross = self.edge_linear_cross(edge_attr_cross)
            msg_j_cross = self.msg_net_cross(h_edge_cross * h_node_environment[col_cross])
            if self.use_gate:
                gate_cross = self.gate_cross(
                    torch.cat(
                        [edge_attr_cross,
                         node_attr_environment[col_cross],
                         node_time_environment[col_cross]],
                        dim=-1)
                )
                msg_j_cross = msg_j_cross * torch.sigmoid(gate_cross)
            aggr_msg_cross = scatter_sum(msg_j_cross, row_cross, dim=0, dim_size=N_target)

        node_attr_target = self.self_ffn(node_attr_target)

        if self.use_protein:
            out_target = torch.cat([aggr_msg_target, aggr_msg_cross, node_attr_target], dim=-1)
        else:
            out_target = torch.cat([aggr_msg_target, node_attr_target], dim=-1)
        out_target = self.out_transform(out_target)

        return out_target


class BondFFN(torch.nn.Module):
    def __init__(self, bond_dim, node_dim, sigma_emb_dim, inter_dim, use_gate, out_dim=None, act_fn='relu',
                 # use_xT=False,
                 distance_emb_dim=None):
        super().__init__()
        out_dim = bond_dim if out_dim is None else out_dim
        self.use_gate = use_gate
        # self.use_xT = use_xT
        self.use_sigma_emb = True if sigma_emb_dim is not None else False

        self.bond_linear = Linear(bond_dim, inter_dim, bias=False)
        self.node_linear = Linear(node_dim, inter_dim, bias=False)

        self.inter_module = MLP(inter_dim, out_dim, inter_dim, act_fn=act_fn, num_layer=2)

        if self.use_gate:
            gate_in_dim = bond_dim + node_dim + (sigma_emb_dim if self.use_sigma_emb else 0)
            self.gate = MLP(gate_in_dim, out_dim, 32, act_fn=act_fn, num_layer=2)

    def forward(self, bond_feat_input, node_feat_input, time=None):

        assert (time is not None) == self.use_sigma_emb

        bond_feat = self.bond_linear(bond_feat_input)
        node_feat = self.node_linear(node_feat_input)

        inter_feat = bond_feat * node_feat
        inter_feat = self.inter_module(inter_feat)

        if self.use_gate:
            features = [bond_feat_input, node_feat_input]
            if self.use_sigma_emb:
                features.append(time)
            gate = self.gate(torch.cat(features, dim=-1))
            inter_feat = inter_feat * torch.sigmoid(gate)

        return inter_feat


class EdgeBlock(torch.nn.Module):
    def __init__(self, edge_dim, node_dim, sigma_emb_dim, hidden_dim, use_gate, act_fn,
                 use_protein=False):
        super().__init__()
        self.use_gate = use_gate
        self.use_sigma_emb = True if sigma_emb_dim is not None else False
        self.use_protein = use_protein

        inter_dim = edge_dim * 2 if hidden_dim is None else hidden_dim

        self.bond_ffn_left_target = BondFFN(edge_dim, node_dim, sigma_emb_dim, inter_dim=inter_dim,
                                            use_gate=use_gate, act_fn=act_fn)
        self.bond_ffn_right_target = BondFFN(edge_dim, node_dim, sigma_emb_dim, inter_dim=inter_dim,
                                             use_gate=use_gate, act_fn=act_fn)

        if self.use_protein:
            self.bond_ffn_left_cross = BondFFN(edge_dim, node_dim, sigma_emb_dim, inter_dim=inter_dim,
                                               use_gate=use_gate, act_fn=act_fn)

        self.node_ffn_left = Linear(node_dim, edge_dim)
        self.node_ffn_right = Linear(node_dim, edge_dim)
        self.self_ffn = Linear(edge_dim, edge_dim)

        out_in_dim = edge_dim * (6 if self.use_protein else 5)
        self.out_transform = MLP(out_in_dim, edge_dim, edge_dim, act_fn=act_fn)

    def forward(self, bond_attr_target, bond_index_target, node_attr_target,
                bond_time_target,
                node_attr_environment=None,
                bond_attr_cross=None,
                bond_index_cross=None,
                bond_time_cross=None,
                target_index=None
                ):
        assert (bond_time_target is not None) == self.use_sigma_emb

        N_target = node_attr_target.size(0)
        left_node_target, right_node_target = bond_index_target

        # message from left->right
        if target_index is None:
            msg_bond_left_target = self.bond_ffn_left_target(
                bond_attr_target,
                node_attr_target[left_node_target],
                bond_time_target
            )
            msg_bond_left_target = scatter_sum(
                msg_bond_left_target,
                right_node_target,
                dim=0,
                dim_size=N_target
            )
        elif target_index == 'lr':
            msg_bond_left_target = self.bond_ffn_left_target(
                bond_attr_target,
                node_attr_environment[right_node_target],
                bond_time_target
            )
            msg_bond_left_target = scatter_sum(
                msg_bond_left_target,
                left_node_target,
                dim=0,
                dim_size=N_target
            )
        else:
            raise NotImplementedError
        msg_bond_left_target = msg_bond_left_target[left_node_target]

        if target_index is None:
            msg_bond_right_target = self.bond_ffn_right_target(
                bond_attr_target,
                node_attr_target[right_node_target],
                bond_time_target
            )
            msg_bond_right_target = scatter_sum(
                msg_bond_right_target,
                left_node_target,
                dim=0,
                dim_size=N_target
            )
        elif target_index == 'lr':
            msg_bond_right_target = self.bond_ffn_right_target(
                bond_attr_target,
                node_attr_target[left_node_target],
                bond_time_target
            )
            msg_bond_right_target = scatter_sum(
                msg_bond_right_target,
                right_node_target,
                dim=0,
                dim_size=node_attr_environment.size(0)
            )
        else:
            raise NotImplementedError

        msg_bond_right_target = msg_bond_right_target[right_node_target]

        node_attr_target_left = self.node_ffn_left(node_attr_target[left_node_target])
        node_attr_target_right = self.node_ffn_right(
            node_attr_target[right_node_target] if target_index is None
            else node_attr_environment[right_node_target]
        )

        bond_attr_target = self.self_ffn(bond_attr_target)

        if self.use_protein:
            left_node_cross, right_node_cross = bond_index_cross
            msg_bond_left_cross = self.bond_ffn_left_cross(
                bond_attr_cross,
                node_attr_environment[right_node_cross],
                bond_time_cross
            )
            msg_bond_left_cross = scatter_sum(
                msg_bond_left_cross,
                left_node_cross,
                dim=0,
                dim_size=N_target
            )
            msg_bond_left_cross = msg_bond_left_cross[left_node_target]

            bond_attr_target = torch.cat(
                [msg_bond_left_target,
                 msg_bond_right_target,
                 msg_bond_left_cross,
                 # msg_bond_right_cross,
                 node_attr_target_left,
                 node_attr_target_right,
                 bond_attr_target], dim=1
            )
        else:
            bond_attr_target = torch.cat(
                [msg_bond_left_target,
                 msg_bond_right_target,
                 node_attr_target_left,
                 node_attr_target_right,
                 bond_attr_target], dim=1
            )
        bond_attr_target = self.out_transform(bond_attr_target)

        return bond_attr_target


class PosUpdateBlock(torch.nn.Module):
    def __init__(self,
                 node_dim,
                 edge_dim,
                 sigma_emb_dim,
                 distance_emb_dim,
                 hidden_dim,
                 use_gate,
                 act_fn,

                 reflection_equiv,
                 use_protein=False,
                 ):
        super().__init__()

        self.use_sigma_emb = True if sigma_emb_dim is not None else False
        self.use_protein = use_protein
        self.reflection_equiv = reflection_equiv


        self.left_lin_edge = MLP(node_dim, edge_dim, hidden_dim, act_fn=act_fn, num_layer=2)
        self.right_lin_edge = MLP(node_dim, edge_dim, hidden_dim, act_fn=act_fn, num_layer=2)
        self.edge_lin = BondFFN(
            edge_dim, edge_dim, sigma_emb_dim, node_dim, use_gate, out_dim=1,
                                act_fn=act_fn,
                                distance_emb_dim=distance_emb_dim if self.use_sigma_emb else None
        )

        if self.use_protein:
            self.layer_node_dist_projection = Linear(node_dim + distance_emb_dim * 2, node_dim)

        if not self.reflection_equiv:
            if self.use_sigma_emb:
                self.cross_product_mlp = MLP(
                    in_dim=node_dim * 2 + edge_dim + sigma_emb_dim, out_dim=1,
                    hidden_dim=hidden_dim, num_layer=2, act_fn=act_fn,
                )
            else:
                self.cross_product_mlp = MLP(
                    in_dim=node_dim * 2 + edge_dim, out_dim=1,
                    hidden_dim=hidden_dim, num_layer=2, act_fn=act_fn,
                )
        else:
            self.cross_product_mlp = None

    def forward(self,
                dii_xt_xT,
                dii_xt_z,
                node_attr, edge_attr, edge_index,
                relative_vec, distance,
                coord_cross_product,
                bond_time_target,
                ):

        edge_index_left, edge_index_right = edge_index

        if dii_xt_xT is not None:
            node_attr = torch.cat([node_attr, dii_xt_xT, dii_xt_z], dim=-1)
            node_attr = self.layer_node_dist_projection(node_attr)

        left_feat = self.left_lin_edge(node_attr[edge_index_left])
        right_feat = self.right_lin_edge(node_attr[edge_index_right])

        weight_edge = self.edge_lin(
            edge_attr,
            left_feat * right_feat,
            bond_time_target if self.use_sigma_emb else None,
        )

        dir_vec = relative_vec / (distance.unsqueeze(-1) + 1e-6)
        force_edge = weight_edge * dir_vec / (distance.unsqueeze(-1) + 1.)

        if not self.reflection_equiv:
            input_tensor = torch.cat([node_attr[edge_index_left],
                                      node_attr[edge_index_right],
                                      edge_attr], dim=1)
            if self.use_sigma_emb:
                input_tensor = torch.cat([input_tensor, bond_time_target], dim=-1)
            phi_cross = self.cross_product_mlp(input_tensor)

            force_edge = force_edge + coord_cross_product * phi_cross

        delta_pos = scatter_sum(force_edge, edge_index_left, dim=0,
                                dim_size=node_attr.shape[0])
        return delta_pos


class IPABlock(torch.nn.Module):
    def __init__(
            self,
            node_dim: int,
            n_heads: int = 4,
            n_points: int = 4,
            hidden_dim: int | None = None,
            act_fn: str = "relu",
            distance_cutoff: float = None,
            distance_emb_dim: int = None,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.n_heads = n_heads
        self.n_points = n_points
        self.inner_dim = hidden_dim if hidden_dim is not None else node_dim

        assert (
                self.inner_dim % self.n_heads == 0
        ), f"inner_dim={self.inner_dim} must be divisible by n_heads={self.n_heads}"
        self.head_dim = self.inner_dim // self.n_heads

        self.q_proj = Linear(node_dim, self.inner_dim)
        self.k_proj = Linear(node_dim, self.inner_dim)
        self.v_proj = Linear(node_dim, self.inner_dim)
        self.out_proj = Linear(self.inner_dim, node_dim)

        self.point_proj = Linear(node_dim, n_points * 3)

        self.distance_cutoff = distance_cutoff
        self.distance_rbf = GaussianSmearing(
            start=0.0,
            stop=distance_cutoff,
            num_gaussians=distance_emb_dim
        )

        self.geom_mlp = Linear(distance_emb_dim, n_heads)
        self.geom_scale = torch.nn.Parameter(torch.tensor(1.0))

        self.ff = torch.nn.Sequential(
            Linear(node_dim, self.inner_dim * 4),
            NONLINEARITIES[act_fn],
            Linear(self.inner_dim * 4, node_dim),
        )
        self.ln1 = torch.nn.LayerNorm(node_dim)
        self.ln2 = torch.nn.LayerNorm(node_dim)

    def forward(
            self,
            h: torch.Tensor,
            pos: torch.Tensor,
            R: torch.Tensor,
            batch: torch.Tensor,
    ) -> torch.Tensor:
        N = h.size(0)

        h_norm = self.ln1(h)

        q = self.q_proj(h_norm).view(N, self.n_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(h_norm).view(N, self.n_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(h_norm).view(N, self.n_heads, self.head_dim).transpose(0, 1)
        d_k = float(self.head_dim) ** 0.5

        points_local = self.point_proj(h_norm).view(N, self.n_points, 3)

        points_global = torch.matmul(
            R, points_local.transpose(-1, -2)
        ).transpose(-1, -2)
        points_global = points_global + pos.unsqueeze(1)

        diff = points_global[:, None, :, :] - points_global[None, :, :, :]
        dist = diff.norm(dim=-1).mean(dim=-1)
        dist = torch.clamp(dist, min=1e-6, max=self.distance_cutoff)

        rbf_feat = self.distance_rbf(dist.view(-1)).view(
            dist.shape[0], dist.shape[1], -1
        )
        if dist.view(-1).max() > self.distance_cutoff:
            print(
                f"WARNING: dist in IPABlock {dist.view(-1).max()} IS LARGER THAN distance_cutoff {self.distance_cutoff}!!!")

        geom_bias = self.geom_mlp(rbf_feat)
        geom_bias = self.geom_scale * geom_bias.permute(2, 0, 1)

        logits = torch.matmul(q, k.transpose(-1, -2)) / d_k
        logits = logits + geom_bias

        batch = batch.to(device=logits.device)
        same_graph = (batch[:, None] == batch[None, :]).unsqueeze(0)  # [1,N,N]
        mask_value = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        logits = logits.masked_fill(~same_graph, mask_value)

        attn = torch.softmax(logits, dim=-1)
        attn = attn * same_graph.to(attn.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)


        h_attn = torch.matmul(attn, v)

        h_attn = h_attn.transpose(0, 1).contiguous().view(N, self.inner_dim)
        h_attn = self.out_proj(h_attn)

        h = h + h_attn
        h_ff = self.ff(self.ln2(h))
        h = h + h_ff

        return h


class CrossIPABlock(torch.nn.Module):
    def __init__(
            self,
            rec_dim: int,
            lig_dim: int,
            n_heads: int = 4,
            hidden_dim: int | None = None,
            act_fn: str = "relu",
            distance_cutoff: float = None,
            distance_emb_dim: int = None,
    ):
        super().__init__()
        self.rec_dim = rec_dim
        self.lig_dim = lig_dim
        self.n_heads = n_heads
        self.inner_dim = hidden_dim or rec_dim

        assert (
                self.inner_dim % self.n_heads == 0
        ), f"inner_dim={self.inner_dim} must be divisible by n_heads={self.n_heads}"
        self.head_dim = self.inner_dim // self.n_heads

        self.q_proj_rec = Linear(rec_dim, self.inner_dim)
        self.k_proj_lig = Linear(lig_dim, self.inner_dim)
        self.v_proj_lig = Linear(lig_dim, self.inner_dim)
        self.out_proj = Linear(self.inner_dim, rec_dim)

        self.distance_cutoff = distance_cutoff
        self.distance_rbf = GaussianSmearing(
            start=0.0,
            stop=distance_cutoff,
            num_gaussians=distance_emb_dim
        )

        self.geom_mlp = Linear(distance_emb_dim, n_heads)
        self.geom_scale = torch.nn.Parameter(torch.tensor(1.0))

        self.ffn = torch.nn.Sequential(
            Linear(rec_dim, self.inner_dim * 4),
            NONLINEARITIES[act_fn],
            Linear(self.inner_dim * 4, rec_dim),
        )
        self.ln1 = torch.nn.LayerNorm(rec_dim)
        self.ln2 = torch.nn.LayerNorm(rec_dim)

    def forward(
            self,
            rec_feat: torch.Tensor,
            rec_pos: torch.Tensor,
            lig_feat: torch.Tensor,
            lig_pos: torch.Tensor,
            rec_batch: torch.Tensor,
            lig_batch: torch.Tensor,
    ) -> torch.Tensor:
        N_res = rec_feat.size(0)
        N_lig = lig_feat.size(0)

        rec_norm = self.ln1(rec_feat)

        Q = self.q_proj_rec(rec_norm).view(
            N_res, self.n_heads, self.head_dim
        ).transpose(0, 1)
        K = self.k_proj_lig(lig_feat).view(
            N_lig, self.n_heads, self.head_dim
        ).transpose(0, 1)
        V = self.v_proj_lig(lig_feat).view(
            N_lig, self.n_heads, self.head_dim
        ).transpose(0, 1)

        dists = torch.cdist(rec_pos, lig_pos)
        dists = torch.clamp(dists, min=1e-6, max=self.distance_cutoff)

        rbf_feat = self.distance_rbf(dists.view(-1)).view(
            dists.shape[0], dists.shape[1], -1
        )

        geom_bias = self.geom_mlp(rbf_feat)
        geom_bias = self.geom_scale * geom_bias.permute(2, 0, 1)

        scale = float(self.head_dim) ** 0.5
        logits = torch.matmul(Q, K.transpose(-1, -2)) / scale
        logits = logits + geom_bias

        rec_batch = rec_batch.to(device=logits.device)
        lig_batch = lig_batch.to(device=logits.device)
        same_graph = (rec_batch[:, None] == lig_batch[None, :]).unsqueeze(0)  # [1,N_res,N_lig]
        mask_value = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        logits = logits.masked_fill(~same_graph, mask_value)

        attn = torch.softmax(logits, dim=-1)
        attn = attn * same_graph.to(attn.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        h_cross = torch.matmul(attn, V)

        h_cross = (
            h_cross.transpose(0, 1).contiguous().view(N_res, self.inner_dim)
        )
        h_cross = self.out_proj(h_cross)

        rec_feat = rec_feat + h_cross
        rec_ff = self.ffn(self.ln2(rec_feat))
        rec_feat = rec_feat + rec_ff

        return rec_feat


class LigTranslationFromApoHead(torch.nn.Module):
    def __init__(
            self,
            node_emb_dim,
            hidden_dim,
            act_fn,
            distance_cutoff,
            distance_emb_dim=32,
            num_heads=4,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_pair_bases = 2

        self.distance_expansion = GaussianSmearing(
            start=0.0,
            stop=distance_cutoff,
            num_gaussians=distance_emb_dim,
        )

        self.anchor_logits_mlp = MLP(
            in_dim=node_emb_dim + 1,
            out_dim=num_heads,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        # rec feat + anchor feat + lig ctx + dist rbf + 4 invariants
        pair_in_dim = (
                node_emb_dim +          # rec feat
                node_emb_dim +          # anchor feat
                (node_emb_dim + 1) +    # lig global ctx
                distance_emb_dim +      # pair distance rbf
                1 +
                1
        )

        self.rec_pair_logits_mlp = MLP(
            in_dim=pair_in_dim,
            out_dim=1,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )
        self.rec_pair_value_mlp = MLP(
            in_dim=pair_in_dim,
            out_dim=self.num_pair_bases,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        gate_in_dim = (
                (node_emb_dim + 1) +
                node_emb_dim +
                node_emb_dim +
                1 +  # anchor radius
                1  # basis norm
        )
        self.head_gate_mlp = MLP(
            in_dim=gate_in_dim,
            out_dim=1,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        self.out_scale = torch.nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _scatter_softmax_multihead(logits, batch):
        outs = []
        for h in range(logits.size(-1)):
            outs.append(scatter_softmax(logits[:, h], batch, dim=0))
        return torch.stack(outs, dim=-1)

    def forward(
            self,
            lig_node_feat,
            lig_coord_centered,
            lig_node_batch,
            rec_node_attr,
            rec_node_pos,   # [N_rec, 3], already hotspot-centered local coords
            rec_node_batch,
            rec_node_weight=None,
            hotspot_center=None,  # unused, kept only for API compatibility
    ):
        eps = 1e-6
        num_graphs = int(lig_node_batch.max().item()) + 1
        H = self.num_heads

        if rec_node_pos.numel() == 0:
            return lig_node_feat.new_zeros(num_graphs, 3)

        # --------------------------------------------------
        # ligand graph-level context
        # --------------------------------------------------
        lig_graph_feat = scatter_mean(
            lig_node_feat,
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B, D]

        lig_size = scatter_mean(
            (lig_coord_centered ** 2).sum(dim=-1, keepdim=True),
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        ).clamp_min(1e-8).sqrt()  # [B, 1]

        lig_ctx = torch.cat([lig_graph_feat, lig_size], dim=-1)  # [B, D+1]

        # --------------------------------------------------
        # ligand anchor summary (scalar-safe only)
        # no ligand vector is used as translation basis
        # --------------------------------------------------
        lig_radius = lig_coord_centered.norm(dim=-1, keepdim=True).clamp_min(eps)  # [N_lig,1]

        anchor_logits = self.anchor_logits_mlp(
            torch.cat([lig_node_feat, lig_radius], dim=-1)
        )  # [N_lig, H]

        anchor_alpha = self._scatter_softmax_multihead(
            anchor_logits, lig_node_batch
        )  # [N_lig, H]

        anchor_feat = scatter_sum(
            anchor_alpha.unsqueeze(-1) * lig_node_feat.unsqueeze(1),
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B, H, D]

        # safe scalar anchor size, not anchor position vector
        anchor_radius = scatter_sum(
            anchor_alpha.unsqueeze(-1) * lig_radius.unsqueeze(1),
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B, H, 1]

        # --------------------------------------------------
        # receptor local geometry (all in hotspot-local gauge)
        # --------------------------------------------------
        rec_graph_feat = scatter_mean(
            rec_node_attr,
            rec_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B, D]

        rec_pos_per_pair = rec_node_pos.unsqueeze(1).expand(-1, H, -1)  # [N_rec,H,3]
        rec_radius = rec_pos_per_pair.norm(dim=-1, keepdim=True).clamp_min(eps)  # [N_rec,H,1]
        rec_dir = rec_pos_per_pair / rec_radius  # [N_rec,H,3]

        rec_radius_rbf = self.distance_expansion(
            rec_radius.reshape(-1)
        ).view(rec_radius.size(0), H, -1)  # [N_rec,H,K]

        anchor_feat_per_rec = anchor_feat.index_select(0, rec_node_batch)      # [N_rec,H,D]
        anchor_radius_per_rec = anchor_radius.index_select(0, rec_node_batch)  # [N_rec,H,1]
        lig_ctx_per_rec = lig_ctx.index_select(0, rec_node_batch)              # [N_rec,D+1]

        # --------------------------------------------------
        # invariant inputs only
        # --------------------------------------------------
        pair_in = torch.cat([
            rec_node_attr.unsqueeze(1).expand(-1, H, -1),        # [N_rec,H,D]
            anchor_feat_per_rec,                                 # [N_rec,H,D]
            lig_ctx_per_rec.unsqueeze(1).expand(-1, H, -1),      # [N_rec,H,D+1]
            rec_radius_rbf,                                      # [N_rec,H,K]
            rec_radius,                                          # [N_rec,H,1]
            anchor_radius_per_rec,                               # [N_rec,H,1]
        ], dim=-1)  # [N_rec,H,F]

        pair_in_flat = pair_in.reshape(-1, pair_in.size(-1))

        pair_logits = self.rec_pair_logits_mlp(pair_in_flat).view(-1, H)  # [N_rec,H]
        pair_values = torch.tanh(
            self.rec_pair_value_mlp(pair_in_flat)
        ).view(-1, H, self.num_pair_bases)  # [N_rec,H,2]

        if rec_node_weight is not None:
            pair_logits = pair_logits + rec_node_weight.clamp_min(1e-8).log().unsqueeze(-1)

        rec_alpha = self._scatter_softmax_multihead(pair_logits, rec_node_batch)  # [N_rec,H]

        # --------------------------------------------------
        # equivariant bases: hotspot-local only
        # --------------------------------------------------
        pair_bases = torch.stack([
            rec_pos_per_pair,   # basis 0: local position vector
            rec_dir,            # basis 1: local unit direction
        ], dim=2)  # [N_rec,H,2,3]

        pair_update = (
            rec_alpha.unsqueeze(-1).unsqueeze(-1) *
            pair_values.unsqueeze(-1) *
            pair_bases
        ).sum(dim=2)  # [N_rec,H,3]

        basis = scatter_sum(
            pair_update,
            rec_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B,H,3]

        gate_in = torch.cat([
            lig_ctx.unsqueeze(1).expand(-1, H, -1),                  # [B,H,D+1]
            rec_graph_feat.unsqueeze(1).expand(-1, H, -1),           # [B,H,D]
            anchor_feat,                                             # [B,H,D]
            anchor_radius,                                           # [B,H,1]
            basis.norm(dim=-1, keepdim=True),                        # [B,H,1]
        ], dim=-1)

        gate = torch.sigmoid(
            self.head_gate_mlp(gate_in.reshape(-1, gate_in.size(-1)))
        ).view(num_graphs, H, 1)

        translation_residual = self.out_scale * (gate * basis).sum(dim=1)  # [B,3]
        return translation_residual


class LigTranslationRefineHead(torch.nn.Module):
    def __init__(
            self,
            node_emb_dim,
            sigma_emb_dim,
            hidden_dim,
            act_fn,
            distance_cutoff,
            distance_emb_dim,
            num_heads=8,
            max_step=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.max_step = max_step
        self.num_pair_bases = 3

        self.use_sigma_emb = sigma_emb_dim is not None
        self.sigma_emb_dim = sigma_emb_dim if sigma_emb_dim is not None else 0

        self.distance_expansion = GaussianSmearing(
            start=0.0,
            stop=distance_cutoff,
            num_gaussians=distance_emb_dim,
        )

        pair_in_dim = (
                node_emb_dim +          # lig feat
                node_emb_dim +          # rec feat
                (node_emb_dim + 1) +    # lig global ctx
                node_emb_dim +          # rec graph feat
                distance_emb_dim +      # cross dist rbf
                4                       # rec_radius, lig_radius, dist, cos(rec, lig)
        )

        self.pair_logits_mlp = MLP(
            in_dim=pair_in_dim,
            out_dim=num_heads,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )
        self.pair_value_mlp = MLP(
            in_dim=pair_in_dim,
            out_dim=num_heads * self.num_pair_bases,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        gate_in_dim = (
                (node_emb_dim + 1) +
                node_emb_dim +
                (sigma_emb_dim if self.use_sigma_emb else 0) +
                1
        )
        self.head_gate_mlp = MLP(
            in_dim=gate_in_dim,
            out_dim=1,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        self.out_scale = torch.nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _scatter_softmax_multihead(logits, batch):
        outs = []
        for h in range(logits.size(-1)):
            outs.append(scatter_softmax(logits[:, h], batch, dim=0))
        return torch.stack(outs, dim=-1)

    def forward(
            self,
            lig_node_feat,
            lig_coord_centered,      # [N_lig,3]
            lig_node_batch,          # [N_lig]
            rec_node_attr,
            rec_node_pos,            # [N_rec,3], absolute coords in current gauge
            rec_node_batch,
            current_translation,     # [B,3]
            lr_edge_index,           # [2,E], lig_idx -> rec_idx
            lr_edge_time_embedding=None
    ):
        eps = 1e-6
        num_graphs = int(torch.maximum(
            lig_node_batch.max(),
            rec_node_batch.max()
        ).item()) + 1
        H = self.num_heads

        if lr_edge_index.numel() == 0:
            return current_translation.new_zeros(num_graphs, 3)

        # ligand graph context
        lig_graph_feat = scatter_mean(
            lig_node_feat,
            lig_node_batch,
            dim=0,
            dim_size=num_graphs
        )  # [B,D]

        lig_size = scatter_mean(
            (lig_coord_centered ** 2).sum(dim=-1, keepdim=True),
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        ).clamp_min(1e-8).sqrt()  # [B,1]

        lig_ctx = torch.cat([lig_graph_feat, lig_size], dim=-1)  # [B,D+1]

        rec_graph_feat = scatter_mean(
            rec_node_attr,
            rec_node_batch,
            dim=0,
            dim_size=num_graphs
        )  # [B,D]

        lig_idx, rec_idx = lr_edge_index[0], lr_edge_index[1]
        edge_batch = lig_node_batch.index_select(0, lig_idx)  # [E]

        # ---- absolute positions on edges ----
        rec_pos_e_abs = rec_node_pos.index_select(0, rec_idx)                 # [E,3]
        lig_pos_e_local = lig_coord_centered.index_select(0, lig_idx)         # [E,3]
        trans_e = current_translation.index_select(0, edge_batch)             # [E,3]

        # ---- move everything to current-translation-centered local gauge ----
        rec_pos_e_local = rec_pos_e_abs - trans_e                             # [E,3]
        lig_pos_e_local = lig_pos_e_local                                     # [E,3]

        # pair geometry in same local gauge
        rel = rec_pos_e_local - lig_pos_e_local                               # [E,3]
        dist = rel.norm(dim=-1, keepdim=True).clamp_min(eps)                  # [E,1]
        dist_rbf = self.distance_expansion(dist.squeeze(-1))                  # [E,K]

        rec_radius_local = rec_pos_e_local.norm(dim=-1, keepdim=True).clamp_min(eps)  # [E,1]
        lig_radius_local = lig_pos_e_local.norm(dim=-1, keepdim=True).clamp_min(eps)  # [E,1]

        rel_dir = rel / dist
        rec_dir_local = rec_pos_e_local / rec_radius_local
        lig_dir_local = lig_pos_e_local / lig_radius_local
        cos_local = (rec_dir_local * lig_dir_local).sum(dim=-1, keepdim=True)  # [E,1]

        pair_in = torch.cat([
            lig_node_feat.index_select(0, lig_idx),
            rec_node_attr.index_select(0, rec_idx),
            lig_ctx.index_select(0, edge_batch),
            rec_graph_feat.index_select(0, edge_batch),
            dist_rbf,
            rec_radius_local,
            lig_radius_local,
            dist,
            cos_local,
        ], dim=-1)  # [E,F]

        logits = self.pair_logits_mlp(pair_in)  # [E,H]
        values = torch.tanh(
            self.pair_value_mlp(pair_in)
        ).view(-1, H, self.num_pair_bases)      # [E,H,3]

        alpha = self._scatter_softmax_multihead(logits, edge_batch)  # [E,H]

        # equivariant vector bases in local gauge
        pair_bases = torch.stack([
            rel_dir,
            rec_dir_local,
            lig_dir_local,
        ], dim=1)  # [E,3,3]
        pair_bases = pair_bases.unsqueeze(1).expand(-1, H, -1, -1)  # [E,H,3,3]

        basis = scatter_sum(
            (
                alpha.unsqueeze(-1).unsqueeze(-1) *
                values.unsqueeze(-1) *
                pair_bases
            ).sum(dim=2),
            edge_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B,H,3]

        gate_feats = [
            lig_ctx.unsqueeze(1).expand(-1, H, -1),
            rec_graph_feat.unsqueeze(1).expand(-1, H, -1),
            basis.norm(dim=-1, keepdim=True),
        ]

        if self.use_sigma_emb:
            if lr_edge_time_embedding is None:
                sigma_graph_feat = lig_ctx.new_zeros(num_graphs, self.sigma_emb_dim)
            else:
                sigma_graph_feat = scatter_mean(
                    lr_edge_time_embedding,
                    edge_batch,
                    dim=0,
                    dim_size=num_graphs,
                )
            gate_feats.append(
                sigma_graph_feat.unsqueeze(1).expand(-1, H, -1)
            )

        gate_in = torch.cat(gate_feats, dim=-1)
        gate = torch.sigmoid(
            self.head_gate_mlp(gate_in.reshape(-1, gate_in.size(-1)))
        ).view(num_graphs, H, 1)

        delta = self.out_scale * (gate * basis).sum(dim=1)

        if self.max_step is not None:
            delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(self.max_step / delta_norm, max=1.0)
            delta = delta * scale

        return delta
