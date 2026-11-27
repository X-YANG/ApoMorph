import torch
# from torch_scatter import scatter_mean
from diffusion.equivariant_graph import EquivariantGraph
import torch.nn.functional as F
from diffusion.nn import MLP
from utils.general_utils import (assert_mean_zero_with_mask, remove_mean_batch,
                                 soft_clamp7,
                                 normalize_emb)


class EGNN_AutoEncoder(torch.nn.Module):
    def __init__(
            self,
            # training_stage,
            node_emb_dim,
            edge_emb_dim,
            node_hidden_dim,
            edge_hidden_dim,
            lig_node_latent_dim,
            lig_edge_latent_dim,
            encoder_num_blocks,
            decoder_num_blocks,
            use_gate,
            distance_emb_dim,

            lig_lig_distance_cutoff,

            act_fn,
            reflection_equiv
    ):
        super().__init__()

        self.lig_encoder = EquivariantGraph(
            node_dim=node_hidden_dim,
            edge_dim=edge_hidden_dim,
            sigma_emb_dim=None,
            num_blocks=encoder_num_blocks,
            use_gate=use_gate,

            distance_emb_dim=distance_emb_dim,
            lig_lig_distance_cutoff=lig_lig_distance_cutoff,
            lig_pro_distance_cutoff=None,
            pro_pro_distance_cutoff=None,

            act_fn=act_fn,

            use_protein=False,
            torsion_in_uv_domain=False,
            reflection_equiv=reflection_equiv,
        )
        self.lig_decoder = EquivariantGraph(
            node_dim=node_hidden_dim,
            edge_dim=edge_hidden_dim,
            sigma_emb_dim=None,
            num_blocks=decoder_num_blocks,
            use_gate=use_gate,

            distance_emb_dim=distance_emb_dim,

            lig_lig_distance_cutoff=lig_lig_distance_cutoff,
            lig_pro_distance_cutoff=None,
            pro_pro_distance_cutoff=None,

            act_fn=act_fn,

            use_protein=False,
            torsion_in_uv_domain=False,
            reflection_equiv=reflection_equiv,
        )

        self.encoder_first_node_layer = torch.nn.Linear(node_emb_dim, node_hidden_dim)
        self.encoder_first_edge_layer = torch.nn.Linear(edge_emb_dim, edge_hidden_dim)
        self.encoder_final_node_mlp = MLP(
            node_hidden_dim,
            lig_node_latent_dim * 2,
            node_hidden_dim, act_fn=act_fn)
        self.encoder_coord_logsig_mlp = MLP(
            node_hidden_dim, 1, node_hidden_dim, act_fn=act_fn
        )
        self.encoder_final_edge_mlp = MLP(
            edge_hidden_dim,
            lig_edge_latent_dim * 2,
            edge_hidden_dim, act_fn=act_fn)

        self.decoder_first_node_layer = torch.nn.Linear(lig_node_latent_dim, node_hidden_dim)
        self.decoder_first_edge_layer = torch.nn.Linear(lig_edge_latent_dim, edge_hidden_dim)
        self.decoder_final_node_mlp = MLP(
            node_hidden_dim,
            node_emb_dim,
            node_hidden_dim, act_fn=act_fn)
        self.decoder_final_edge_mlp = MLP(
            edge_hidden_dim,
            edge_emb_dim,
            edge_hidden_dim, act_fn=act_fn)

        self.register_buffer('lig_node_latent_dim', torch.tensor(int(lig_node_latent_dim)))
        self.register_buffer('lig_edge_latent_dim', torch.tensor(int(lig_edge_latent_dim)))
        self.register_buffer('node_emb_dim', torch.tensor(float(node_emb_dim)))
        self.register_buffer('edge_emb_dim', torch.tensor(float(edge_emb_dim)))

    def encode(self, lig, lig_coord_0_centered, lig_edge_0, sample=True):
        assert_mean_zero_with_mask(lig_coord_0_centered, lig['mask']['lig_coord'])

        lig_node_attr = self.encoder_first_node_layer(lig['lig_node']['0'])
        lig_edge_attr = self.encoder_first_edge_layer(lig_edge_0)

        num_graphs = int(lig['mask']['lig_coord'].max().item()) + 1
        zero_translation = lig_coord_0_centered.new_zeros(num_graphs, 3)
        z_lig_node_attr, z_lig_edge_attr, z_lig_coord_attr, _ = self.lig_encoder(
            ligand=lig,
            lig_coord_t_centered=lig_coord_0_centered,
            lig_translation_t=zero_translation,

            lig_node_attr=lig_node_attr,
            lig_edge_attr=lig_edge_attr,
            lig_coord_T=None,

            lig_node_time_embedding=None,
            lig_edge_time_embedding=None,
        )

        z_lig_coord_mu_ = soft_clamp7(z_lig_coord_attr)
        z_lig_coord_mu_ = remove_mean_batch(z_lig_coord_mu_, lig['mask']['lig_coord'])

        z_lig_coord_raw_sig = self.encoder_coord_logsig_mlp(z_lig_node_attr)
        z_lig_coord_log_sig = soft_clamp7(z_lig_coord_raw_sig)
        z_lig_coord_sig = torch.exp(z_lig_coord_log_sig) + 0.01

        z_lig_coord_eps = torch.randn_like(z_lig_coord_mu_)
        z_lig_coord_noise = z_lig_coord_sig * z_lig_coord_eps
        z_lig_coord_noise = remove_mean_batch(z_lig_coord_noise, lig['mask']['lig_coord'])

        if sample:
            z_lig_coord_centered = z_lig_coord_mu_ + z_lig_coord_noise
        else:
            z_lig_coord_centered = z_lig_coord_mu_

        z_lig_coord_centered = remove_mean_batch(z_lig_coord_centered, lig['mask']['lig_coord'])

        # Node
        node_final_ = self.encoder_final_node_mlp(z_lig_node_attr)
        node_latent_dim = int(self.lig_node_latent_dim.item())
        z_lig_node_mu_ = node_final_[:, :node_latent_dim]
        z_lig_node_mu_ = soft_clamp7(z_lig_node_mu_)
        z_lig_node_log_sig = soft_clamp7(node_final_[:, node_latent_dim:])
        z_lig_node_sig = torch.exp(z_lig_node_log_sig) + 0.01
        z_lig_node_eps = torch.randn_like(z_lig_node_mu_)
        if sample:
            z_lig_node = z_lig_node_mu_ + z_lig_node_sig * z_lig_node_eps
        else:
            z_lig_node = z_lig_node_mu_

        # Half_Edge
        lig_halfedges = z_lig_edge_attr.shape[0] // 2

        edge_final_ = self.encoder_final_edge_mlp(
            0.5 * (z_lig_edge_attr[:lig_halfedges] + z_lig_edge_attr[lig_halfedges:])
        )
        z_lig_halfedge_mu_, z_lig_halfedge_log_sig = torch.chunk(edge_final_, 2, dim=1)
        z_lig_halfedge_mu_ = soft_clamp7(z_lig_halfedge_mu_)
        z_lig_halfedge_log_sig = soft_clamp7(z_lig_halfedge_log_sig)
        z_lig_halfedge_sig = torch.exp(z_lig_halfedge_log_sig) + 0.01
        z_lig_halfedge_eps = torch.randn_like(z_lig_halfedge_mu_)
        if sample:
            z_lig_halfedge = z_lig_halfedge_mu_ + z_lig_halfedge_sig * z_lig_halfedge_eps
        else:
            z_lig_halfedge = z_lig_halfedge_mu_

        return {
            'z_coord': z_lig_coord_centered,
            'z_node': z_lig_node,
            'z_halfedge': z_lig_halfedge,
            'posterior': {
                'coord_mu': z_lig_coord_mu_,
                'coord_sig': z_lig_coord_sig,
                'coord_log_sig': z_lig_coord_log_sig,

                'node_mu': z_lig_node_mu_,
                'node_sig': z_lig_node_sig,
                'node_log_sig': z_lig_node_log_sig,

                'halfedge_mu': z_lig_halfedge_mu_,
                'halfedge_sig': z_lig_halfedge_sig,
                'halfedge_log_sig': z_lig_halfedge_log_sig,
            }
        }

    def decode(self, lig):
        assert_mean_zero_with_mask(
            lig['lig_coord']['z_centered'],
            lig['mask']['lig_coord']
        )

        lig_node_attr = self.decoder_first_node_layer(lig['lig_node']['z'])
        lig_edge_attr = self.decoder_first_edge_layer(lig['lig_edge']['z'])

        # Decoder output.
        num_graphs = int(lig['mask']['lig_coord'].max().item()) + 1
        zero_translation = lig['lig_coord']['z_centered'].new_zeros(num_graphs, 3)

        T_lig_node_attr, T_lig_edge_attr, T_lig_coord_centered, _ = self.lig_decoder(
            ligand=lig,
            lig_coord_t_centered=lig['lig_coord']['z_centered'],
            lig_translation_t=zero_translation,
            lig_node_attr=lig_node_attr,
            lig_edge_attr=lig_edge_attr,
            lig_coord_T=None,

            lig_node_time_embedding=None,
            lig_edge_time_embedding=None,
        )

        # Coords
        assert_mean_zero_with_mask(T_lig_coord_centered, lig['mask']['lig_coord'])

        # Node
        T_lig_node = self.decoder_final_node_mlp(T_lig_node_attr)

        lig_halfedges = T_lig_edge_attr.shape[0] // 2
        T_lig_halfedge = self.decoder_final_edge_mlp(
            0.5 * (T_lig_edge_attr[:lig_halfedges] + T_lig_edge_attr[lig_halfedges:])
        )
        T_lig_node = normalize_emb(T_lig_node, dim=-1) * self.node_emb_dim.sqrt()
        T_lig_halfedge = normalize_emb(T_lig_halfedge, dim=-1) * self.edge_emb_dim.sqrt()

        return T_lig_coord_centered, T_lig_node, T_lig_halfedge
