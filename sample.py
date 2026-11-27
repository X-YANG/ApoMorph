import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import torch
from Bio.PDB import PDBIO

from diffusion.lightning_bridge import LightningBridge
from utils.general_utils import (
    write_ligands_sdf,
    write_holo_pdb,
    write_holo_chain_pdb,
    save_json
)
from analysis.visualization import visualize, visualize_chains

torch.serialization.add_safe_globals([argparse.Namespace])

torch.set_float32_matmul_precision('high')


def to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_device(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(to_device(v, device) for v in x)
    return x


def fmt_value(x):
    if isinstance(x, float):
        return f"{x:g}"
    return str(x)


def load_targets(args) -> List[Dict[str, Any]]:
    if args.targets_csv is None:
        return [{
            "target_name": Path(args.pdbfile).stem,
            "pdbfile": args.pdbfile,
            "ref_ligand": args.ref_ligand,
            "resi_list": args.resi_list,
        }]

    targets = []
    with open(args.targets_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            resi_list = row.get("resi_list", "").strip()
            if resi_list:
                resi_list = [x.strip() for x in resi_list.split(";") if x.strip()]
            else:
                resi_list = None

            ref_ligand = row.get("ref_ligand", None)
            if ref_ligand is not None and str(ref_ligand).strip() == "":
                ref_ligand = None

            targets.append({
                "target_name": row.get("target_name", Path(row["pdbfile"]).stem),
                "pdbfile": row["pdbfile"],
                "ref_ligand": ref_ligand,
                "resi_list": resi_list,
            })
    return targets


def build_run_name(args):
    name_parts = [
        datetime.now().strftime("%m%d%H%M"),
        f"init-{args.latent_init_mode}",
        f"liS{fmt_value(args.latent_init_sigma)}",
        f"lN{fmt_value(args.latent_sampling_steps)}",
        f"cS{fmt_value(args.sigma_max)}",
        f"cN{fmt_value(args.complex_sampling_steps)}",
        f"w{fmt_value(args.guidance)}",
    ]

    if args.use_2nd_order_correction:
        name_parts.append(f"s{fmt_value(args.churn_step_ratio)}")

    if not args.use_2nd_order_correction:
        solver = "em"
    elif args.deterministic_Heun:
        solver = "dheun"
    else:
        solver = "heun"
    name_parts.append(solver)

    return "_".join(name_parts)


def make_dirs(run_dir: Path, overwrite: bool = False):
    out_lig = run_dir / "ligands_sdf"
    out_pocket = run_dir / "pockets_pdb"
    out_holo = run_dir / "holo_pdb"
    out_chain = run_dir / "holo_chain_pdb"
    out_graph = run_dir / "ligands_graph"
    out_chain_graph = run_dir / "ligands_chain_graph"
    out_pairs = run_dir / "pairs"

    for p in [out_lig, out_pocket, out_holo, out_chain, out_graph, out_chain_graph, out_pairs]:
        p.mkdir(parents=True, exist_ok=overwrite)

    return {
        "out_lig": out_lig,
        "out_pocket": out_pocket,
        "out_holo": out_holo,
        "out_chain": out_chain,
        "out_graph": out_graph,
        "out_chain_graph": out_chain_graph,
        "out_pairs": out_pairs,
    }


def save_structure_pdb(structure, out_file: Path):
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_file))


def save_pair(output_dir: Path, idx: int, ligand_obj, pocket_struct):
    # 1) ligand sdf
    write_ligands_sdf([ligand_obj], output_dir, prefix=str(idx))

    generated_sdf = output_dir / f"{idx}_0.sdf"
    target_sdf = output_dir / f"{idx}_ligand.sdf"
    if generated_sdf.exists():
        generated_sdf.rename(target_sdf)
    else:
        fallback_sdf = output_dir / f"{idx}.sdf"
        if fallback_sdf.exists():
            fallback_sdf.rename(target_sdf)

    # 2) pocket pdb
    pocket_pdb = output_dir / f"{idx}_pocket.pdb"
    save_structure_pdb(pocket_struct, pocket_pdb)

    return {
        "index": idx,
        "ligand_file": target_sdf.name,
        "pocket_file": pocket_pdb.name,
    }


def collect_bond_source_counts(ligand_objs):
    counts = {"diffusion": 0, "ligan": 0, "raw": 0, "openbabel": 0, "unknown": 0}
    for obj in ligand_objs:
        src = getattr(obj, "bond_source", None)
        if src not in counts:
            src = "unknown"
        counts[src] += 1
    total = sum(counts.values())
    counts["total"] = total
    counts["diffusion_or_raw_ratio"] = round(
        (counts["diffusion"] + counts["raw"]) / total, 6
    ) if total > 0 else 0.0
    return counts


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ckpt", type=str, required=True, help="Lightning 保存的 .ckpt 路径")

    parser.add_argument('--pdbfile', type=str, default=None)
    parser.add_argument('--resi_list', type=str, nargs='+', default=None)
    parser.add_argument('--ref_ligand', type=str, default=None)
    parser.add_argument('--dist_cutoff', type=int, default=10)

    parser.add_argument('--targets_csv', type=Path, default=None,
                        help='multiple proteins。colum: target_name,pdbfile,ref_ligand,resi_list')

    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument('--num_nodes_lig', type=int, default=None)

    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--relax', action='store_true')
    parser.add_argument('--all_frags', action='store_true')
    parser.add_argument('--resamplings', type=int, default=10)
    parser.add_argument('--jump_length', type=int, default=1)

    parser.add_argument('--n_samples', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--lig_n_nodes_bias', type=int, default=0)
    parser.add_argument('--lig_n_nodes_min', type=int, default=0)

    parser.add_argument('--latent_sampling_steps', type=int, default=500)
    parser.add_argument('--complex_sampling_steps', type=int, default=500)
    parser.add_argument('--sigma_min', type=float, default=0.002)
    parser.add_argument('--sigma_max', type=float, default=80.0)

    parser.add_argument('--n_samples_to_keep_chain', type=int, default=0)
    parser.add_argument('--rho', type=int, default=7)

    parser.add_argument('--churn_step_ratio', type=float, default=0.33) # Lowering this index can increase the legality rate of the generated molecules.
    parser.add_argument('--guidance', type=float, default=0.5)
    parser.add_argument('--datadir', type=str, default='./dataset')  # Change this to the path to the processed_crossdocked dataset folder.

    parser.add_argument(
        '--use_2nd_order_correction',
        action=argparse.BooleanOptionalAction,
        default=False
    )
    parser.add_argument(
        '--deterministic_Heun',
        action=argparse.BooleanOptionalAction,
        default=True
    )
    parser.add_argument('--n_chain_steps_in_one_molecule_to_save', type=int, default=5)
    parser.add_argument(
        '--save_holo_chains',
        action=argparse.BooleanOptionalAction,
        default=True
    )

    parser.add_argument('--device', type=str, default="cpu")



    parser.add_argument(
        '--latent_init_mode',
        type=str,
        default='retrieval',
        choices=['gaussian', 'retrieval'],
    )
    parser.add_argument('--latent_init_sigma', type=float, default=0.8)
    parser.add_argument('--latent_bank_cache', type=str, default=None)
    parser.add_argument('--latent_bank_topk', type=int, default=None)

    parser.add_argument(
        '--latent_bank_rebuild',
        action=argparse.BooleanOptionalAction,
        default=False
    )
    parser.add_argument(
        '--latent_bank_encoder_sample',
        action=argparse.BooleanOptionalAction,
        default=False
    )
    parser.add_argument(
        '--latent_bank_random_topk',
        action=argparse.BooleanOptionalAction,
        default=True
    )
    parser.add_argument(
        '--latent_clamp_in_sampler',
        action=argparse.BooleanOptionalAction,
        default=False
    )
    parser.add_argument('--latent_clamp_value', type=float, default=3.0)


    args = parser.parse_args()

    if args.n_samples_to_keep_chain > 0:
        assert args.n_chain_steps_in_one_molecule_to_save < args.complex_sampling_steps
    args.batch_size = min(args.batch_size, args.n_samples)
    assert args.n_samples_to_keep_chain <= args.n_samples

    if args.targets_csv is None:
        assert args.pdbfile is not None, "single target mode nees --pdbfile"
        assert (args.resi_list is None) ^ (args.ref_ligand is None), "resi_list or ref_ligand "

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    n_batches, remainder = divmod(args.n_samples, args.batch_size)
    sample_sizes = (
        n_batches * [args.batch_size] + [remainder]
        if remainder != 0
        else n_batches * [args.batch_size]
    )

    total_n_samples_to_keep_chain = args.n_samples_to_keep_chain
    n_samples_to_keep_chain = []
    for bs in sample_sizes:
        keep_i = min(total_n_samples_to_keep_chain, bs)
        n_samples_to_keep_chain.append(keep_i)
        total_n_samples_to_keep_chain -= keep_i

    assert sum(n_samples_to_keep_chain) == args.n_samples_to_keep_chain

    print("Loading model...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    saved_args = LightningBridge._ns_get(hp, "args", hp)
    saved_args = LightningBridge._to_namespace(saved_args)
    dataset_infos = LightningBridge._ns_get(hp, "dataset_infos", None)
    if args.datadir is not None:
        saved_args.general.datadir = args.datadir

    model = LightningBridge(args=saved_args, dataset_infos=dataset_infos)
    state_dict = model._sanitize_state_dict_for_latent_stats(ckpt["state_dict"])
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("missing:", missing)
    print("unexpected:", unexpected)
    model._load_latent_ema_from_checkpoint_dict(ckpt)
    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    assert model.latent_diffusion is not None, "Need stage2 checkpoint"
    assert bool(model.latent_mean_initialized.item()), "latent stats not initialized in checkpoint"
    print("latent_mean_initialized:", bool(model.latent_mean_initialized.item()))
    print("latent_node_scale mean:", float(model.latent_node_scale.mean()))
    print("latent_halfedge_scale mean:", float(model.latent_halfedge_scale.mean()))
    print("latent_coord_scale:", float(model.latent_coord_scale))

    if args.latent_bank_cache is None:
        args.latent_bank_cache = str(
            Path(args.ckpt).expanduser().resolve().parent.parent / f"{Path(args.ckpt).stem}_latent_bank.pt"
        )

    if args.latent_init_mode == "retrieval":
        print(f"Preparing latent bank: {args.latent_bank_cache}")
        model.prepare_latent_bank(
            cache_file=args.latent_bank_cache,
            encoder_sample=args.latent_bank_encoder_sample,
            # max_per_size=args.latent_bank_max_per_size,
            force_rebuild=args.latent_bank_rebuild,
        )

    targets = load_targets(args)
    run_name = build_run_name(args)

    for target in targets:
        pdb_id = target["target_name"]
        target_pdbfile = target["pdbfile"]
        target_ref_ligand = target["ref_ligand"]
        target_resi_list = target["resi_list"]

        print(f"\n===== Sampling target: {pdb_id} =====")
        run_dir = Path(args.outdir) / pdb_id / run_name
        out_dirs = make_dirs(run_dir, overwrite=args.overwrite)

        meta = {
            "target_name": pdb_id,
            "pdbfile": target_pdbfile,
            "ref_ligand": target_ref_ligand,
            "resi_list": target_resi_list,
            "n_samples": args.n_samples,
            "batch_size": args.batch_size,
            "latent_sampling_steps": args.latent_sampling_steps,
            "complex_sampling_steps": args.complex_sampling_steps,
            "sigma_min": args.sigma_min,
            "sigma_max": args.sigma_max,
            "rho": args.rho,
            "guidance": args.guidance,
            "churn_step_ratio": args.churn_step_ratio,
            "latent_init_mode": args.latent_init_mode,
            "latent_init_sigma": args.latent_init_sigma,
            "latent_bank_cache": args.latent_bank_cache,
            "latent_bank_topk": args.latent_bank_topk,
            "dist_cutoff": args.dist_cutoff,
        }
        save_json(meta, run_dir / "run_meta.json")

        if args.num_nodes_lig is not None:
            num_nodes_lig = torch.ones(args.n_samples, dtype=int) * args.num_nodes_lig
        else:
            num_nodes_lig = None

        pair_records = []
        global_idx = 0

        bond_source_totals = {"diffusion": 0, "ligan": 0, "raw": 0,
                              "openbabel": 0, "unknown": 0}

        old_pdbfile = args.pdbfile
        old_ref_ligand = args.ref_ligand
        old_resi_list = args.resi_list

        try:
            args.pdbfile = target_pdbfile
            args.ref_ligand = target_ref_ligand
            args.resi_list = target_resi_list

            for i in range(len(sample_sizes)):
                keep_chain_i = n_samples_to_keep_chain[i]

                cur_num_nodes_lig = None
                if num_nodes_lig is not None:
                    start = sum(sample_sizes[:i])
                    end = start + sample_sizes[i]
                    cur_num_nodes_lig = num_nodes_lig[start:end]

                (
                    sampled_ligand_batch,
                    sampled_pockets_batch,
                    sampled_holo_complexes_batch,
                    sampled_ligand_chains_batch,
                    sampled_holo_complexes_chains_batch,
                ) = model.generation_given_pocket(
                    pdb_file=target_pdbfile,
                    n_samples=sample_sizes[i],
                    n_samples_to_keep_chain=keep_chain_i,
                    args=args,
                    pocket_ids=target_resi_list,
                    num_nodes_lig=cur_num_nodes_lig,
                )

                batch_size_actual = len(sampled_ligand_batch)
                print(f"[{pdb_id}] Finish batch {i + 1}/{len(sample_sizes)} "
                      f"(batch_size={batch_size_actual}, global_start={global_idx})")

                batch_counts = collect_bond_source_counts(sampled_ligand_batch)
                for k in bond_source_totals:
                    bond_source_totals[k] += batch_counts.get(k, 0)
                print(f"[{pdb_id}] Batch {i + 1} bond_source: "
                      f"diffusion={batch_counts['diffusion']}, "
                      f"raw={batch_counts['raw']}, openbabel={batch_counts['openbabel']}, "
                      f"unknown={batch_counts['unknown']}")

                write_ligands_sdf(
                    sampled_ligand_batch,
                    out_dirs["out_lig"],
                    prefix=f"lig_batch_{i:04d}"
                )

                for j, pocket_struct in enumerate(sampled_pockets_batch):
                    save_structure_pdb(
                        pocket_struct,
                        out_dirs["out_pocket"] / f"pocket_{global_idx + j}.pdb"
                    )

                write_holo_pdb(
                    sampled_holo_complexes_batch,
                    out_dirs["out_holo"],
                    prefix=f"holo_batch_{i:04d}"
                )

                if sampled_holo_complexes_chains_batch is not None and len(sampled_holo_complexes_chains_batch) > 0:
                    write_holo_chain_pdb(
                        sampled_holo_complexes_chains_batch,
                        out_dirs["out_chain"],
                        prefix=f"holo_chain_batch_{i:04d}"
                    )

                for j, (ligand_obj, pocket_struct) in enumerate(zip(sampled_ligand_batch, sampled_pockets_batch)):
                    rec = save_pair(out_dirs["out_pairs"], global_idx + j, ligand_obj, pocket_struct)
                    pair_records.append(rec)

                save_json(pair_records, run_dir / "pairs_manifest.json")

                batch_graph_dir = out_dirs["out_graph"] / f"batch_{i:04d}"
                batch_graph_dir.mkdir(parents=True, exist_ok=True)
                _ = visualize(
                    batch_graph_dir,
                    sampled_ligand_batch,
                    file_prefix=f"sampled_molecule_batch_{i:04d}"
                )

                if sampled_ligand_chains_batch is not None and len(sampled_ligand_chains_batch) > 0:
                    batch_chain_graph_dir = out_dirs["out_chain_graph"] / f"batch_{i:04d}"
                    batch_chain_graph_dir.mkdir(parents=True, exist_ok=True)
                    _ = visualize_chains(batch_chain_graph_dir, sampled_ligand_chains_batch)

                global_idx += batch_size_actual

        finally:
            args.pdbfile = old_pdbfile
            args.ref_ligand = old_ref_ligand
            args.resi_list = old_resi_list

            bond_source_totals["total"] = sum(
                v for k, v in bond_source_totals.items() if k != "total"
            )
            bond_source_totals["diffusion_or_raw_ratio"] = round(
                (bond_source_totals["diffusion"] + bond_source_totals["raw"])
                / bond_source_totals["total"], 6
            ) if bond_source_totals["total"] > 0 else 0.0

            bond_source_manifest = {
                "target_name": pdb_id,
                "total_samples": global_idx,
                "bond_source_counts": bond_source_totals,
            }
            save_json(bond_source_manifest, run_dir / "bond_source_manifest.json")

            print(f"[{pdb_id}] Done. Total written samples: {global_idx}")
            print(f"[{pdb_id}] bond_source distribution: {bond_source_totals}")

        print(f"[{pdb_id}] Done. Total written samples: {global_idx}")

    print("\nAll done.")


if __name__ == "__main__":
    main()

