"""
from https://github.com/LPDI-EPFL/DrugFlow
"""
import argparse
import pickle
import sys
from pathlib import Path

# basedir = Path(__file__).resolve().parent.parent.parent
# sys.path.append(str(basedir))

from sbdd_metrics.evaluation import compute_all_metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--in_dir', type=Path, required=True, help='Directory with samples')
    p.add_argument('--out_dir', type=str, required=True, help='Output directory')
    p.add_argument('--reference_smiles', type=str, default=None,
                   help='Path to the .npy file with reference SMILES (optional)')
    p.add_argument('--gnina', type=str, default=None, help='Path to the gnina binary file (optional)')
    p.add_argument('--reduce', type=str, default=None, help='Path to the reduce binary file (optional)')
    p.add_argument('--n_samples', type=int, default=None, help='Top-N sampels to evaluate (optional)')
    p.add_argument('--exclude', type=str, nargs='+', default=[], help='Evaluator IDs to exclude')
    p.add_argument('--job_id', type=int, default=0, help='Job ID')
    p.add_argument('--n_jobs', type=int, default=1, help='Number of jobs')
    p.add_argument('--reference_ligand', type=str, default=None,
                   help='For the reference ligand file inside each target dir, e.g. "reference_ligand.sdf"')
    p.add_argument('--reference_pocket', type=str, default=None,
                   help='For the reference pocket file inside each target dir, e.g. "reference_pocket.pdb"')
    args = p.parse_args()

    Path(args.out_dir).mkdir(exist_ok=True, parents=True)
    if args.job_id == 0 and args.n_jobs == 1:
        out_detailed_table = Path(args.out_dir, 'metrics_detailed.csv')
        out_aggregated_table = Path(args.out_dir, 'metrics_aggregated.csv')
        out_distributions_file = Path(args.out_dir, 'metrics_data.pkl')
    else:
        out_detailed_table = Path(args.out_dir, f'metrics_detailed_{args.job_id}.csv')
        out_aggregated_table = Path(args.out_dir, f'metrics_aggregated_{args.job_id}.csv')
        out_distributions_file = Path(args.out_dir, f'metrics_data_{args.job_id}.pkl')

    required = [out_detailed_table, out_aggregated_table, out_distributions_file]
    if all(p.exists() for p in required):
        print('Data already exist. Terminating')
        sys.exit(0)

    print(f'Evaluating: {args.in_dir}')
    data, detailed, aggregated = compute_all_metrics(
        in_dir=args.in_dir,
        gnina_path=args.gnina,
        reduce_path=args.reduce,
        reference_smiles_path=args.reference_smiles,
        n_samples=args.n_samples,
        exclude_evaluators=args.exclude,
        job_id=args.job_id,
        n_jobs=args.n_jobs,

        reference_ligand=args.reference_ligand,
        reference_pocket=args.reference_pocket,
    )

    detailed.to_csv(out_detailed_table, index=False)
    aggregated.to_csv(out_aggregated_table, index=False)
    with open(Path(out_distributions_file), 'wb') as f:
        pickle.dump(data, f)

"""
--in_dir /home/xyang-gro/Code/ApoMorph/results/GPR22/generated_ApoMorph_10000molecules_0.6_50000/ClassA_gpr22_human_Active_AFMS_2024-05-15_GPCRdb/08201327_init-retrieval_liS0.6_lN100_cS80_cN200_w0.5_em
--out_dir /home/xyang-gro/Code/ApoMorph/results/GPR22/generated_ApoMorph_10000molecules_0.6_50000/ClassA_gpr22_human_Active_AFMS_2024-05-15_GPCRdb/08201327_init-retrieval_liS0.6_lN100_cS80_cN200_w0.5_em/evaluation
--reference_smiles /home/xyang-gro/Code/ApoMorph/statistics/train_smiles.npy
--gnina /home/xyang-gro/anaconda3/envs/ApoMorph/bin/gnina
--reduce /home/xyang-gro/anaconda3/envs/ApoMorph/bin/reduce

"""

"""
假设总共 100 个样本：
70 个 medchem.valid=True
30 个 medchem.valid=False
其中在这 70 个 valid 里：
60 个 medchem.connected=True
那么：
medchem.valid = 70/100 = 0.70
medchem.connected = 60/70 = 0.857...
不是 60/100。
同理：
posebusters.all 也是在这 70 个 valid 里统计，不是全 100 个。




所以：
medchem.valid 分母是：N_all


medchem.connected
medchem.valence_satisfied
medchem.chemistry_sanity
medchem.qed
medchem.sa
medchem.logp
medchem.tpsa
medchem.mol_wt
medchem.hba
medchem.hbd
medchem.lipinski
medchem.lipinski_violations
medchem.veber
medchem.n_rotatable_bonds
medchem.size
posebusters.all
clashes.*
ring_count.*
energy.energy
strain.*
reos.*
chembl_ring_systems.*
gnina.*
interactions.*
geometry_fixed.*.count
这类逐行聚合指标，分母是medchem.valid == True 且该列非空的行数



dataset.usable_molecule_rate_after_dedup：
表示的是把重复分子去掉后，
这批唯一分子里，有多少不仅 valid，
而且还 connected / valence OK / chemistry sane / PoseBusters 也通过，
因此可以算“usable”

假设有 10 个样本：
8 个 medchem.valid=True
2 个 medchem.valid=False
那么：
medchem.valid = 8/10 = 0.8
接着在这 8 个 valid 样本里：
有 2 个其实是重复 SMILES
去重后只剩 6 个唯一分子
这 6 个里只有 4 个同时满足
connected=True、valence_satisfied=True、chemistry_sanity=True、posebusters.all=True
那么：
dataset.usable_molecule_rate_after_dedup = 4/6 = 0.667
"""

"""
--in_dir /home/xyang-gro/Code/ApoMorph/results/De_novo_design/test_4BNW_apo_withligand_DrugFlow/07021901_init-retrieval_liS0.5_lN100_cS80_cN200_w0.5_em
--out_dir /home/xyang-gro/Code/ApoMorph/results/De_novo_design_evaluation/test 
--reference_smiles /home/xyang-gro/Code/ApoMorph/statistics/train_smiles.npy 
--gnina /home/xyang-gro/anaconda3/envs/ApoMorph/bin/gnina 
--reduce /home/xyang-gro/anaconda3/envs/ApoMorph/bin/reduce

"""