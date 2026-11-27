"""
https://github.com/guanjq/targetdiff
clean_crossdocked.py will filter the original dataset and keep the ones with RMSD < 1A.
It will generate an index.pkl file and create a new directory containing the original filtered data.
"""

import os
import shutil
import gzip
import pickle
import argparse
from tqdm.auto import tqdm
from pathlib import Path
import pandas as pd

# TYPES_FILENAME = '/data1/crossdocked_relax/0_CrossDocked2020_v1.3_types_rawdata/types/it2_tt_v1.3_completeset_train0.types'  # 'types/it2_tt_completeset_train0.types'

"""
--source /data1/crossdocked_relax/0_rawdata_CrossDocked2020_v1.3
--dest /data1/crossdocked_relax/1_holo_CrossDocked2020_v1.3_RMSD1.0 --rmsd_thr 1.0
--types /data1/crossdocked_relax/0_CrossDocked2020_v1.3_types_rawdata/types/it2_tt_v1.3_completeset_train0.types
"""
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='./data/CrossDocked2020_v1.3_rawdata')
    parser.add_argument('--dest', type=str, required=True)
    parser.add_argument('--rmsd_thr', type=float, default=1.0)
    parser.add_argument('--types', type=str, required=True,
                        help="it2_tt_v1.3_completeset_train0.types 的路径")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=False)
    # types_path = os.path.join(args.source, TYPES_FILENAME)
    types_path = Path(args.types)

    index = []
    with open(types_path, 'r') as f:
        for ln in tqdm(f.readlines()):
            _, _, rmsd, protein_fn, ligand_fn, _ = ln.split()
            rmsd = float(rmsd)
            if rmsd > args.rmsd_thr:
                continue

            ligand_id = int(ligand_fn[ligand_fn.rfind('_')+1:ligand_fn.rfind('.')])

            protein_fn = protein_fn[:protein_fn.rfind('_')] + '.pdb'
            # For CrossDocked v1.3
            # ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf'
            ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf.gz'
            protein_path = os.path.join(args.source, protein_fn)
            ligand_raw_path = os.path.join(args.source, ligand_raw_fn)
            if not (os.path.exists(protein_path) and os.path.exists(ligand_raw_path)):
                continue

            # For CrossDocked v1.3
            # with open(ligand_raw_path, 'r') as f:
            with gzip.open(ligand_raw_path, 'rt') as f:
                ligand_sdf = f.read().split('$$$$\n')[ligand_id]
            ligand_save_fn = ligand_fn[:ligand_fn.rfind('.')] + '.sdf'  # include ligand id

            protein_dest = os.path.join(args.dest, protein_fn)
            ligand_dest = os.path.join(args.dest, ligand_save_fn)
            os.makedirs(os.path.dirname(protein_dest), exist_ok=True)
            os.makedirs(os.path.dirname(ligand_dest), exist_ok=True)
            shutil.copyfile(protein_path, protein_dest)
            with open(ligand_dest, 'w') as f:
                f.write(ligand_sdf)

            index.append((protein_fn, ligand_save_fn, rmsd))

    df = pd.DataFrame(index, columns=["protein_fn", "ligand_fn", "rmsd"])


    def extract_protein_id(protein_fn: str) -> str:
        name = Path(protein_fn).name  # e.g., "3vrj_A_rec.pdb"
        stem = Path(name).stem  # "3vrj_A_rec"
        if stem.endswith("_rec"):
            stem = stem[:-4]
        return stem


    df["protein_id"] = df["protein_fn"].map(extract_protein_id)

    index_path = os.path.join(args.dest, 'index.csv')
    df.to_csv(index_path, index=False)
    print(f"Saved: {index_path}")

    print(f'Done processing {len(index)} protein-ligand pairs in total.\n Processed files in {args.dest}.')
