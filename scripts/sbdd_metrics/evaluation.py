"""
from https://github.com/LPDI-EPFL/DrugFlow
"""
import os
import sys
import re
import subprocess
from pathlib import Path
from typing import Collection, List, Dict, Type
from rdkit import Chem

import numpy as np
import pandas as pd
from tqdm import tqdm

from .metrics import FullEvaluator, FullCollectionEvaluator, GninaEvalulator


AUXILIARY_COLUMNS = ['sample', 'sdf_file', 'pdb_file', 'subdir', 'source_idx', 'target']
VALIDITY_METRIC_NAME = 'medchem.valid'

def _is_sequence_like(value):
    return isinstance(value, (list, tuple, np.ndarray, dict, set))

def _is_string_like(value):
    return isinstance(value, (str, np.str_))

def _is_bool_like(value):
    return isinstance(value, (bool, np.bool_))

def _canonicalize_series(smiles_list):
    out = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smi)
            out.append(Chem.MolToSmiles(mol) if mol is not None else None)
        except Exception:
            out.append(None)
    return out


def dataset_metrics_from_table(table: pd.DataFrame):
    if 'representation.smiles' not in table.columns or len(table) == 0:
        return pd.DataFrame(columns=['metric', 'value'])

    work = table.copy()
    work['__canonical_smiles'] = _canonicalize_series(work['representation.smiles'].fillna('').tolist())
    work = work[work['__canonical_smiles'].notna()].copy()

    if len(work) == 0:
        return pd.DataFrame(columns=['metric', 'value'])

    usable_cols = [
        c for c in [
            'medchem.valid',
            'medchem.connected',
            'medchem.valence_satisfied',
            'medchem.chemistry_sanity',
        ]
        if c in work.columns
    ]

    if len(usable_cols) > 0:
        work['__usable'] = work[usable_cols].fillna(False).all(axis=1)
    else:
        work['__usable'] = True

    rows = [
        {'metric': 'dataset.usable',
         'value': work['__usable'].mean() if len(usable_cols) > 0 else None},
    ]


    if 'medchem.valence_satisfied' in work.columns:
        rows.append({
            'metric': 'dataset.valence_satisfied_rate',
            'value': work['medchem.valence_satisfied'].fillna(False).mean()
        })

    if 'medchem.chemistry_sanity' in work.columns:
        rows.append({
            'metric': 'dataset.chemistry_sanity_pass_rate',
            'value': work['medchem.chemistry_sanity'].fillna(False).mean()
        })

    return pd.DataFrame(rows)


def get_data_type(key: str, data_types: Dict[str, Type], default=float) -> Type:
    # 1) exact match first
    if key in data_types:
        return data_types[key]

    # 2) only support namespace wildcard like "geometry.*"
    matched = []
    for data_type_key, data_type_value in data_types.items():
        if not isinstance(data_type_key, str):
            continue
        if data_type_key.endswith(".*"):
            prefix = data_type_key[:-2]
            if key.startswith(prefix + "."):
                matched.append((data_type_key, data_type_value))

    if len(matched) > 1:
        raise ValueError(
            f"Multiple data type keys match [{key}]: "
            + ", ".join(k for k, _ in matched)
        )

    if len(matched) == 1:
        return matched[0][1]

    if default is None:
        raise KeyError(key)

    return default


def convert_data_to_table(data: List[Dict], data_types: Dict[str, Type]) -> pd.DataFrame:
    """
    Converts data from `evaluate` to a detailed table
    """
    table = []

    for entry in data:
        table_entry = {}
        for key, value in entry.items():
            if key in AUXILIARY_COLUMNS:
                table_entry[key] = value
                continue

            declared_type = get_data_type(key, data_types, default=None)

            # Skip declared list-like outputs
            if declared_type == list:
                continue

            # Skip actual sequence/object-like values even if dtype map missed them
            if _is_sequence_like(value):
                continue

            table_entry[key] = value

        table.append(table_entry)

    return pd.DataFrame(table)

def aggregated_metrics(table: pd.DataFrame, data_types: Dict[str, Type], validity_metric_name: str = None):
    """
    Args:
        table (pd.DataFrame): table with metrics computed for each sample
        data_types (Dict[str, Type]): dictionary with data types for each column
        validity_metric_name (str): name of the column that has validity metric

    Returns:
        agg_table (pd.DataFrame): table with columns ['metric', 'value', 'std']
    """
    aggregated_results = []

    if table is None or len(table) == 0:
        return pd.DataFrame(columns=['metric', 'value', 'std'])

    work_table = table.copy()

    # If validity column exists:
    #   1. compute validity on the full table
    #   2. filter valid molecules for the rest
    if validity_metric_name is not None and validity_metric_name in work_table.columns:
        validity_values = work_table[validity_metric_name].fillna(False).astype(bool)
        aggregated_results.append({
            'metric': validity_metric_name,
            'value': validity_values.astype(float).mean(),
            'std': None,
        })
        work_table = work_table[validity_values].copy()

    if len(work_table) == 0:
        return pd.DataFrame(aggregated_results, columns=['metric', 'value', 'std'])

    for column in work_table.columns:
        if column in AUXILIARY_COLUMNS:
            continue
        if validity_metric_name is not None and column == validity_metric_name:
            continue

        series = work_table[column]
        non_null = series.dropna()

        if len(non_null) == 0:
            continue

        declared_type = get_data_type(column, data_types, default=None)

        # Explicitly skip string/list declared columns
        if declared_type in (str, list):
            continue

        # Skip columns whose actual values are sequence-like
        if non_null.map(_is_sequence_like).any():
            continue

        # Skip pure string columns like representation.smiles
        if non_null.map(_is_string_like).all():
            continue

        # Aggregate bool columns as pass rate
        if (
            declared_type == bool
            or pd.api.types.is_bool_dtype(series)
            or non_null.map(_is_bool_like).all()
        ):
            values = non_null.astype(bool).astype(float)
            aggregated_results.append({
                'metric': column,
                'value': values.mean(),
                'std': None,
            })
            continue

        # Robust numeric conversion for object columns
        numeric = pd.to_numeric(non_null, errors='coerce').dropna()
        if len(numeric) == 0:
            continue

        aggregated_results.append({
            'metric': column,
            'value': numeric.mean(),
            'std': numeric.std(),
        })

    return pd.DataFrame(aggregated_results, columns=['metric', 'value', 'std'])


def collection_metrics(
        table: pd.DataFrame,
        reference_smiles: Collection[str] = None,
        validity_metric_name: str = None,
        exclude_evaluators: Collection[str] = [],
):
    if validity_metric_name is not None and validity_metric_name in table.columns:
        table = table[table[validity_metric_name]]

    results = []

    dataset_table = dataset_metrics_from_table(table)
    if len(dataset_table) > 0:
        results.extend(dataset_table.to_dict('records'))

    if 'representation.smiles' in table.columns:
        smiles = [s for s in table['representation.smiles'].dropna().tolist() if isinstance(s, str)]
        if len(smiles) > 0:
            evaluator = FullCollectionEvaluator(reference_smiles=reference_smiles, exclude_evaluators=exclude_evaluators)
            collection_results = evaluator(smiles)
            results.extend([{'metric': k, 'value': v} for k, v in collection_results.items()])

    return pd.DataFrame(results, columns=['metric', 'value'])


def evaluate_subdir(
        in_dir: Path,
        evaluator: FullEvaluator,
        desc: str = None,
        n_samples: int = None,
) -> List[Dict]:
    """
    Computes per-molecule metrics for a single directory of samples for one target
    """
    results = []

    samples = []  # (sample_id, mol_path)

    for fname in os.listdir(in_dir):
        if fname.startswith('.'):
            continue
        match = re.match(r'^(\d+)_(?:ligand|\d{3})\.sdf$', fname)
        if match is not None:
            sample_id = int(match.group(1))
            mol_path = Path(in_dir, fname)
            samples.append((sample_id, mol_path))

    samples = sorted(samples, key=lambda x: x[0])

    if n_samples is not None:
        samples = samples[:n_samples]

    for i, in_mol in tqdm(samples, desc=desc, file=sys.stdout):
        in_prot = Path(in_dir, f'{i}_pocket.pdb')

        if not in_mol.exists() or not in_prot.exists():
            continue

        res = evaluator(in_mol, in_prot)
        res['sample'] = i
        res['sdf_file'] = str(in_mol)
        res['pdb_file'] = str(in_prot)
        results.append(res)

    return results


def evaluate(
        in_dir: Path,
        evaluator: FullEvaluator,
        n_samples: int = None,
        job_id: int = 0,
        n_jobs: int = 1,
) -> List[Dict]:
    """
    1. Computes per-molecule metrics for all single directories of samples
    2. Aggregates these metrics
    3. Computes additional collection metrics (if `reference_smiles_path` is provided)
    """
    data = []
    reference_vina = {}

    total_number_of_subdirs = len([path for path in in_dir.glob("[!.]*") if os.path.isdir(path)])
    i = 0
    for subdir in in_dir.glob("[!.]*"):
        if not os.path.isdir(subdir):
            continue

        i += 1
        if (i - 1) % n_jobs != job_id:
            continue

        curr_data = evaluate_subdir(
            in_dir=subdir,
            evaluator=evaluator,
            desc=f'[{i}/{total_number_of_subdirs}] {str(subdir.name)}',
            n_samples=n_samples,
        )
        for entry in curr_data:
            entry['subdir'] = str(subdir)
            data.append(entry)

    return data


def compute_better_vina_fraction(
        table: pd.DataFrame,
        reference_vina_score: float,
        vina_column: str = 'gnina.raw_pose_vina_score',
        use_valid_only: bool = False,
        validity_metric_name: str = VALIDITY_METRIC_NAME,
):
    if vina_column not in table.columns:
        raise ValueError(f'Missing columns: {vina_column}')

    work = table.copy()

    work[vina_column] = pd.to_numeric(
        work[vina_column],
        errors='coerce',
    )

    if use_valid_only and validity_metric_name in work.columns:
        work = work[work[validity_metric_name].fillna(False).astype(bool)]

    reference_vina_score = float(reference_vina_score)

    n_generated = int(len(work))
    n_better = int(
        (work[vina_column] < reference_vina_score).sum()
    )

    better_fraction = (
        n_better / n_generated
        if n_generated > 0
        else None
    )


    per_target = pd.DataFrame([{
        'reference_vina': reference_vina_score,
        'n_generated_with_score': n_generated,
        'n_better_than_reference': n_better,
        'better_vina_fraction': better_fraction,
    }])

    summary = {
        'n_targets': 1 if better_fraction is not None else 0,
        'mean_better_vina_fraction': better_fraction,
        'sd_better_vina_fraction': None,
    }

    return per_target, summary



def score_reference_ligand(gnina_path, ligand_path, pocket_path):
    cmd = (
        f'{gnina_path} -r {pocket_path} -l {ligand_path} '
        f'--score_only --seed 42 --no_gpu'
    )
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=7000)
    scores = GninaEvalulator.read_gnina_results(result, prefix='raw_pose')
    return scores['raw_pose_vina_score']


def compute_all_metrics(
        in_dir: Path,
        gnina_path: Path,
        reduce_path: Path = None,
        reference_smiles_path: Path = None,
        n_samples: int = None,
        validity_metric_name: str = VALIDITY_METRIC_NAME,
        exclude_evaluators: Collection[str] = [],
        job_id: int = 0,
        n_jobs: int = 1,

        reference_ligand: str = None,
        reference_pocket: str = None,
        better_vina_vina_column: str = 'gnina.raw_pose_vina_score',
        better_vina_use_valid_only: bool = True,
):
    evaluator = FullEvaluator(gnina=gnina_path, reduce=reduce_path, exclude_evaluators=exclude_evaluators)
    data = evaluate(
        in_dir=in_dir,
        evaluator=evaluator,
        n_samples=n_samples,
        job_id=job_id,
        n_jobs=n_jobs,
    )

    table_detailed = convert_data_to_table(data, evaluator.dtypes)

    agg_validity_metric_name = validity_metric_name
    if agg_validity_metric_name is not None and agg_validity_metric_name not in table_detailed.columns:
        agg_validity_metric_name = None

    table_aggregated = aggregated_metrics(
        table_detailed,
        data_types=evaluator.dtypes,
        validity_metric_name=agg_validity_metric_name,
    )

    reference_smiles = None
    if reference_smiles_path is not None:
        reference_smiles = np.load(reference_smiles_path)

    col_metrics = collection_metrics(
        table=table_detailed,
        reference_smiles=reference_smiles,
        validity_metric_name=agg_validity_metric_name,
        exclude_evaluators=exclude_evaluators,
    )
    table_aggregated = pd.concat([table_aggregated, col_metrics], ignore_index=True)

    if reference_ligand is not None and reference_pocket is not None and gnina_path is not None:
        reference_vina_score = score_reference_ligand(gnina_path, reference_ligand, reference_pocket)

        better_vina, bv_summary = compute_better_vina_fraction(
            table_detailed,
            reference_vina_score=reference_vina_score,
            vina_column=better_vina_vina_column,
            use_valid_only=better_vina_use_valid_only,
            validity_metric_name=agg_validity_metric_name,
        )

        bv_rows = pd.DataFrame([
            {'metric': 'better_vina.reference_vina', 'value': better_vina['reference_vina'].iloc[0], 'std': None},
            {'metric': 'better_vina.better_vina_fraction',
             'value': better_vina['better_vina_fraction'].iloc[0],
             'std': None},
        ])
        table_aggregated = pd.concat([table_aggregated, bv_rows], ignore_index=True)

    return data, table_detailed, table_aggregated

