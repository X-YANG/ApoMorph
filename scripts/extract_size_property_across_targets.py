from pathlib import Path
import re
import sys
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


ROOT = Path("/path/to/the/results/")  # TODO: change to your actual path

DETAILED_NAME   = 'metrics_detailed.csv'
AGGREGATED_NAME = 'metrics_aggregated.csv'
OUT_SUBDIR      = 'molecular_size_curves'

SIZE_COL       = 'medchem.size'
SIZE_FALLBACKS = ('medchem.mol_wt', 'medchem.mw')
SIZE_BINS = list(range(14, 37))
PLOT_BINS = list(range(15, 36))
EDGE_LOW, EDGE_HIGH = 14, 36
PLOT_LOW, PLOT_HIGH = 15, 35
SIZE_XLABEL    = 'Heavy atom count'
EDGE_LOW, EDGE_HIGH = min(SIZE_BINS), max(SIZE_BINS)

MIN_CELL_N       = 3
MIN_N_TARGETS    = 8
PLOT_AS_PERCENT  = True
NCOLS            = 5
TARGET_CMAP      = 'turbo'
SAVE_PDF         = True
DROP_ZERO_PANELS = True
ADD_VINA_GAIN    = True
ADD_VINA_MEDIAN  = True

VINA_CORR_BIN_LO, VINA_CORR_BIN_HI = PLOT_LOW, PLOT_HIGH
VINA_CORR_MIN_BINS = 3

USABLE_CANDS = ('medchem.usable', 'medchem.is_usable', 'medchem.usable_molecule',
                'dataset.usable', 'medchem.useable')

RING_INDIVIDUAL = [3, 4, 5, 6, 7, 8]
RING_LUMP_MIN   = 9
RING_LUMP_LABEL = '>=' + str(RING_LUMP_MIN)

REF_KEY = 'better_vina.reference_vina'
_TRUE = {'true', '1', '1.0', 't', 'yes', 'y'}

def to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(_TRUE)

def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors='coerce')

def discover_ring_cols(all_cols):
    """ring_count.num_5_rings
    """
    found = {}
    for c in sorted(all_cols):
        m = re.match(r'ring_count\.num_(\d+)_rings$', c)
        if m:
            found.setdefault(int(m.group(1)), c)
    return found

def resolve_usable(all_cols):
    for c in USABLE_CANDS:
        if c in all_cols:
            return c, f'column:{c}'
    return None, 'derived(valid & connected & valence & chemistry_sanity)'

def build_panels(all_cols):
    cols = set(all_cols)
    panels, resolved, notes, diag = [], {}, {}, {}

    def pick(*cands):
        return next((c for c in cands if c in cols), None)

    def add(name, col, kind, group, grp, label=None, missing_as_zero=False, note=None):
        resolved[name] = col
        notes[name] = note or ('' if col else 'MISSING')
        panels.append({'name': name, 'col': col, 'kind': kind, 'group': group,
                       'grp': grp, 'label': label or name,
                       'missing_as_zero': missing_as_zero})

    add('validity', pick('medchem.valid'), 'rate', 'all', 'basic', 'validity (%)')
    add('connectivity', pick('medchem.connected', 'medchem.connectivity'),
        'rate', 'valid', 'basic', 'connectivity (%)')

    usable_col, usable_src = resolve_usable(cols)
    add('usable', '__usable_eff', 'rate', 'valid', 'basic', 'usable (%)', note=usable_src)
    diag['usable_column'] = usable_col
    diag['usable_source'] = usable_src

    add('posebusters_all', pick('posebusters.all'), 'rate', 'all', 'basic',
        'PoseBusters all (%)')
    add('posebusters_all_given_valid', pick('posebusters.all'), 'rate', 'valid', 'basic',
        'PoseBusters all | valid (%)')

    add('sa',   pick('medchem.sa', 'medchem.sas', 'medchem.SAS'), 'mean', 'valid',
        'properties', 'SA score')
    add('qed',  pick('medchem.qed', 'medchem.QED'), 'mean', 'valid', 'properties', 'QED')
    add('logp', pick('medchem.logp', 'medchem.crippen_logp', 'medchem.clogp'),
        'mean', 'valid', 'properties', 'cLogP')
    add('tpsa', pick('medchem.tpsa', 'medchem.TPSA'), 'mean', 'valid',
        'properties', 'TPSA')
    add('mol_wt', pick('medchem.mol_wt', 'medchem.mw'), 'mean', 'valid',
        'properties', 'MW (Da)')

    ring_cols = discover_ring_cols(cols)
    for k in RING_INDIVIDUAL:
        add(f'ring_share_{k}', ring_cols.get(k), 'ringshare', 'valid', 'ring_size',
            f'{k}-ring share', missing_as_zero=True)
    ge_present = sorted(k for k in ring_cols if k >= RING_LUMP_MIN)
    add(f'ring_share_ge{RING_LUMP_MIN}',
        ('__ring_ge%d' % RING_LUMP_MIN) if ge_present else None,
        'ringshare', 'valid', 'ring_size', f'{RING_LUMP_LABEL}-ring share',
        missing_as_zero=True)
    diag['ring_found'] = sorted(ring_cols)
    diag['ring_ge_present'] = ge_present
    diag['ring_missing_individual'] = [k for k in RING_INDIVIDUAL if k not in ring_cols]

    ring_total_col = pick('ring_complexity.n_rings')

    topo_map = {
        'simple_fused_bicyclic': 'ring_complexity.has_simple_fused_bicyclic',
        'small_strained_ring':   'ring_complexity.has_small_strained_ring',
        'medium_ring':           'ring_complexity.has_medium_ring',
        'macrocycle':            'ring_complexity.has_macrocycle',
        'spiro':                 'ring_complexity.has_spiro',
        'bridged':               'ring_complexity.has_bridged',
        'complex_polycyclic':    'ring_complexity.has_complex_polycyclic',
    }
    for cat, c in topo_map.items():
        add(f'topo_{cat}', pick(c), 'rate', 'valid_ring', 'ring_topology', cat)
    diag['topo_absent'] = [k for k in topo_map if topo_map[k] not in cols]

    for tag, colname, lbl in [('raw', 'gnina.raw_pose_vina_score', 'raw pose'),
                              ('min', 'gnina.minimized_vina_score', 'minimized')]:
        c = pick(colname)
        add(f'vina_{tag}', c, 'mean', f'scored_{tag}', 'vina', f'{lbl} Vina (kcal/mol)')
        add(f'vina_{tag}_coverage', c, 'present_rate', 'all', 'coverage',
            f'{lbl} Vina coverage (%)')
        if ADD_VINA_MEDIAN:
            add(f'vina_{tag}_median', c, 'median', f'scored_{tag}', 'vina',
                f'{lbl} Vina median (kcal/mol)',
                note='scored-only median; 对离群打分更稳健')
    if ADD_VINA_GAIN:
        add('vina_gain', '__vina_gain', 'mean', 'scored_both', 'vina',
            'Vina gain (min - raw)', note='scored_both; 越负 = 被最小化拯救越多')
        if ADD_VINA_MEDIAN:
            add('vina_gain_median', '__vina_gain', 'median', 'scored_both', 'vina',
                'Vina gain median (min - raw)',
                note='scored_both; 中位数口径')

    return panels, resolved, notes, diag, ring_cols, ring_total_col

def read_reference(agg_path: Path):
    if not agg_path.exists():
        return None
    try:
        agg = pd.read_csv(agg_path)
    except Exception:
        return None
    if not {'metric', 'value'} <= set(agg.columns):
        return None
    m = agg['metric'].astype(str).str.strip()
    v = to_num(agg.loc[m == REF_KEY, 'value']).dropna()
    if len(v):
        return float(v.iloc[0])
    mask = (m.str.contains('reference', case=False, na=False)
            & m.str.contains('vina', case=False, na=False)
            & ~m.str.contains('minim', case=False, na=False))
    v = to_num(agg.loc[mask, 'value']).dropna()
    return float(v.iloc[0]) if len(v) else None

def prep_frame(df, ring_cols, usable_col):
    df = df.copy()

    df['valid'] = to_bool(df['medchem.valid']) if 'medchem.valid' in df.columns \
        else pd.Series(False, index=df.index)

    if usable_col is not None and usable_col in df.columns:
        df['__usable_eff'] = to_bool(df[usable_col])
    else:
        u = df['valid'].copy()
        for c in ['medchem.connected', 'medchem.valence_satisfied',
                  'medchem.chemistry_sanity']:
            if c in df.columns:
                u &= to_bool(df[c])
        df['__usable_eff'] = u

    df['vina_raw'] = to_num(df['gnina.raw_pose_vina_score']) \
        if 'gnina.raw_pose_vina_score' in df.columns else np.nan
    df['vina_min'] = to_num(df['gnina.minimized_vina_score']) \
        if 'gnina.minimized_vina_score' in df.columns else np.nan
    df['__vina_gain'] = df['vina_min'] - df['vina_raw']

    ge_cols = [ring_cols[k] for k in sorted(ring_cols) if k >= RING_LUMP_MIN]
    if ge_cols:
        acc = pd.Series(0.0, index=df.index)
        for c in ge_cols:
            if c in df.columns:
                acc = acc + to_num(df[c]).fillna(0)
        df['__ring_ge%d' % RING_LUMP_MIN] = acc

    if 'ring_complexity.n_rings' in df.columns:
        ring_sum = to_num(df['ring_complexity.n_rings']).fillna(0)
    else:
        ring_sum = pd.Series(0.0, index=df.index)
        for c in ring_cols.values():
            if c in df.columns:
                ring_sum = ring_sum + to_num(df[c]).fillna(0)
    df['__has_ring'] = ring_sum > 0

    raw = to_num(df[SIZE_COL]) if SIZE_COL in df.columns else pd.Series(np.nan, index=df.index)
    if raw.notna().sum() == 0:
        for fb in SIZE_FALLBACKS:
            if fb in df.columns and to_num(df[fb]).notna().any():
                raw = to_num(df[fb])
                break
    df['size'] = raw
    df['size_bin'] = df['size'].round().clip(lower=EDGE_LOW, upper=EDGE_HIGH)
    return df

def subgroups(cell):
    v = cell['valid'].astype(bool)
    return {
        'all':         cell,
        'valid':       cell.loc[v],
        'valid_ring':  cell.loc[v & cell['__has_ring'].astype(bool)],
        'scored_raw':  cell.loc[cell['vina_raw'].notna()],
        'scored_min':  cell.loc[cell['vina_min'].notna()],
        'scored_both': cell.loc[cell['vina_raw'].notna() & cell['vina_min'].notna()],
    }

def compute_cell(cell, panels, ring_cols, ring_total_col, b=None):
    rows = []
    if len(cell) == 0:
        return rows
    n_all = len(cell)
    subs = subgroups(cell)
    gv = subs['valid']

    if len(gv):
        if ring_total_col is not None and ring_total_col in gv.columns:
            total_rings = float(to_num(gv[ring_total_col]).fillna(0).sum())
        else:
            total_rings = float(sum(to_num(gv[c]).fillna(0).sum()
                                    for c in ring_cols.values() if c in gv.columns))
    else:
        total_rings = 0.0

    for p in panels:
        col, kind, grp = p['col'], p['kind'], p['group']

        if kind == 'ringshare':
            if total_rings <= 0:
                continue
            if col is not None and col in gv.columns:
                cnt = float(to_num(gv[col]).fillna(0).sum())
            elif p['missing_as_zero']:
                cnt = 0.0
            else:
                continue
            n_den, n_pass = int(total_rings), int(round(cnt))
            val = cnt / total_rings

        elif kind in ('mean', 'median'):
            g = subs[grp]
            if len(g) == 0 or col is None or col not in g.columns:
                continue
            v = to_num(g[col]).dropna()
            if len(v) == 0:
                continue
            n_den, n_pass = int(len(v)), None
            val = float(v.mean()) if kind == 'mean' else float(v.median())

        elif kind == 'present_rate':
            if col is None or col not in cell.columns:
                continue
            n_den = int(n_all)
            n_pass = int(to_num(cell[col]).notna().sum())
            if n_den == 0:
                continue
            val = n_pass / n_den

        else:  # rate
            g = subs[grp]
            if len(g) == 0 or col is None or col not in g.columns:
                continue
            bb = to_bool(g[col])
            n_den, n_pass = int(len(bb)), int(bb.sum())
            if n_den == 0:
                continue
            val = n_pass / n_den

        rows.append({'metric': p['name'], 'group': grp, 'kind': kind,
                     'value': val, 'n_denominator': n_den, 'n_pass': n_pass,
                     'n_total_in_cell': n_all,
                     'edge': bool(b in (EDGE_LOW, EDGE_HIGH)) if b is not None else False,
                     'cell_ok': bool(n_den >= MIN_CELL_N)})
    return rows

def census_row(target, b, cell):
    if len(cell) == 0:
        return {'target': target, 'size_bin': int(b), 'n_total': 0, 'n_valid': 0,
                'n_usable': 0, 'n_valid_ring': 0, 'n_scored_raw': 0, 'n_scored_min': 0,
                'n_both_scored': 0, 'n_clamped_low': 0, 'n_clamped_high': 0,
                'reason_if_empty': 'no_molecule_in_bin'}
    subs = subgroups(cell)
    n_valid = len(subs['valid'])
    reasons = []
    if n_valid < MIN_CELL_N:
        reasons.append(f'valid<{MIN_CELL_N}')
    if len(subs['scored_raw']) < MIN_CELL_N:
        reasons.append(f'scored_raw<{MIN_CELL_N}')
    return {
        'target': target, 'size_bin': int(b), 'n_total': len(cell),
        'n_valid': n_valid,
        'n_usable': int(to_bool(subs['valid']['__usable_eff']).sum()) if n_valid else 0,
        'n_valid_ring': len(subs['valid_ring']),
        'n_scored_raw': len(subs['scored_raw']),
        'n_scored_min': len(subs['scored_min']),
        'n_both_scored': len(subs['scored_both']),
        'n_clamped_low': int((cell['size'] < EDGE_LOW).sum()) if b == EDGE_LOW else 0,
        'n_clamped_high': int((cell['size'] > EDGE_HIGH).sum()) if b == EDGE_HIGH else 0,
        'reason_if_empty': ';'.join(reasons) or 'ok',
    }


def vina_median_size_corr(target, d, median_panels,
                          min_n=MIN_CELL_N, n_min_bins=VINA_CORR_MIN_BINS,
                          bin_lo=VINA_CORR_BIN_LO, bin_hi=VINA_CORR_BIN_HI):

    out = []
    if not median_panels or len(d) == 0:
        return out
    subs = subgroups(d)
    for p in median_panels:
        grp, col = p['grp'], p['col']
        if grp not in subs:
            continue
        g = subs[grp]
        if len(g) == 0 or col is None or col not in g.columns:
            continue
        v = pd.DataFrame({'bin': d.loc[g.index, 'size_bin'],
                          'y':   to_num(g[col])}).dropna()
        v = v.loc[(v['bin'] >= bin_lo) & (v['bin'] <= bin_hi)]
        if len(v) == 0:
            continue
        agg = v.groupby('bin')['y'].agg(median='median', n='count')
        agg = agg.loc[agg['n'] >= min_n]
        if len(agg) < n_min_bins or agg['median'].nunique() < 2:
            continue
        rho, pv = spearmanr(agg.index.values.astype(float), agg['median'].values)
        out.append({'target': target, 'metric': p['name'], 'group': grp,
                    'kind': 'median_binned',
                    'spearman_rho': float(rho), 'p_value': float(pv),
                    'n_bins': int(len(agg)), 'n_molecules': int(agg['n'].sum()),
                    'bin_lo': int(bin_lo), 'bin_hi': int(bin_hi)})
    return out


MEAN_COLOR = '#1f77b4'

def make_colors(n, name=TARGET_CMAP):
    try:
        cmap = matplotlib.colormaps[name]
    except Exception:
        import matplotlib.cm as cm
        cmap = cm.get_cmap(name)
    return [cmap(0.5)] if n <= 1 else [cmap(i / (n - 1)) for i in range(n)]

def shade_edges(ax):

    for b in (EDGE_LOW, EDGE_HIGH):
        ax.axvspan(b - 0.5, b + 0.5, color='#f2b8b8', alpha=0.40, zorder=0, lw=0)

def shade_sparse(ax, bins, ok, color='0.88', alpha=0.7):
    start = None
    for i, (b, o) in enumerate(zip(bins, ok)):
        if not o and start is None:
            start = b
        if o and start is not None:
            ax.axvspan(start - 0.5, bins[i - 1] + 0.5, color=color, alpha=alpha,
                       zorder=0, lw=0)
            start = None
    if start is not None:
        ax.axvspan(start - 0.5, bins[-1] + 0.5, color=color, alpha=alpha, zorder=0, lw=0)

def set_size_ticks(ax):
    ticks = sorted(set(list(range(PLOT_LOW, PLOT_HIGH + 1, 3)) + [PLOT_LOW, PLOT_HIGH]))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(t)) for t in ticks], fontsize=7)


def export_panel_csv(across, long, metric, out_dir, note=''):
    a = across.loc[across['metric'] == metric].sort_values('size_bin').copy()
    if not len(a):
        print(f'  [skip] panel csv: {metric} 无数据')
        return
    keep = [c for c in ['size_bin', 'group', 'kind', 'n_targets',
                        'mean', 'sd', 'sem', 'median', 'q25', 'q75', 'min', 'max']
            if c in a.columns]
    out = a[keep].reset_index(drop=True)
    out['drawn_in_mean_figure'] = out['n_targets'] >= MIN_N_TARGETS
    cell_ok = long['cell_ok'].astype(str).str.lower().isin(['true', '1']) if len(long) else None
    if cell_ok is not None:
        lt = long.loc[(long['metric'] == metric) & cell_ok]
        if len(lt):
            wide = lt.pivot_table(index='size_bin', columns='target',
                                  values='value', aggfunc='first').reset_index()
            wide.columns = ['size_bin'] + [f'target__{c}' for c in wide.columns[1:]]
            out = out.merge(wide, on='size_bin', how='left')
    out.to_csv(out_dir / f'panel_{metric}_vs_size.csv', index=False)
    print(f'    -> {out_dir / f"panel_{metric}_vs_size.csv"}')


def plot_group(across, long, panels, colors, out_dir, grp,
               min_n_targets=MIN_N_TARGETS, as_percent=PLOT_AS_PERCENT,
               ncols=NCOLS, save_pdf=SAVE_PDF):
    if not panels:
        print(f'  [skip] {grp}: 无面板')
        return
    nrows = math.ceil(len(panels) / ncols)
    for mode in ('both', 'mean', 'per_target'):
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.7 * nrows),
                                 squeeze=False)
        for i, p in enumerate(panels):
            ax = axes[i // ncols][i % ncols]
            scale = 100.0 if (as_percent and p['kind'] in ('rate', 'ringshare',
                                                           'present_rate')) else 1.0
            shade_edges(ax)


            if mode in ('both', 'per_target') and len(long):
                pv = long.loc[(long['metric'] == p['name'])
                              & (long['cell_ok'].astype(bool))]
                if len(pv):
                    tab = pv.pivot_table(index='size_bin', columns='target',
                                         values='value', aggfunc='first')
                    for t in tab.columns:
                        ax.plot(tab.index.values, tab[t].values * scale,
                                color=colors.get(t, '0.6'), lw=0.7, alpha=0.45, zorder=1)

            if mode in ('both', 'mean') and len(across):
                a = across.loc[across['metric'] == p['name']].sort_values('size_bin')
                if len(a):
                    x = a['size_bin'].values.astype(float)
                    y = a['mean'].values * scale
                    sd = a['sd'].fillna(0).values * scale
                    ok = a['n_targets'].values >= min_n_targets
                    ym = np.where(ok, y, np.nan)
                    sdm = np.where(ok, sd, np.nan)
                    ax.fill_between(x, ym - sdm, ym + sdm, color=MEAN_COLOR,
                                    alpha=0.22, lw=0, zorder=2)
                    ax.plot(x, ym, color=MEAN_COLOR, lw=2.0, marker='o', ms=3, zorder=3)
                    if mode == 'both':
                        shade_sparse(ax, x, ok)

            ax.set_xlabel(SIZE_XLABEL, fontsize=8)
            ax.set_ylabel(p['label'], fontsize=8)
            if as_percent and p['kind'] in ('rate', 'ringshare', 'present_rate'):
                ax.set_ylim(-3, 103)
            ax.set_xlim(EDGE_LOW - 0.5, EDGE_HIGH + 0.5)
            ax.grid(ls=':', alpha=0.35)
            set_size_ticks(ax)

        for j in range(len(panels), nrows * ncols):
            axes[j // ncols][j % ncols].axis('off')

        tag = {'both': 'individual targets + mean ± SD',
               'mean': 'mean ± SD across targets',
               'per_target': 'individual targets'}[mode]
        fig.suptitle(f'{grp} vs {SIZE_XLABEL}  [{tag}]   '
                     f'pink bands = clamped bins (≤{EDGE_LOW} / ≥{EDGE_HIGH})',
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        stem = out_dir / f'{grp}_{mode}'
        fig.savefig(stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
        if save_pdf:
            fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
        plt.close(fig)
        print(f'    -> {stem.with_suffix(".png")}')

def plot_coverage(cov, out_dir, save_pdf=SAVE_PDF):
    if not len(cov):
        return
    specs = [
        ('n_targets_any',               'targets with any molecule'),
        ('n_targets_valid_ge_min',      f'targets with valid ≥ {MIN_CELL_N}'),
        ('n_targets_scored_raw_ge_min', f'targets with raw Vina ≥ {MIN_CELL_N}'),
        ('molecules_total',             'molecules in bin (all targets)'),
    ]
    specs = [(c, l) for c, l in specs if c in cov.columns]
    if not specs:
        return
    fig, axes = plt.subplots(1, len(specs), figsize=(3.4 * len(specs), 2.9))
    axes = np.atleast_1d(axes)
    for ax, (col, lbl) in zip(axes, specs):
        v = cov[col].values.astype(float)
        ax.plot(cov['size_bin'].values, v, marker='o', ms=3.5, lw=1.5, color=MEAN_COLOR)
        shade_edges(ax)
        ax.set_xlabel(SIZE_XLABEL, fontsize=8)
        ax.set_ylabel(lbl, fontsize=8)
        ax.grid(ls=':', alpha=0.35)
        set_size_ticks(ax)
        if col != 'molecules_total':
            ax.set_ylim(0, max(1.0, v.max()) * 1.15)
    fig.suptitle(f'Coverage vs size  (how many targets back each bin; n_targets total = '
                 f'{int(cov["n_targets_any"].max())})', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    stem = out_dir / 'coverage_vs_size'
    fig.savefig(stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
    if save_pdf:
        fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'    -> {stem.with_suffix(".png")}')

def plot_size_hist(all_sizes, out_dir, save_pdf=SAVE_PDF):
    if not len(all_sizes):
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))

    bins = np.arange(EDGE_LOW - 5, EDGE_HIGH + 6) - 0.5
    axes[0].hist(all_sizes, bins=bins, color=MEAN_COLOR, alpha=0.75, edgecolor='white')
    axes[0].set_xlabel(SIZE_XLABEL, fontsize=8)
    axes[0].set_ylabel('molecules', fontsize=8)
    axes[0].set_title('Raw distribution (all targets pooled)', fontsize=10)
    axes[0].grid(ls=':', alpha=0.35)

    b = np.clip(np.round(all_sizes), EDGE_LOW, EDGE_HIGH)
    s = pd.Series(b).value_counts().sort_index()
    xs = s.index.values.astype(float)
    axes[1].bar(xs, s.values, color=MEAN_COLOR, alpha=0.75, edgecolor='white')
    shade_edges(axes[1])
    axes[1].set_xlabel(SIZE_XLABEL, fontsize=8)
    axes[1].set_ylabel('molecules after binning', fontsize=8)
    axes[1].set_title(f'After clipping to [{EDGE_LOW}, {EDGE_HIGH}]', fontsize=10)
    axes[1].grid(ls=':', alpha=0.35)
    axes[1].set_xlim(EDGE_LOW - 0.5, EDGE_HIGH + 0.5)
    set_size_ticks(axes[1])

    fig.tight_layout()
    stem = out_dir / 'size_histogram'
    fig.savefig(stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
    if save_pdf:
        fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'    -> {stem.with_suffix(".png")}')

def plot_vina_median_corr(vmed, out_dir, save_pdf=SAVE_PDF):
    if not len(vmed):
        return
    metrics = list(dict.fromkeys(vmed['metric']))
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.2), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        r = vmed.loc[vmed['metric'] == m].dropna(subset=['spearman_rho']) \
                .sort_values('spearman_rho')
        if not len(r):
            ax.axis('off')
            continue
        y = np.arange(len(r))
        colors = ['#d62728' if v > 0 else '#1f77b4' for v in r['spearman_rho'].values]
        ax.barh(y, r['spearman_rho'].values, color=colors, alpha=0.85)
        mr = float(r['spearman_rho'].mean())
        ax.axvline(mr, color='k', lw=1.4, ls='--', label=f'mean ρ = {mr:+.2f}')
        ax.axvline(0, color='0.5', lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(r['target'].values, fontsize=5)
        ax.set_xlim(-1, 1)
        ax.set_xlabel('Spearman ρ (binned median vs size)', fontsize=7)
        ax.set_title(m, fontsize=9)
        ax.legend(fontsize=6, loc='lower right')
        ax.grid(ls=':', alpha=0.35, axis='x')
    fig.suptitle(f'Vina median vs {SIZE_XLABEL}: per-target rank correlation '
                 f'(bins {VINA_CORR_BIN_LO}-{VINA_CORR_BIN_HI}, n≥{MIN_CELL_N}; '
                 f'red ρ>0 / blue ρ<0)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    stem = out_dir / 'vina_median_vs_size_correlation'
    fig.savefig(stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
    if save_pdf:
        fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'    -> {stem.with_suffix(".png")}')

# ============================== main ==============================
def main():
    if not ROOT.is_dir():
        sys.exit(f'ROOT 不存在: {ROOT}')

    out_dir = Path(str(ROOT) + "_postdata") / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(set(ROOT.glob(f'*/evaluation/{DETAILED_NAME}'))
                   | set(ROOT.rglob(f'evaluation/{DETAILED_NAME}')))
    if not files:
        sys.exit(f'未找到任何 evaluation/{DETAILED_NAME}')

    frames, failed = {}, []
    for f in files:
        target = f.parent.parent.name
        try:
            df = pd.read_csv(f, low_memory=False)
            if len(df) == 0:
                raise ValueError('detailed CSV 为空')
            df.attrs['agg_path'] = str(f.parent / AGGREGATED_NAME)
            frames[target] = df
        except Exception as e:
            print(f'{target:28s} [skip] {e}')
            failed.append({'target': target, 'path': str(f), 'error': str(e)})
    if not frames:
        sys.exit('没有任何靶标读取成功')

    all_cols = set()
    for df in frames.values():
        all_cols |= set(df.columns)
    panels, resolved, notes, diag, ring_cols, ring_total_col = build_panels(all_cols)
    targets = sorted(frames)

    median_panels = [p for p in panels if p['kind'] == 'median'] if ADD_VINA_MEDIAN else []

    print(f'[info] 靶标 {len(targets)} 个 | 列并集 {len(all_cols)} 列 | 面板 {len(panels)} 个')
    print(f'[info] usable 来源: {diag["usable_source"]}')
    if diag['usable_column'] is None:
        print('[warn] 未找到逐分子 usable 列，已回退派生定义 '
              '(valid & connected & valence_satisfied & chemistry_sanity)。'
              '若数据里有该列但名字不同，请加入 USABLE_CANDS。')
    print(f'[info] 环大小列（并集）: {diag["ring_found"]}')
    if diag['ring_missing_individual']:
        print(f'[info] 单列缺失（该栏恒为 0）: {diag["ring_missing_individual"]}')
    print(f'[info] 并入 {RING_LUMP_LABEL} 栏: {len(diag["ring_ge_present"])} 种环大小')
    if diag['topo_absent']:
        print(f'[warn] 任何靶标都不存在的拓扑列: {diag["topo_absent"]}')
    if median_panels:
        print(f'[info] vina 中位数面板: {[p["name"] for p in median_panels]} '
              f'| 相关性窗口 bins {VINA_CORR_BIN_LO}-{VINA_CORR_BIN_HI}')

    dep = {}
    for c in ['medchem.valid', 'medchem.connected', 'medchem.usable',
              'medchem.valence_satisfied', 'medchem.chemistry_sanity',
              'ring_complexity.n_rings', 'posebusters.all',
              'gnina.raw_pose_vina_score', 'gnina.minimized_vina_score', SIZE_COL]:
        dep[c] = {t: (c in frames[t].columns) for t in targets}
    dep_df = pd.DataFrame(dep).T
    dep_df.insert(0, 'in_how_many_targets', dep_df.sum(axis=1).astype(int))
    dep_df.to_csv(out_dir / 'size_curve_derived_dependency.csv')

    long_rows, overall_rows, corr_rows, census_rows, vmed_rows = [], [], [], [], []
    all_size_parts = []
    for t in targets:
        try:
            df = frames[t]
            d = prep_frame(df, ring_cols, diag['usable_column'])
            all_size_parts.append(d['size'].dropna().values)

            n_nosize = int(d['size'].isna().sum())
            if n_nosize:
                print(f'{t:28s} [warn] {n_nosize} 个分子缺 size')

            for b in SIZE_BINS:
                cell = d.loc[d['size_bin'] == b]
                census_rows.append(census_row(t, b, cell))
                if len(cell) == 0:
                    continue
                for r in compute_cell(cell, panels, ring_cols, ring_total_col, b=b):
                    long_rows.append({'target': t, 'size_bin': int(b), **r})

            for r in compute_cell(d, panels, ring_cols, ring_total_col, b=None):
                overall_rows.append({'target': t, 'metric': r['metric'],
                                     'group': r['group'], 'kind': r['kind'],
                                     'value': r['value'],
                                     'n_denominator': r['n_denominator'],
                                     'n_pass': r['n_pass'], 'n_total': len(d)})

            x = d['size']
            subs = subgroups(d)
            for p in panels:
                if p['kind'] in ('ringshare', 'present_rate', 'median'):
                    continue
                grp = subs[p['group']]
                col = p['col']
                if len(grp) < 10 or col is None or col not in d.columns:
                    continue
                yy = to_bool(grp[col]).astype(float) if p['kind'] == 'rate' \
                    else to_num(grp[col])
                v = pd.DataFrame({'x': x.loc[grp.index], 'y': yy}).dropna()
                if len(v) < 10 or v['x'].nunique() < 2 or v['y'].nunique() < 2:
                    continue
                rho, pv = spearmanr(v['x'].values, v['y'].values)
                corr_rows.append({'target': t, 'metric': p['name'], 'group': p['group'],
                                  'kind': p['kind'], 'spearman_rho': float(rho),
                                  'p_value': float(pv), 'n': len(v)})

            if median_panels:
                vmed_rows.extend(vina_median_size_corr(t, d, median_panels))

            print(f'{t:28s} n={len(d):5d} valid={int(d["valid"].sum()):5d} '
                  f'usable={int(d["__usable_eff"].sum()):5d} '
                  f'| size {d["size"].mean():6.1f}±{d["size"].std():4.1f} '
                  f'| rawVina med {d["vina_raw"].median():+7.2f}  '
                  f'minVina med {d["vina_min"].median():+7.2f}')
        except Exception as e:
            print(f'{t:28s} [skip] {e}')
            failed.append({'target': t, 'path': '', 'error': str(e)})

    if not long_rows:
        sys.exit('没有任何靶标成功处理')

    long = pd.DataFrame(long_rows)

    if DROP_ZERO_PANELS:
        zero_panels = []
        for nm, g in long.groupby('metric'):
            if not g['cell_ok'].astype(bool).any():
                zero_panels.append(nm)
            elif float(np.nanmax(np.abs(g.loc[g['cell_ok'].astype(bool), 'value'].values))) == 0.0:
                zero_panels.append(nm)
        if zero_panels:
            print(f'[info] 剔除恒零面板: {zero_panels}')
            for nm in zero_panels:
                notes[nm] = (notes.get(nm, '') + '; dropped=all-zero').strip('; ')
            long = long.loc[~long['metric'].isin(zero_panels)]
            panels = [p for p in panels if p['name'] not in zero_panels]
    long.to_csv(out_dir / 'size_curve_per_target_bin.csv', index=False)

    ok = long.loc[long['cell_ok'].astype(bool)]
    if len(ok):
        across = (ok.groupby(['metric', 'group', 'kind', 'size_bin'])['value']
                  .agg(n_targets='count', mean='mean',
                       sd=lambda s: float(s.std(ddof=1)) if s.count() > 1 else 0.0,
                       median='median',
                       q25=lambda s: float(s.quantile(.25)),
                       q75=lambda s: float(s.quantile(.75)),
                       min='min', max='max').reset_index())
        across['sem'] = across['sd'] / np.sqrt(across['n_targets'].clip(lower=1))
        across = across.sort_values(['metric', 'size_bin'])
    else:
        across = pd.DataFrame(columns=['metric', 'group', 'kind', 'size_bin', 'n_targets',
                                       'mean', 'sd', 'median', 'q25', 'q75', 'min',
                                       'max', 'sem'])
    across.to_csv(out_dir / 'size_curve_across_targets.csv', index=False)

    PANEL_EXPORT = {
        'vina': ['vina_min', 'vina_raw',
                 'vina_min_median', 'vina_raw_median'],
        'properties': ['sa', 'qed', 'logp', 'tpsa', 'mol_wt'],
    }
    for _grp, _metrics in PANEL_EXPORT.items():
        for _m in _metrics:
            export_panel_csv(across, long, _m, out_dir)

    for vc, fn in [('mean', 'size_curve_wide_mean.csv'),
                   ('sd', 'size_curve_wide_sd.csv'),
                   ('n_targets', 'size_curve_wide_n_targets.csv')]:
        if len(across):
            across.pivot_table(index='size_bin', columns='metric', values=vc,
                               aggfunc='first').to_csv(out_dir / fn)
        else:
            pd.DataFrame().to_csv(out_dir / fn)

    overall = pd.DataFrame(overall_rows)
    overall.to_csv(out_dir / 'overall_target_metrics.csv', index=False)
    if len(overall):
        osum = (overall.groupby(['metric', 'group', 'kind'])['value']
                .agg(n_targets='count', mean='mean',
                     sd=lambda s: float(s.std(ddof=1)) if s.count() > 1 else 0.0,
                     median='median', min='min', max='max').reset_index()
                .sort_values('metric'))
        osum['sem'] = osum['sd'] / np.sqrt(osum['n_targets'].clip(lower=1))
        osum.to_csv(out_dir / 'overall_metric_summary.csv', index=False)
    else:
        osum = pd.DataFrame()

    # census + coverage
    census = pd.DataFrame(census_rows)
    census.to_csv(out_dir / 'size_curve_cell_census.csv', index=False)
    if len(census):
        g = census.groupby('size_bin')
        cov = pd.DataFrame({
            'n_targets_any':               g['n_total'].apply(lambda s: int((s > 0).sum())),
            'n_targets_valid_ge_min':      g['n_valid'].apply(lambda s: int((s >= MIN_CELL_N).sum())),
            'n_targets_scored_raw_ge_min': g['n_scored_raw'].apply(lambda s: int((s >= MIN_CELL_N).sum())),
            'molecules_total':             g['n_total'].sum(),
            'molecules_valid':             g['n_valid'].sum(),
            'molecules_scored_raw':        g['n_scored_raw'].sum(),
            'n_clamped_low':               g['n_clamped_low'].sum(),
            'n_clamped_high':              g['n_clamped_high'].sum(),
        }).reset_index()
        cov['vina_raw_coverage'] = np.where(cov['molecules_total'] > 0,
                                            cov['molecules_scored_raw'] / cov['molecules_total'],
                                            np.nan)
        cov.to_csv(out_dir / 'size_curve_coverage.csv', index=False)
    else:
        cov = pd.DataFrame()

    corr = pd.DataFrame(corr_rows)
    corr.to_csv(out_dir / 'size_curve_correlation.csv', index=False)
    if len(corr):
        csum = (corr.dropna(subset=['spearman_rho'])
                .groupby(['metric', 'group'])['spearman_rho']
                .agg(n_targets='count', mean_rho='mean',
                     sd_rho=lambda s: float(s.std(ddof=1)) if s.count() > 1 else 0.0,
                     median_rho='median',
                     n_positive=lambda s: int((s > 0).sum()),
                     n_negative=lambda s: int((s < 0).sum())).reset_index())
        csum['abs_mean'] = csum['mean_rho'].abs()
        csum = csum.sort_values('abs_mean', ascending=False).drop(columns='abs_mean')
    else:
        csum = pd.DataFrame(columns=['metric', 'group', 'n_targets', 'mean_rho', 'sd_rho',
                                     'median_rho', 'n_positive', 'n_negative'])
    csum.to_csv(out_dir / 'size_curve_correlation_summary.csv', index=False)

    vmed = pd.DataFrame(vmed_rows)
    vmed.to_csv(out_dir / 'vina_median_vs_size_correlation.csv', index=False)
    if len(vmed):
        vsum = (vmed.dropna(subset=['spearman_rho'])
                .groupby(['metric', 'group'])['spearman_rho']
                .agg(n_targets='count', mean_rho='mean',
                     sd_rho=lambda s: float(s.std(ddof=1)) if s.count() > 1 else 0.0,
                     median_rho='median',
                     n_positive=lambda s: int((s > 0).sum()),
                     n_negative=lambda s: int((s < 0).sum())).reset_index())
        vsum['abs_mean'] = vsum['mean_rho'].abs()
        vsum = vsum.sort_values('abs_mean', ascending=False).drop(columns='abs_mean')
    else:
        vsum = pd.DataFrame(columns=['metric', 'group', 'n_targets', 'mean_rho', 'sd_rho',
                                     'median_rho', 'n_positive', 'n_negative'])
    vsum.to_csv(out_dir / 'vina_median_vs_size_correlation_summary.csv', index=False)

    pd.DataFrame([{'metric': k, 'column': v if v else '', 'available': bool(v),
                   'note': notes.get(k, '')} for k, v in sorted(resolved.items())]) \
        .to_csv(out_dir / 'size_curve_metric_columns.csv', index=False)
    if failed:
        pd.DataFrame(failed).to_csv(out_dir / 'size_curve_failed.csv', index=False)

    colors = dict(zip(targets, make_colors(len(targets))))
    groups = []
    for p in panels:
        if p['grp'] not in groups:
            groups.append(p['grp'])
    print(f'\n[info] 绘图：{len(targets)} 个靶标')
    for grp in groups:
        gpanels = [p for p in panels if p['grp'] == grp]
        print(f'  -- {grp} ({len(gpanels)} panels)')
        plot_group(across, long, gpanels, colors, out_dir, grp)
    plot_coverage(cov, out_dir)
    if all_size_parts:
        plot_size_hist(np.concatenate(all_size_parts), out_dir)
    plot_vina_median_corr(vmed, out_dir)

    if len(osum):
        print('\n=== 整体指标（不分 size，跨靶标 mean ± SD）===')
        for _, r in osum.iterrows():
            unit = '%' if r['kind'] in ('rate', 'present_rate') else ''
            mul = 100 if unit else 1
            print(f'  {r["metric"]:28s} {r["mean"]*mul:8.3f}{unit} ± '
                  f'{r["sd"]*mul:7.3f}   n_targets={int(r["n_targets"])}')

    if len(cov):
        print('\n=== 每个 bin 的覆盖 ===')
        for _, r in cov.iterrows():
            print(f'  HA={int(r["size_bin"]):2d}  targets_any={int(r["n_targets_any"]):2d}  '
                  f'valid≥{MIN_CELL_N}={int(r["n_targets_valid_ge_min"]):2d}  '
                  f'molecules={int(r["molecules_total"]):5d}  '
                  f'clamped_lo={int(r["n_clamped_low"]):4d}  '
                  f'clamped_hi={int(r["n_clamped_high"]):4d}')

    if len(csum):
        print('\n=== size 依赖最强的前 12 个指标（分子级 Spearman）===')
        print(csum.head(12).to_string(index=False))

    if len(vsum):
        print(f'\n=== Vina 中位数 ~ size 相关性（bin 内中位数，窗口 {VINA_CORR_BIN_LO}-{VINA_CORR_BIN_HI}）===')
        print(vsum.to_string(index=False))
        print('  解读：mean_rho<0 => 分子越大 vina 越负（越大越好）；>0 => 越大越差')

    print(f'\n[info] 失败 {len(failed)} 个')
    for fp in sorted(out_dir.iterdir()):
        print(f'  -> {fp}')

if __name__ == '__main__':
    main()
