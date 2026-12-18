"""Read-only supplementary analysis of the complete R07A-W derived campaign."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEY = ['cell_id', 'seed']
FACTORS = ['learning_rate', 'reg_spikes', 'reg_neurons']
SPIKES = 'validation_emitted_spikes_total_mean'
HIDDEN = 'validation_hidden_spikes_total_mean'
OUTPUT = 'validation_output_spikes_total_mean'
ACC = 'acc_validation'
LAYERS = ['input', 'recurrent', 'output']
FILES = ['repetitions', 'curves', 'per_class', 'gradient_samples',
         'weight_telemetry', 'sample_selected_final', 'conditions']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def frontier(frame, benefit, cost):
    """Strict Pareto dominance; retain exact ties."""
    x, y = frame[benefit].to_numpy(), frame[cost].to_numpy()
    return frame.loc[~((x[None, :] >= x[:, None]) & (y[None, :] <= y[:, None]) &
                       ((x[None, :] > x[:, None]) | (y[None, :] < y[:, None]))).any(axis=1)]


def projection(norm, regularizer, cosine):
    """Signed projection relative to classification norm; zero penalty is zero."""
    return ((regularizer / norm) * cosine).mask((regularizer == 0) & (norm > 0), 0).where(norm > 0)


def window(epoch):
    return pd.cut(epoch, [0, 10, 20, 30], labels=['early', 'middle', 'late'])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(source != output and source not in output.parents, 'Output must be outside source')
    require(not output.exists(), 'Output already exists')
    summary = json.loads((source / 'summary.json').read_text())
    require(summary['complete_primary_grid'] and summary['sample_analysis'], 'Need complete sample-enabled campaign')
    data = {n: pd.read_csv(source / (n + '.csv')) for n in FILES}
    for n in FILES[:-1]:
        require(set(data[n].role) == {'primary', 'bridge'}, 'Unexpected roles: ' + n)
        data[n] = data[n].loc[data[n].role == 'primary'].copy()
    r, c, pc, g, w, s, cond = (data[n] for n in FILES)
    require(len(r) == 360 and r.cell_id.nunique() == 120 and not r.duplicated(KEY).any() and
            r.groupby('cell_id').seed.apply(lambda x: set(x) == {42, 43, 44}).all(), 'Primary repetition coverage')
    require(len(r[FACTORS].drop_duplicates()) == 120 and r.groupby('cell_id')[FACTORS].nunique().eq(1).all().all(), 'Factor coverage')
    identity = KEY + ['stage', 'experiment_id'] + FACTORS
    for n, d, suffix, count in [('curves', c, ['epoch'], 30), ('weights', w, ['epoch'], 30),
                                 ('gradients', g, ['epoch'], 7), ('classes', pc, ['phase', 'label'], 12),
                                 ('samples', s, ['phase', 'sample_id'], 240)]:
        require(len(d) == 360 * count and not d.duplicated(KEY + suffix).any() and
                d.groupby(KEY).size().eq(count).all() and
                len(d[identity].drop_duplicates().merge(r[identity], on=identity)) == 360,
                'Coverage or identity: ' + n)
    require(c.groupby(KEY).epoch.apply(lambda x: set(x) == set(range(1, 31))).all() and
            w.groupby(KEY).epoch.apply(lambda x: set(x) == set(range(1, 31))).all() and
            g.groupby(KEY).epoch.apply(lambda x: set(x) == {1, 5, 10, 15, 20, 25, 30}).all(), 'Epoch coverage')
    require(pc.groupby(KEY + ['phase']).size().eq(6).all() and s.groupby(KEY + ['phase']).size().eq(120).all() and
            set(pc.phase) == set(s.phase) == {'selected', 'final'}, 'Phase coverage')
    require(np.isfinite(c[[ACC, SPIKES]]).all().all() and c[ACC].between(0, 1).all() and c[SPIKES].ge(0).all(), 'Curve values')
    require(s.expected_correctness.between(0, 1).all() and np.isfinite(s.total_spikes).all() and s.total_spikes.ge(0).all(), 'Sample values')
    require(pc.validation_accuracy_expected_per_class.between(0, 1).all(), 'Class values')
    class_key = KEY + ['phase', 'label']
    reconstructed = s.rename(columns={'label_recorded': 'label'}).groupby(class_key).expected_correctness.agg(['mean', 'size']).reset_index().merge(pc, on=class_key)
    require(len(reconstructed) == len(pc) and np.allclose(reconstructed['mean'], reconstructed.validation_accuracy_expected_per_class, atol=1e-8, rtol=0) and reconstructed['size'].eq(reconstructed.validation_class_sample_count).all(), 'Class reconstruction mismatch')
    c = c.sort_values(KEY + ['epoch'])
    for phase in ['selected', 'final']:
        idx = r[KEY + ['selected_epoch']].rename(columns={'selected_epoch': 'epoch'}) if phase == 'selected' else r[KEY].assign(epoch=30)
        vals = idx.merge(c[KEY + ['epoch', ACC, SPIKES]], on=KEY + ['epoch']).merge(r, on=KEY)
        require(np.allclose(vals[ACC], vals[phase + '_' + ACC], atol=1e-10, rtol=0) and
                np.allclose(vals[SPIKES], vals[phase + '_' + SPIKES], atol=1e-8, rtol=0), 'Phase mismatch')
        require(len(s[s.phase == phase][KEY + ['epoch']].drop_duplicates().merge(idx, on=KEY + ['epoch'])) == 360, 'Sample epoch mismatch')
        sm = s[s.phase == phase].groupby(KEY)[['expected_correctness', 'total_spikes']].mean().reset_index().merge(r, on=KEY)
        require(np.allclose(sm.expected_correctness, sm[phase + '_' + ACC], atol=1e-8, rtol=0) and
                np.allclose(sm.total_spikes, sm[phase + '_' + SPIKES], atol=1e-8, rtol=0), 'Sample mean mismatch')
    last_best = c.loc[c[ACC].eq(c.groupby(KEY)[ACC].transform('max'))].groupby(KEY).epoch.max().reset_index().merge(r, on=KEY)
    require(last_best.epoch.eq(last_best.selected_epoch).all(), 'Selection mismatch')
    tables = {}
    robust = []
    fronts = []
    for phase in ['selected', 'final']:
        a, b = phase + '_' + ACC, phase + '_' + SPIKES
        q = r.groupby('cell_id').agg(mean_accuracy=(a, 'mean'), worst_seed=(a, 'min'), seed_sd=(a, 'std'), mean_spikes=(b, 'mean'))
        p = pc[pc.phase == phase].groupby('cell_id').validation_accuracy_expected_per_class.min()
        q['worst_class_seed'] = p
        q['pooled_p95_spikes'] = s[s.phase == phase].groupby('cell_id').total_spikes.quantile(.95)
        q = q.reset_index().merge(r[['cell_id'] + FACTORS].drop_duplicates(), on='cell_id').merge(cond[['cell_id', a + '_mean', b + '_mean']], on='cell_id')
        require(len(q) == 120 and np.allclose(q.mean_accuracy, q[a + '_mean']) and np.allclose(q.mean_spikes, q[b + '_mean']), 'Condition mismatch')
        q = q.drop(columns=[a + '_mean', b + '_mean']).assign(phase=phase)
        robust.append(q)
        for benefit, cost in [('mean_accuracy', 'mean_spikes'), ('worst_seed', 'mean_spikes'), ('worst_class_seed', 'mean_spikes'), ('mean_accuracy', 'pooled_p95_spikes'), ('worst_seed', 'pooled_p95_spikes')]:
            fronts.append(frontier(q, benefit, cost).assign(benefit=benefit, cost=cost))
    tables['robustness'] = pd.concat(robust)
    tables['robust_frontiers'] = pd.concat(fronts)
    late = c[c.epoch >= 21].groupby(KEY)
    dynamics = late.agg(late_accuracy=(ACC, 'mean'), late_sd=(ACC, 'std'), late_spikes=(SPIKES, 'mean'), late_hidden=(HIDDEN, 'mean'), late_output=(OUTPUT, 'mean')).reset_index()
    slopes = late[[ACC, SPIKES, HIDDEN, OUTPUT]].apply(lambda z: pd.Series({name: np.polyfit(np.arange(21, 31), z[col], 1)[0] for name, col in [('late_accuracy_slope', ACC), ('late_spike_slope', SPIKES), ('late_hidden_slope', HIDDEN), ('late_output_slope', OUTPUT)]})).reset_index()
    dynamics = dynamics.merge(slopes, on=KEY).merge(r[KEY + FACTORS + ['selected_epoch', 'selected_' + ACC, 'final_' + ACC]], on=KEY)
    dynamics['peak_drop'] = dynamics['selected_' + ACC] - dynamics['final_' + ACC]
    dynamics = dynamics.merge(c.groupby(KEY)[ACC].mean().rename('epoch_mean_accuracy').reset_index(), on=KEY)
    for threshold in [.6, .7, .8]:
        dynamics = dynamics.merge(c[c[ACC] >= threshold].groupby(KEY).epoch.min().rename('first_epoch_' + str(int(threshold * 100))).reset_index(), on=KEY, how='left')
    tables['learning_repetitions'] = dynamics
    tables['learning_cells'] = dynamics.groupby('cell_id').mean(numeric_only=True).drop(columns=['seed']).reset_index()
    budgets = c.groupby(['epoch', 'cell_id'])[[ACC, SPIKES]].mean().reset_index()
    budgets['accuracy_rank'] = budgets.groupby('epoch')[ACC].rank(ascending=False, method='min')
    tables['budget_ranks'] = budgets
    rank = r.pivot(index='cell_id', columns='seed', values='final_' + ACC)
    tables['seed_rank_correlation'] = rank.corr(method='spearman').reset_index()
    hold = []
    for seed in rank:
        scores = rank.drop(columns=seed).mean(axis=1)
        for cell in scores[np.isclose(scores, scores.max(), atol=1e-12, rtol=0)].index:
            hold.append({'held_seed': seed, 'cell_id': cell, 'held_accuracy': rank.loc[cell, seed], 'held_rank': rank[seed].rank(ascending=False, method='min').loc[cell]})
    tables['leave_seed_out'] = pd.DataFrame(hold)
    grad, weights = [], []
    for layer in LAYERS:
        prefix = 'gradient_' + layer + '_'
        d = g[KEY + FACTORS + ['epoch']].copy()
        for term in ['l1', 'l2']:
            d[term + '_ratio'] = (g[prefix + term + '_l2_norm'] / g[prefix + 'classification_l2_norm']).where(g[prefix + 'classification_l2_norm'] > 0)
            d[term + '_projection'] = projection(g[prefix + 'classification_l2_norm'], g[prefix + term + '_l2_norm'], g[prefix + 'classification_' + term + '_cosine'])
        d['combined_projection'] = d.l1_projection + d.l2_projection
        d['classification_norm'] = g[prefix + 'classification_l2_norm']
        d['total_to_classification'] = (g[prefix + 'total_l2_norm'] / g[prefix + 'classification_l2_norm']).where(g[prefix + 'classification_l2_norm'] > 0)
        grad.append(d.assign(layer=layer, window=window(d.epoch)))
        prefix = 'weight_' + layer + '_'
        metrics = ['effective_changed_fraction', 'effective_mean_abs_change', 'master_mean_abs_change', 'master_relative_l2_change']
        d = w[KEY + FACTORS + ['epoch'] + [prefix + m for m in metrics]].rename(columns={prefix + m: m for m in metrics})
        weights.append(d.assign(layer=layer, window=window(d.epoch)))
    tables['gradient_projections'] = pd.concat(grad).replace([np.inf, -np.inf], np.nan)
    tables['weight_movement'] = pd.concat(weights)
    for name in ['gradient_projections', 'weight_movement']:
        d = tables[name]
        metrics = [col for col in d if col not in KEY + FACTORS + ['epoch', 'layer', 'window']]
        by_rep = d.groupby(KEY + FACTORS + ['layer', 'window'], observed=True)[metrics].median().reset_index()
        tables[name + '_by_repetition'] = by_rep
        tables[name + '_by_factor'] = by_rep.groupby(FACTORS + ['layer', 'window'], observed=True)[metrics].agg(['median', 'count']).pipe(lambda x: x.set_axis(['_'.join(k) for k in x.columns], axis=1)).reset_index()
        assoc = by_rep.merge(dynamics[KEY + ['late_sd', 'peak_drop', 'final_' + ACC]], on=KEY)
        rows = []
        for (seed, layer, period), part in assoc.groupby(['seed', 'layer', 'window'], observed=True):
            for m in metrics:
                for target in ['late_sd', 'peak_drop', 'final_' + ACC]:
                    pair = part[[m, target]].dropna()
                    rho = pair[m].rank().corr(pair[target].rank()) if len(pair) > 2 and pair[m].nunique() > 1 and pair[target].nunique() > 1 else np.nan
                    rows.append(dict(seed=seed, layer=layer, window=period, metric=m, outcome=target, n=len(pair), spearman=rho))
        tables[name + '_associations'] = pd.DataFrame(rows)
    output.mkdir(parents=True)
    (output / 'tables').mkdir(); (output / 'figures').mkdir()
    for name, d in tables.items():
        d.to_csv(output / 'tables' / (name + '.csv'), index=False)
    def plot(name, draw):
        fig, ax = plt.subplots(figsize=(8, 5)); draw(ax); fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(output / 'figures' / (name + '.' + ext), dpi=150)
        plt.close(fig)
    q = tables['robustness'].query('phase == "final"')
    def scatter(ax):
        ax.scatter(q.mean_spikes, 100*q.worst_seed, alpha=.5, label='All cells')
        f = frontier(q, 'worst_seed', 'mean_spikes').sort_values('mean_spikes')
        ax.plot(f.mean_spikes, 100*f.worst_seed, 'o-', label='Worst-seed frontier'); ax.set(xscale='log', xlabel='Mean spikes/sample', ylabel='Worst seed accuracy (%)'); ax.legend()
    plot('robust_frontier', scatter)
    candidates = ['cell_030', 'cell_034', 'cell_035', 'cell_055']
    def learning(ax):
        for cell in candidates:
            v = budgets[budgets.cell_id == cell]; ax.plot(v.epoch, 100*v[ACC], label=cell)
        ax.set(xlabel='Epoch', ylabel='Mean accuracy (%)'); ax.legend()
    plot('learning', learning)
    def layerplot(ax, name, metric):
        d = tables[name + '_by_repetition']; d = d[(d.layer == 'input') & d.cell_id.isin(candidates)]
        for cell in candidates:
            v = d[d.cell_id == cell].groupby('window', observed=True)[metric].median().reindex(['early', 'middle', 'late']); ax.plot(v.index, v, 'o-', label=cell)
        ax.set(ylabel=metric.replace('_', ' '), xlabel='Training window'); ax.legend()
    plot('gradient_projection', lambda ax: layerplot(ax, 'gradient_projections', 'combined_projection'))
    plot('weight_turnover', lambda ax: layerplot(ax, 'weight_movement', 'effective_changed_fraction'))
    lines = ['# RSNN weekend campaign — supplementary analysis', '', '> Exploratory under recorded indexing; no new training or checkpoint policy.', '', '## Coverage and robustness', '', '360 primary repetitions; 12 bridges excluded. Accuracy is expected fractional tie credit. Worst class is the minimum over recorded class and seed; p95 pools 360 repeated sample-seed observations per cell/phase. Neither is an independent dataset estimate.', '', '| Cell | Final mean % | Worst seed % | Worst class-seed % | Mean spikes | P95 spikes |', '|---|---:|---:|---:|---:|---:|']
    for cell in candidates:
        v = q.set_index('cell_id').loc[cell]; lines.append(f'| {cell} | {100*v.mean_accuracy:.2f} | {100*v.worst_seed:.2f} | {100*v.worst_class_seed:.2f} | {v.mean_spikes:.2f} | {v.pooled_p95_spikes:.2f} |')
    lines += ['', f"Highest observed worst-class-seed cell: {q.loc[q.worst_class_seed.idxmax(), 'cell_id']} (ties retained in tables).", '', '![Worst-seed frontier](figures/robust_frontier.png)', '', '## Learning dynamics and ranking', '', f'{int((dynamics.peak_drop >= .05 - 1e-12).sum())} repetitions lose at least 5 pp from peak to final; mean drop {100*dynamics.peak_drop.mean():.2f} pp. {int((dynamics.selected_epoch == 30).sum())} select epoch 30. Late window = 21–30, sample SD; slope is ordinary least squares per epoch. Threshold not reached is missing. Epoch mean is discrete equal-weight accuracy, not extrapolated AUC.', '', '![Learning curves](figures/learning.png)', '', 'Budget ranks are descriptive fixed-epoch comparisons; leave-one-seed-out uses the other two seeds on the same split, not independent validation.', '', '## Gradient interactions', '', 'Projection = norm(weighted regularizer)/norm(classification) × cosine; zero regularizer contributes zero, undefined nonzero direction remains missing. Combined projection is the sum of L1 and L2 projections, not the Adamax update. Windows 1–10, 11–20, 21–30; first-batch snapshots only. Medians within repetition precede factor aggregation. Within-seed Spearman associations are exploratory and confounded by hyperparameters; no causal claims or p-values.', '', '![Input gradient projection](figures/gradient_projection.png)', '', '## Quantized weight movement', '', 'Effective changed fraction and mean absolute change compare consecutive epoch endpoints; master movement is separate. Medians within repetition precede factor summaries; associations with late variability and peak drop are descriptive, not optimizer-step trajectories. No energy claim.', '', '![Input effective turnover](figures/weight_turnover.png)', '', '## Supporting tables', '']
    # Keep numerical interpretation close to the figures rather than hardcoding outcomes.
    interpretation = ['### Candidate diagnostics', '', '| Cell | Late mean % | Late temporal SD pp | Peak drop pp |', '|---|---:|---:|---:|']
    for cell in candidates:
        v = tables['learning_cells'].set_index('cell_id').loc[cell]
        interpretation.append(f'| {cell} | {100*v.late_accuracy:.2f} | {100*v.late_sd:.2f} | {100*v.peak_drop:.2f} |')
    interpretation += ['', '| Cell | Layer | Late L2 projection | Late effective changed fraction | Late master mean abs change |', '|---|---|---:|---:|---:|']
    gd = tables['gradient_projections_by_repetition']; wd = tables['weight_movement_by_repetition']
    for cell in candidates:
        for layer in LAYERS:
            gv = gd[(gd.cell_id == cell) & (gd.layer == layer) & (gd.window == 'late')].l2_projection.median()
            wv = wd[(wd.cell_id == cell) & (wd.layer == layer) & (wd.window == 'late')]
            interpretation.append(f'| {cell} | {layer} | {gv:.4g} | {wv.effective_changed_fraction.median():.3f} | {wv.master_mean_abs_change.median():.4g} |')
    interpretation += ['', 'Values are medians of per-repetition medians; signed projections can be extreme for small classification norms. Inspect the classification norm and valid counts before interpreting ratios. Output penalties are disabled. The tables include all layers, factor combinations, and training windows.', '']
    lines[lines.index('## Supporting tables'):lines.index('## Supporting tables')] = interpretation
    lines += [f'- [{n}](tables/{n}.csv)' for n in tables]
    lines += ['', '## Limitations', '', 'One validation split, three seeds, seed/device confounded outside bridges; no test data. Recorded class/target semantics unresolved. No semantic sample analysis, new stopping policy or training recommendation is validated. Derived tables rechecked, original raw archive payloads not independently verified.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    provenance = {'source_sha256': {n: digest(source / n) for n in ['summary.json'] + [n + '.csv' for n in FILES]}, 'script_sha256': digest(Path(__file__)), 'recorded_dataset_sha256': summary['recorded_dataset_sha256'], 'training_revision': summary['training_revision'], 'stages': summary['stages'], 'pandas': pd.__version__, 'numpy': np.__version__, 'matplotlib': matplotlib.__version__}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (output / 'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(output)}\n' for p in sorted(output.rglob('*')) if p.is_file()))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(run(args.analysis, args.output))
