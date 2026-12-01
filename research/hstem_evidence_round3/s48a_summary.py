"""Summarize the complete primary grid and retain its six paired estimates."""
import csv
from statistics import mean
from common import HERE, csv_write, read, sha, write


def table(name):
    with (HERE / f'S48A_{name}.csv').open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    run = read(HERE / 'S48A_EXECUTION.json')
    if run['status'] != 'COMPLETE' or sha(HERE / 'S48A_FROZEN.json') != run['registration_sha256']:
        raise ValueError('Incomplete or inconsistent S48-A run')
    decisions, decomposition = table('DECISIONS'), table('DECOMPOSITION')
    rows = []
    for family, reference in [('CFO','clean'),('Timing','common_content')]:
        selected = [r for r in decomposition if (r['family'],r['reference'],r['layer'])==(family,reference,'pooled64')]
        for strength in sorted({r['strength'] for r in selected},key=float):
            geometric = [r for r in selected if r['strength']==strength]
            arms = {a:[r for r in decisions if (r['family'],r['reference'],r['strength'],r['arm'])==(family,reference,strength,a)]
                    for a in ('H0','LP')}
            if any(len(v)!=6 for v in (geometric,*arms.values())):
                raise ValueError('Incomplete primary grid')
            row = dict(family=family, strength=strength, paired_runs=6, reference=reference)
            for field in ('log_ratio_advantage','log_drift_contribution','log_separation_contribution'):
                values = [float(r[field]) for r in geometric if r[field]!='']
                row[field] = mean(values) if len(values)==6 else None
            for arm, arm_rows in arms.items():
                for field in ('clean_accuracy','perturbed_accuracy','drop_pp','common_correct_flip_fraction',
                              'normalized_clean_margin','normalized_perturbed_margin','normalized_margin_loss'):
                    row[f'{arm}_{field}'] = mean(float(r[field]) for r in arm_rows)
            row['H0_minus_LP_perturbed_accuracy_pp'] = 100*(row['H0_perturbed_accuracy']-row['LP_perturbed_accuracy'])
            row['H0_minus_LP_common_flip_pp'] = 100*(row['H0_common_correct_flip_fraction']-row['LP_common_correct_flip_fraction'])
            rows.append(row)
    csv_write(HERE/'S48A_PRIMARY_SUMMARY.csv',rows)
    summary = {}
    for family in ('CFO','Timing'):
        active = [r for r in rows if r['family']==family and r['strength']!='0']
        summary[family] = dict(levels=len(active),
            separation_positive_levels=sum(r['log_separation_contribution']>0 for r in active),
            drift_positive_levels=sum(r['log_drift_contribution']>0 for r in active),
            ratio_advantage_positive_levels=sum(r['log_ratio_advantage']>0 for r in active),
            hstem_higher_perturbed_accuracy_levels=sum(r['H0_minus_LP_perturbed_accuracy_pp']>0 for r in active),
            hstem_lower_common_flip_levels=sum(r['H0_minus_LP_common_flip_pp']<0 for r in active),
            mean_across_test_grid={k:mean(r[k] for r in active) for k in active[0] if k.startswith(('H0_','LP_','log_'))})
    write(HERE/'S48A_INTERPRETATION_DATA.json',dict(aggregation='Unweighted descriptive mean across registered levels and six fold/seed pairs',
         levels=rows, summary=summary, undefined_log_decompositions=sum(r['log_ratio_advantage']=='' for r in decomposition)))
    print('S48-A primary grid and descriptive summaries saved.',flush=True)


if __name__ == '__main__':
    main()
