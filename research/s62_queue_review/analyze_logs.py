"""No invented stage timings: separate observed loop time from estimated bookkeeping."""
from qreview_common import *
import statistics


def main():
    root=Path('D:/crossatten/.execution-s60bc/runs');records=[];gaps=[]
    for folder in sorted(root.iterdir()):
        path=folder/'history.csv'
        if not path.exists():continue
        rows=list(csv.DictReader(path.open(encoding='utf-8')))
        if not rows:continue
        loops=[float(r['elapsed_seconds']) for r in rows if 0<float(r['elapsed_seconds'])<300]
        overhead=[]
        for a,b in zip(rows,rows[1:]):
            begin=datetime.fromisoformat(a['finished_at']);end=datetime.fromisoformat(b['finished_at']);delta=(end-begin).total_seconds()
            if delta>300:
                gaps.append(dict(id=folder.name,previous_finish=begin.isoformat(),next_finish=end.isoformat(),gap_seconds=delta));continue
            overhead.append(delta-float(b['elapsed_seconds']))
        mean_overhead=statistics.mean(overhead) if overhead else None
        records.append(dict(id=folder.name,epochs_logged=len(rows),measured_loop_mean_seconds=statistics.mean(loops),measured_loop_median_seconds=statistics.median(loops),
            mean_checkpoint_plus_bookkeeping_proxy_seconds=mean_overhead,
            proxy_resolution='finished_at has1-second resolution; averaged signed differences, not clipped per-epoch',
            augmentation_seconds='',forward_seconds='',backward_seconds='',source_validation_seconds='',checkpoint_seconds='',
            component_availability='not recorded separately; cannot recover from historical aggregate logs'))
    write_csv(PUB/'HISTORICAL_TIMING_ANALYSIS.csv',records)
    write(PUB/'LOG_GAPS.json',dict(time=now(),long_gaps=gaps,
        separate_stage_timings_identifiable_from_old_logs=False,
        method='elapsed_seconds is train+validation only; finish deltas minus current loop are previous checkpoint/bookkeeping proxies, not pure checkpoint measurement',
        next_measurement='isolated source-only CUDA-event/wall profile after S60 frees the GPU; no changes to active formal fits'))
    print('Analyzed',len(records),'fit logs; long gaps:',len(gaps),flush=True)


if __name__=='__main__':main()
