"""Accuracy-blind arithmetic search for genuine, active depth controls."""
from pathlib import Path
import itertools,json,csv
HERE=Path(__file__).resolve().parent
TARGET_P=133690;SHARED_P=47082;TARGET_M=42467328;TARGET_RF=350


def account(strides,kernels,widths,groups=None):
    groups=groups or [1]*len(strides)
    n=8192;cin=32;params=0;macs=0;rf=1;jump=1;layers=[]
    for i,(s,k,c,g) in enumerate(zip(strides,kernels,widths,groups,strict=True)):
        if cin%g or c%g or k<s:return None  # no discarded intermediate positions for MAC matching
        if i<len(strides)-1:
            total=k-s;left=total//2;right=total-left
        else:total=max(k-s,0);left=total//2;right=total-left
        out=(n+total-k)//s+1
        p=cin*c*k//g+c+(2*c if i<len(strides)-1 else 0)
        m=out*cin*c*k//g
        layers.append(dict(in_channels=cin,out_channels=c,kernel=k,stride=s,groups=g,
            padding_left=left,padding_right=right,input_length=n,output_length=out,parameters=p,macs=m))
        params+=p;macs+=m;rf+=(k-1)*jump;jump*=s;n=out;cin=c
    if (n,cin,jump)!=(32,64,256):return None
    result=dict(strides=strides,kernels=kernels,widths=widths,groups=groups,layers=layers,
        parameters=SHARED_P+params,tokenizer_parameters=params,tokenizer_conv_macs=macs,
        tokenizer_receptive_field=rf,nominal_input_receptive_field=rf+10)
    result.update(parameter_error_fraction=(result['parameters']-TARGET_P)/TARGET_P,
        mac_error_fraction=(macs-TARGET_M)/TARGET_M,rf_error_fraction=(rf+10-TARGET_RF)/TARGET_RF)
    return result


def score(r):return abs(r['parameter_error_fraction'])+abs(r['mac_error_fraction'])+abs(r['rf_error_fraction'])


def search():
    candidates={};counts={}
    # Dense2 exact-RF solution cannot meet the canonical MAC/parameter ratio.
    proof=dict(exact_RF_dense2_max_MAC_per_parameter=(512+32*.32)/(1+.32),
        canonical_tokenizer_MAC_per_parameter=TARGET_M/(TARGET_P-SHARED_P),
        assumptions='two dense convolutions, stride16/16, RF340, every intermediate position used; k2>=16 ->k1<=100')
    for depth in (2,3,5):
        best=None;tested=0;feasible=0
        if depth==2:
            configs=(( [16,16],[k1,k2],[c,64],[1,g]) for k1 in range(16,241,2) for k2 in range(16,25)
                for c in range(8,65,2) for g in (1,2,4,8,16) if c%g==0 and 64%g==0)
        elif depth==3:
            configs=(( [8,8,4],[k1,k2,4],[c1,c2,64],[1,1,1])
                for k1 in range(8,129) for k2 in range(8,33) if k1+8*(k2-1)+192==340
                for c1 in range(16,65,2) for c2 in range(32,129,2))
        else:
            configs=(( [4,4,4,2,2],[8,8,8,2,2],[c1,c2,c3,c4,64],[1]*5)
                for c1 in (40,44,48,52,56) for c2 in (56,60,64,68,72)
                for c3 in range(32,97,2) for c4 in range(32,129,2))
        for strides,kernels,widths,groups in configs:
            tested+=1;r=account(strides,kernels,widths,groups)
            if r is None:continue
            if abs(r['parameter_error_fraction'])>.01 or abs(r['mac_error_fraction'])>.01 or abs(r['rf_error_fraction'])>.03:continue
            feasible+=1
            if best is None or (score(r),sum(groups),sum(widths))<(score(best),sum(best['groups']),sum(best['widths'])):best=r
        if best is None:raise RuntimeError('No honest matched candidate: '+str(depth))
        # Redistribute asymmetric layer padding to align the overall support with baseline where possible.
        # Three-stage first/second total pads sum to the same global84 as baseline; solve left padding42.
        if depth==3:
            first,second=best['layers'][:2]
            total1=first['padding_left']+first['padding_right'];total2=second['padding_left']+second['padding_right']
            choices=[(a,b) for a in range(total1+1) for b in range(total2+1) if a+8*b==42]
            if not choices:raise RuntimeError('Cannot align three-stage sampling origin')
            a,b=min(choices,key=lambda v:abs(v[0]-total1/2)+abs(v[1]-total2/2))
            first.update(padding_left=a,padding_right=total1-a);second.update(padding_left=b,padding_right=total2-b)
        best['depth']=depth;best['score_accuracy_blind']=score(best)
        candidates[str(depth)]=best;counts[str(depth)]=dict(configurations_enumerated=tested,feasible=feasible)
    baseline=account([4,4,4,4],[8,8,8,4],[48,64,64,64]);baseline['depth']=4
    candidates['4']=baseline
    natural={}
    for d,ss in [(2,[16,16]),(3,[8,8,4]),(4,[4,4,4,4]),(5,[4,4,4,2,2])]:
        natural[str(d)]=account(ss,[2*s if i<d-1 else s for i,s in enumerate(ss)],[48]+[64]*(d-1))
    for candidate in candidates.values():
        used=set(range(32))
        coverage=[]
        for layer in reversed(candidate['layers']):
            used={o*layer['stride']-layer['padding_left']+k for o in used for k in range(layer['kernel'])
                  if 0<=o*layer['stride']-layer['padding_left']+k<layer['input_length']}
            coverage.append(dict(layer_input_length=layer['input_length'],used_positions=len(used)))
            assert len(used)==layer['input_length'],'Dead intermediate compute detected'
        candidate['all_intermediate_positions_used']=coverage
    result=dict(status='MATH_ONLY_NO_ACCURACY_ACCESS',target=dict(parameters=TARGET_P,tokenizer_macs=TARGET_M,nominal_RF=350),
        candidate_search_counts=counts,dense2_feasibility_proof=proof,matched_candidates=candidates,
        natural_candidates_not_formally_scheduled=natural,
        limitation='Depth2 uses grouped final projection; other widths/kernels differ. This tests depth plus compute allocation, not isolated depth or universal optimality.')
    (HERE/'evidence').mkdir(parents=True,exist_ok=True)
    (HERE/'evidence/S60B_DEPTH_DESIGN.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    rows=[{'depth':d,'strides':str(c['strides']),'kernels':str(c['kernels']),'widths':str(c['widths']),'groups':str(c['groups']),
        'parameters':c['parameters'],'tokenizer_MAC':c['tokenizer_conv_macs'],'nominal_RF':c['nominal_input_receptive_field'],
        'parameter_error_pct':100*c['parameter_error_fraction'],'MAC_error_pct':100*c['mac_error_fraction'],'RF_error_pct':100*c['rf_error_fraction']} for d,c in sorted(candidates.items())]
    with (HERE/'evidence/S60B_DEPTH_CANDIDATES.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({'counts':counts,'selected':rows,'dense2_proof':proof}))


if __name__=='__main__':search()
