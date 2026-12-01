"""Remove repeated caption prose while preserving protocols and scope."""
import csv,re
from build_tables import HERE
path=HERE/'main.tex';text=path.read_text(encoding='utf-8');changes=[]
captions={
'fig:system':r'Cross-receiver LoRa identification. Source receivers provide labeled training and validation data; dashed arrows transfer selected weights to the frozen classifier. The held-out receiver supplies inference packets from the same enrolled transmitters. IQ waveforms are schematic.',
'fig:architecture':r'HStem architecture: (a) fixed RF views, shared CNN, tokenizer, and attention; (b) hierarchical feature contraction, with positions $\times$ channels, kernel/stride/padding, and nominal support; (c) overlapping eight-tap Conv1D--BN--GELU neighborhoods. Stage 4 is affine; the two MHA blocks have independent weights.',
'fig:matched-tokenizers':r'Matched-support token formation: (a) direct Long-Patch projection; (b) HStem and selected convolution fan-ins for token 1, labeled by zero-based indices; (c) adjacent nominal supports with 94 shared positions. Supports use five-view coordinates with frozen BN; hatching denotes padding. Accuracy uses the paired tokenizer evaluation.',
'fig:receivers':r'Native receiver accuracy. (a) Three-seed means for all ten receivers. (b) HStem minus Spec+Siamese, including all negative differences. Receivers are discrete categories; the dashed line separates folds.',
'fig:confusion':r'Native transmitter confusion with a shared 0--100\% row-normalized scale. Each matrix pools 60,000 predictions from two folds and three seeds, with 6,000 per TX; seeds reuse packets, so these are not independent acquisitions. Diagonal entries and off-diagonal entries $\geq0.5\%$ are labeled.',
'fig:efficiency':r'Native accuracy versus (a) parameter count and (b) batch-128 throughput on the shared RTX 4060 Laptop GPU with FP32 networks and TF32 disabled. Shen-CE is included only in (a), using its checkpoint parameter count.',
'fig:pairs':r'Paired tokenizers. (a) Six training runs: blue solid/orange dashed lines denote folds 0/1; open/filled markers denote individual runs/means. (b) HStem minus Long-Patch per run and the receiver-equal mean with conditional 95\% interval.',
'fig:ablations':r'Mechanism analysis. (a) Paired kernel and normalization contrasts with conditional 95\% receiver intervals. (b) Four BN--GELU accuracy means; the difference between GELU effects is 1.350\,pp.',
'fig:geometry':r'Source-validation features. (a)--(c) Mean $J_w$, $J_c$, and conditional RX scatter across six runs at three feature stages. (d)--(e) All 2,000 final embeddings per model, fold 0/seed 201, colored and marked by TX. PCA bases are independent, so cross-model coordinate distances are incomparable. The supplement retains all six centroid cohorts.',
'tab:arch':r'HStem dimensions and nominal five-view support $R_l$, jump $J_l$, and first center $c_l$ with frozen BN.',
'tab:folds':r'Complementary LoRa receiver folds. Source groups supply training and validation packets.',
'tab:external':r'All LoRa comparison configurations on P-H5$\times$160. Accuracy, macro-F1, and worst-receiver accuracy are percentages; SD is across six training runs. Native preserves each pipeline, whereas Strict-IB fixes the common in-band restriction. Dashes denote unevaluated configurations.',
'tab:paired':r'Paired accuracy differences (pp) and conditional 95\% receiver intervals. The first two rows use the matched tokenizer evaluation; remaining rows use the external comparison protocol.',
'tab:costs':r'Native IQ-to-logits costs on the shared RTX 4060 Laptop GPU. Accuracy averages six runs; costs use fold 0/seed 201 and identical GPU-resident inputs. Latency is p50/p95; throughput uses B128 p50; MiB denotes peak live CUDA allocation.',
'tab:long':r'Matched LoRa tokenizers. Accuracy, macro-F1, and worst-receiver accuracy are percentages.',
'tab:wisig':r'WiSig robustness contrasts (pp). Positive values favor HStem; intervals are conditional 95\% receiver intervals.',
}
for label,new in captions.items():
    pattern=r'\\caption\{(.*?)\}\s*\\label\{'+re.escape(label)+r'\}'
    match=re.search(pattern,text,re.S)
    # Start at the last caption before this label, not a preceding float.
    assert match,label
    start=text.rfind(r'\caption{',0,match.end())
    ending=text.index(r'\label{'+label+'}',start)
    old=text[start:ending]
    replacement=r'\caption{'+new+'}\n'
    text=text[:start]+replacement+text[ending:]
    changes.append(dict(kind='caption_concision',before=old,after=replacement))
path.write_text(text,encoding='utf-8',newline='\n')
with (HERE/'output/editorial_audit/editorial_changes.csv').open('a',encoding='utf-8-sig',newline='') as stream:
    csv.DictWriter(stream,fieldnames=['kind','before','after'],lineterminator='\n').writerows(changes)
print(f'Refined {len(changes)} captions without changing data or display equations.')
