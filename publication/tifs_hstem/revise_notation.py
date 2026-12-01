"""One-time, baseline-backed notation and language revision. Never runs models."""
from pathlib import Path
import csv,json,re
from build_tables import HERE

OUT=HERE/'output/notation_audit'
source=(OUT/'before/main.tex').read_text(encoding='utf-8')
changes=[]

def replace(old,new,page,kind='editorial style',basis='IEEE editorial style; author review'):
    global source
    assert old in source,old[:120]
    source=source.replace(old,new)
    changes.append(dict(original_page=page,issue_type=kind,before=old,after=new,basis=basis))

def section(start,end,new,page,kind='missing mathematical definition'):
    a=source.index(start);b=source.index(end,a)
    replace(source[a:b],new+'\n\n',page,kind)

replace('Radio-frequency fingerprint identification, LoRa, cross-receiver identification, tokenization, parameter efficiency, representation analysis.',
        'Cross-receiver identification, LoRa, parameter efficiency, radio-frequency fingerprint identification, representation analysis, tokenization.',1)
replace('A complementary architectural question is how local RF features should be assembled before global attention.',
        'We investigate how constructing local RF features before global attention affects cross-receiver identification.',1,'optional style improvement')
replace('A shared convolutional neural network (CNN) produces \\(8192\\times32\\) features. Four strided stages generate \\(32\\times64\\) tokens: three combine one-dimensional convolution (Conv1D), batch normalization (BN), and a Gaussian error linear unit (GELU), followed by an affine stage.',
        'A shared convolutional neural network (CNN) produces 8,192 positions with 32 channels. Four strided stages produce 32 tokens, each with 64 channels. The first three stages combine one-dimensional convolution (Conv1D), batch normalization (BN), and a Gaussian error linear unit (GELU); the fourth is affine.',1,'semantic correction')
replace('at matched input views, nominal convolutional support, token geometry, and attention architecture. Ablations explain the structural differences; seven external configurations establish the common-protocol accuracy--parameter trade-off.',
        'under matched input representations, nominal convolutional support, token geometry, and attention architecture. Comparisons with seven external baseline configurations characterize the accuracy--parameter trade-off under a common protocol.',1)
replace('with a conditional 95\\% receiver interval of','with a conditional 95\\% receiver-bootstrap confidence interval (CI) of',1,'statistical terminology')
replace('97.325\\% macro-F1','97.325\\% macro-averaged F1 score (macro-F1)',1,'missing terminology definition')
replace('it reduces parameters by 99.04\\% and improves batch-128 throughput by 1.96 times on a shared graphics processing unit (GPU).',
        'it reduces the parameter count by 99.04\\% and achieves 1.96 times the throughput at a batch size of 128 on a shared graphics processing unit (GPU).',1,'semantic correction')
replace('Our contribution is an RF-specific construction and a matched cross-receiver analysis of these established architectural ideas.',
        'Unlike image classification, our setting requires transmitter discrimination across heterogeneous RF receivers; we evaluate hierarchical tokenization with matched architectural controls.',2,'optional style improvement')

replace('\\left(j2\\pi','\\left(\\mathrm{j}2\\pi',2,'mathematical typography')
replace('Let \\(y\\) identify a transmitter and \\(r\\) a receiver, with RF-chain operators \\(\\mathcal T_y\\) and \\(\\mathcal R_r\\). For channel impulse response \\(h_\\eta\\), aligned start \\(t_0\\), and additive noise \\(e[n]\\),',
        'Let \\(s(t)\\) be the transmitted baseband waveform and \\(y,r\\) index TX and RX, with RF-chain operators \\(\\mathcal T_y,\\mathcal R_r\\). The index \\(\\eta\\) specifies the propagation condition. For channel impulse response \\(h_\\eta\\), aligned start \\(t_0\\), and additive noise \\(e[n]\\),',2,'missing mathematical definition')
replace('The hardware operators include gain, phase, and nonlinear distortion. Repeated preambles share modulation structure while retaining hardware and propagation effects; the classifier learns transmitter discrimination across receivers.',
        r'Here, \(\mathrm j^2=-1\), \(*\) denotes convolution, and \(\mathbf x=[x_{yr}[0],\ldots,x_{yr}[N-1]]^\top\in\mathbb C^N\) is the received window. The hardware operators include gain, phase, and nonlinear distortion.',2,'missing mathematical definition')
section(r'The enrolled set is',r'\subsection{Why Token Formation Matters}',r'''The enrolled class set is \(\mathcal Y=\{0,\ldots,9\}\), with disjoint source and held-out receiver sets \(\mathcal R_{\mathrm s},\mathcal R_{\mathrm h}\). The model \(f_\theta:\mathbb C^N\to\mathbb R^{10}\) maps an input window to TX logits; \(\theta\) contains its trainable parameters. Source validation selects \(\theta^*\), which remains fixed during inference: \(\hat y=\operatorname*{arg\,max}_{j\in\mathcal Y}[f_{\theta^*}(\mathbf x)]_j\). RX identities determine splits and validation weights (Fig.~\ref{fig:system}).''',2)

replace('an aligned, complex baseband window \\(x\\)','an aligned, complex baseband window \\(\\mathbf x\\)',3)
replace(r'\sum_m|x[m]|^2',r'\sum_{m=0}^{N-1}|x[m]|^2',3,'missing mathematical definition')
replace('The mask is \\(M[k]=\\mathbf{1}_{\\{|f_k|\\leq B/2\\}}\\), where \\(f_k\\) is the signed discrete Fourier transform (DFT) bin frequency; fast Fourier transform (FFT) and inverse fast Fourier transform (IFFT) implement the transforms. The spacing is \\(f_s/N\\approx122.07\\) Hz, retaining bins \\(-512\\) through \\(512\\), including direct current (DC) and both edges. Reconstruction preserves the sampling rate.',
        r'Here, \(\mathcal F,\mathcal F^{-1}\) are the discrete Fourier transform (DFT) and its inverse, \(\odot\) is elementwise multiplication, and \(M[k]=\mathbf 1_{\{|f_k|\le B/2\}}\), with signed bin frequency \(f_k\) and indicator \(\mathbf 1\). Fast Fourier transform (FFT) and inverse fast Fourier transform (IFFT) implement these operators. The DFT bin spacing is \(f_s/N\approx122.07\) Hz; the mask retains bins \(-512\) through \(512\), including direct current (DC) and both edges.',3,'missing mathematical definition')
replace('Write \\(k^*(i)\\) for the DFT bin at output index \\(i\\) in \\(\\mathrm{fftshift}\\) order, and define',
        r'For \(i=0,\ldots,N-1\), let \(k^*(i)\) denote the DFT bin in \(\mathrm{fftshift}\) order. With natural logarithms, define',3,'missing mathematical definition')
replace(r'\max(\operatorname{sd}(g),\epsilon)',r'\max(s_g,\epsilon)',3,'mathematical notation')
replace('The spectral standard deviation uses the sample convention. Rows of \\(F\\in\\mathbb R^{8192\\times5}\\) are \\([I[i],Q[i],S[i],A[i],\\phi[i]]\\): \\(S\\) is frequency-indexed and the other channels are sample-indexed. All tokenizer controls share the full-window reconstruction and spectral normalization.',
        r'Here, \(\bar g=N^{-1}\sum_{i=0}^{N-1}g[i]\), \(s_g=[(N-1)^{-1}\sum_{i=0}^{N-1}(g[i]-\bar g)^2]^{1/2}\), and \(\operatorname{atan2}\) is the four-quadrant arctangent. The \(i\)th row of \(\mathbf F\in\mathbb R^{8192\times5}\) is \([I[i],Q[i],S[i],A[i],\phi[i]]\). Only \(S\) is frequency-indexed; the other channels are sample-indexed. All controls share these transforms.',3,'missing mathematical definition')
section(r'The shared CNN produces',r'\subsection{Matched Convolution-Path Geometry}',r'''The shared CNN produces \(\mathbf H_0\in\mathbb R^{8192\times32}\) using stride-one kernels 7 and 5, padding 3 and 2, and 32 channels. Each convolution is followed by BN and a leaky rectified linear unit (ReLU).

Let \(\mathcal K_l\) be the linear convolution map at stage \(l\), \(\mathbf b_l\) its channel bias broadcast over positions, and \(\sigma\) GELU. The first three stages compute
\begin{align}
 \mathbf A_l&=\mathrm{BN}_l(\mathcal K_l(\mathbf H_{l-1})+\mathbf b_l),\\
 \mathbf H_l&=\sigma(\mathbf A_l),\qquad l=1,2,3.
 \label{eq:stem}
\end{align}
Their kernel, stride, and padding are 8, 4, and 2; widths are 48/64/64. The affine fourth stage uses kernel and stride 4, no padding, and 64 channels: \(\mathbf Z_{\mathrm H}=\mathbf H_4=\mathcal K_4(\mathbf H_3)+\mathbf b_4\in\mathbb R^{32\times64}\). Table~\ref{tab:arch} lists the dimensions and support.''',3)
replace('Let \\(N_l,C_l\\) denote length and channels after stage \\(l\\),',
        'Let \\(N_l\\) and \\(C_l\\) denote sequence length and channel count after stage \\(l\\), respectively,',3,'grammar correction')
replace('Figure~','Fig.~','3, 7','IEEE editorial convention')
replace('labeled by zero-based indices','labeled by zero-based indices with both endpoints included',5,'missing indexing definition')
section(r'For token \(j\), let',r'\subsection{Attention, Objective, and Inference}',r'''For token \(j=0,\ldots,31\), let \(\mathbf H_{0,g}[i]\in\mathbb R^4\) contain the four channels of group \(g=1,\ldots,8\) at position \(i\), with zero padding outside the window. Long-Patch computes group outputs \(\mathbf w_{j,g}\in\mathbb R^8\) and token columns \(\mathbf z_{\mathrm{LP},j}\in\mathbb R^{64}\):
\begin{align}
 \mathbf w_{j,g}&=\mathbf b_g+\sum_{d=0}^{339}V_{g,d}\mathbf H_{0,g}[256j-42+d],\\
 \mathbf z_{\mathrm{LP},j}&=P\operatorname{concat}_{g=1}^{8}(\mathbf w_{j,g})+\mathbf b_P.
\end{align}
Here, \(d\) indexes kernel taps, \(V_{g,d}\in\mathbb R^{8\times4}\), \(\mathbf b_g\in\mathbb R^8\) is the group bias, and \(P\in\mathbb R^{64\times64},\mathbf b_P\in\mathbb R^{64}\) are the pointwise projection and bias. Mixing groups allows an output rank of up to 64.

Let \(\operatorname{vec}\) stack positions in order, with channels contiguous, and define \(\mathbf u=\operatorname{vec}(\mathbf H_0)\in\mathbb R^{262144}\). Both outputs \(\mathbf Z_q\in\mathbb R^{32\times64}\) have vectors \(\mathbf z_q=\operatorname{vec}(\mathbf Z_q)\in\mathbb R^{2048}\), \(q\in\{\mathrm H,\mathrm{LP}\}\). Long-Patch is affine: \(\mathbf z_{\mathrm{LP}}(\mathbf u)=W_{\mathrm{LP}}\mathbf u+\mathbf b_{\mathrm{LP}}\). Let \(K_l\) represent \(\mathcal K_l\) on vectorized features, \(B_l\) be diagonal frozen-BN scales, and \(D_l=\operatorname{diag}(\sigma'(\operatorname{vec}(\mathbf A_l)))\), all evaluated at \(\mathbf u\). The Jacobian \(J_{\mathrm H}(\mathbf u)=\partial\mathbf z_{\mathrm H}/\partial\mathbf u\in\mathbb R^{2048\times262144}\) is
\begin{equation}
 J_{\mathrm H}(\mathbf u)=K_4D_3B_3K_3D_2B_2K_2D_1B_1K_1.
 \label{eq:jac}
\end{equation}
For perturbation \(\delta\mathbf u\), define \(\Delta\mathbf z_q=\mathbf z_q(\mathbf u+\delta\mathbf u)-\mathbf z_q(\mathbf u)\). Then
\begin{align}
 \Delta\mathbf z_{\mathrm H}&=J_{\mathrm H}(\mathbf u)\delta\mathbf u+o(\|\delta\mathbf u\|),\\
 \Delta\mathbf z_{\mathrm{LP}}&=W_{\mathrm{LP}}\delta\mathbf u.
\end{align}
The little-\(o\) term is higher order than \(\|\delta\mathbf u\|\). GELU makes \eqref{eq:jac} input-dependent; removing intermediate BN and GELU gives an affine factorized tokenizer. Section~\ref{sec:ablation} evaluates these effects.''',4)
section(r'An affine projection adds',r'\subsection{Parameter and Convolution Cost}',r'''Let \(\mathbf Z\in\mathbb R^{32\times64}\) be the tokenizer output. The input projection \(W_{\mathrm{in}}\in\mathbb R^{64\times64},\mathbf b_{\mathrm{in}}\in\mathbb R^{64}\) and learned positions \(\mathbf E\in\mathbb R^{32\times64}\) give \(\mathbf U_0=\operatorname{LN}_{\mathrm{in}}(\mathbf ZW_{\mathrm{in}}+\mathbf b_{\mathrm{in}}+\mathbf E)\). For block \(m\in\{1,2\}\) and head \(a\in\{1,\ldots,4\}\), \(\mathbf Q_{m,a}=\mathbf U_{m-1}W^Q_{m,a}+\mathbf b^Q_{m,a}\), with analogous \(\mathbf K_{m,a},\mathbf V_{m,a}\in\mathbb R^{32\times d_h}\) and head dimension \(d_h=64/4=16\). With \(W_{o,m}\in\mathbb R^{64\times64},\mathbf b_{o,m}\in\mathbb R^{64}\), set \(\mathbf O_m=\operatorname{concat}_{a=1}^4(\mathbf H_{m,a})W_{o,m}+\mathbf b_{o,m}\), where
\begin{align}
 \mathbf H_{m,a}&=\operatorname{softmax}_{\mathrm{row}}\!\left(\frac{\mathbf Q_{m,a}\mathbf K_{m,a}^\top}{\sqrt{d_h}}\right)\mathbf V_{m,a},\\
 \mathbf U_m&=\operatorname{LN}_m(\mathbf U_{m-1}+\mathbf O_m).
\end{align}
Input, block, and output LN operators have separate parameters; the two attention blocks also have independent projections. After \(\operatorname{LN}_{\mathrm{out}}\), averaging token rows gives a 64-dimensional embedding; a linear TX head produces \(f_\theta(\mathbf x)\). All tokenizer controls share this backend.

For training set \(\mathcal D_{\mathrm{tr}}\), the TX objective is
\begin{equation}
 \mathcal L(\theta)=-\frac{1}{|\mathcal D_{\mathrm{tr}}|}
 \sum_{(\mathbf x,y)\in\mathcal D_{\mathrm{tr}}}
 \log[\operatorname{softmax}(f_\theta(\mathbf x))]_y.
\end{equation}
Source validation selects \(\theta^*\); inference freezes normalization statistics and returns the maximum-logit class. Algorithm~\ref{alg:hstem} summarizes training and inference.''',5)
replace('Convolution MACs are \\(\\sum_lN_lk_lC_{l-1}C_l/g_l\\).',
        'Convolution MACs are \\(\\sum_lN_lk_lC_{l-1}C_l/g_l\\), summed over the shared CNN or tokenizer convolution layers, with \\(g_l\\) groups (one for dense convolution). These counts exclude attention and other nonconvolution operations.',5,'missing mathematical definition')
replace('with TXs 31--40 and complementary five-receiver source/held-out folds',
        'with TXs 31--40 mapped to class indices 0--9 by subtracting 31, and complementary five-receiver source/held-out folds',6,'missing mathematical definition','Frozen lib/xa/data.py: labels=(raw[rows]-31).astype(int64)')
replace('Each TX--RX cell contains 200 selected packets: 160 train and 40 validate on source receivers; all 200 evaluate held-out receivers.',
        'Each TX--RX cell has 200 selected packets. Source cells use 160 for training and 40 for validation; held-out cells use all 200 for evaluation.',6,'grammar correction')
replace('Minimum clean source-receiver TX cross-entropy selects checkpoints with equal receiver weights.',
        'Checkpoints minimize TX cross-entropy on clean source-validation packets, with equal RX weights.',6,'grammar correction')
replace(r'\textit{Spec+Siamese} combines',r'\textit{Spec+Siamese}, our shorthand for the Ma configuration, combines',6,'missing terminology definition')
replace('our balanced all-client adaptation uses CIS inputs',
        'all five source clients participate in every round using CIS inputs',6,'missing experimental definition')
replace('We average three seeds per receiver and then weight the ten receivers equally. Worst-receiver accuracy is the minimum receiver mean; accuracy standard deviation (SD) is the sample SD of the six training-run means. Paired effects first average seed differences per receiver. Conditional 95\\% intervals use 10,000 receiver-bootstrap draws and percentile endpoints. The intervals characterize the observed receiver cohort and training runs.',
        r'For each RX and seed, macro-F1 averages ten class F1 scores, \(2\mathrm{TP}_k/(2\mathrm{TP}_k+\mathrm{FP}_k+\mathrm{FN}_k)\), with zero assigned when the denominator is zero. Accuracy and macro-F1 first average three seeds per RX, then weight ten RXs equally. Worst-RX accuracy is the minimum RX mean; standard deviation (SD) is the sample SD of six run means. Conditional 95\% receiver-bootstrap CIs use 10,000 resamples of seed-averaged paired RX differences and percentile endpoints, conditional on these receivers and training runs.',6,'missing experimental definition','Frozen inference.py:19-23 and summarize.py; receiver resampling, not independent-seed uncertainty')
replace('with a conditional 95\\% interval of','with a 95\\% receiver-bootstrap CI of',7,'statistical terminology')
replace('Under Strict-IB, Shen-CE reaches 94.702\\%, leaving a paired 2.632\\,pp gap to HStem with interval',
        'Under Strict-IB, Shen-CE reaches 94.702\\%; HStem outperforms it by 2.632\\,pp with a 95\\% CI of',7,'grammar correction')
replace('Strict-IB changes spectral access while retaining each model\'s representation and objective; the matched-tokenizer comparison',
        'Table~\\ref{tab:paired} summarizes the paired differences and CIs. Strict-IB controls spectral access; the matched-tokenizer comparison',7,'missing cross-reference')
replace('Dashes denote unevaluated configurations.',
        'FAN, IB-RFF, ASKNet, and Gul are common-budget adaptations. Both HStem entries reuse the same frozen predictions. Dashes denote unevaluated configurations.',8,'missing experimental definition','Frozen S24 budget_update/summarize.py selects native H0 rows for both views')
replace('including all negative differences. Receivers are discrete categories; the dashed line separates folds.',
        'with the dashed line separating the two receiver folds.',8,'optional style improvement')
replace('TX~35 accuracy improves','The identification accuracy for TX~35 improves',7,'grammar correction')
section('With 133,690 parameters,',r'\begin{table*}[!t]\centering',r'''HStem has 133,690 parameters, 99.04\% fewer than Spec+Siamese's 13,935,882 [Fig.~\ref{fig:efficiency}(a)]. On the shared NVIDIA GeForce RTX 4060 Laptop GPU, it achieves 1.96 times the throughput at a batch size of 128: 8,451 versus 4,320 packets/s; Shen-DANN reaches 5,590 [Fig.~\ref{fig:efficiency}(b)]. Throughput is \(128{,}000/t_{128}\), with median batch latency \(t_{128}\) in milliseconds. Single-packet inference has a different latency profile: HStem's 1.865\,ms median exceeds Spec+Siamese's 1.164\,ms and Shen-DANN's 1.086\,ms. Table~\ref{tab:costs} reports all latency and memory measurements. The boundary is GPU-resident IQ to TX logits, excluding packet detection, host transfers, and queueing.''',7,'redundancy and comparison wording')
replace('Latency is p50/p95; throughput uses B128 p50; MiB denotes peak live CUDA allocation.',
        'B1/B128 denote batch sizes 1/128; p50/p95 are latency percentiles. Throughput uses B128 p50. Peak allocated GPU memory is in mebibytes (MiB, $2^{20}$ bytes).',9,'missing terminology definition')
replace('with conditional 95\\% interval','with a 95\\% receiver-bootstrap CI',9,'statistical terminology')
replace('conditional 95\\% receiver intervals','95\\% receiver-bootstrap CIs',8,'statistical terminology')
replace('with conditional interval','with a 95\\% CI',10,'statistical terminology')
replace('Removing both BN and GELU still exceeds Long-Patch',
        'The affine HStem variant without intermediate BN or GELU still outperforms Long-Patch',10,'grammar correction')
replace('For normalized \\(z_{yri}\\) with TX \\(y\\), RX \\(r\\), and packet \\(i\\), let \\(\\mu,\\mu_y,\\mu_{yr}\\) denote global, TX, and TX-by-RX centroids. For \\(T=10\\), \\(R=5\\), and \\(n=40\\), the balanced decomposition is',
        r'Let \(\mathbf z_{yri}\in\mathbb R^{64}\) be a unit-normalized feature, with \(T=10\) TXs, \(R=5\) source RXs, and \(n=40\) packets per TX--RX cell. Define centroids \(\boldsymbol\mu_{yr}=n^{-1}\sum_{i=1}^n\mathbf z_{yri}\), \(\boldsymbol\mu_y=R^{-1}\sum_{r=1}^R\boldsymbol\mu_{yr}\), and \(\boldsymbol\mu=T^{-1}\sum_{y=1}^T\boldsymbol\mu_y\). Between-TX scatter, conditional RX-centroid scatter, and within-cell scatter are',10,'missing mathematical definition')
replace(r'\|\mu_y-\mu\|',r'\|\boldsymbol\mu_y-\boldsymbol\mu\|',10,'mathematical typography')
replace(r'\|\mu_{yr}-\mu_y\|',r'\|\boldsymbol\mu_{yr}-\boldsymbol\mu_y\|',10,'mathematical typography')
replace(r'\|z_{yri}-\mu_{yr}\|',r'\|\mathbf z_{yri}-\boldsymbol\mu_{yr}\|',10,'mathematical typography')
replace('pre-MHA features','features before attention',10,'terminology consistency')
replace('The improved joint separation therefore emerges after tokenization and attention have acted together',
        'The separation advantage becomes evident in the final representation after attention',10,'optional style improvement')
replace('The quantitative ratios use the original normalized embeddings.',
        'PC1/PC2 denote the first/second principal components; ratios use the original normalized embeddings.',12,'missing terminology definition')
section('WiSig ManyRx provides',r'\begin{table}[!t]\centering',r'''The ManyRx multi-receiver subset of WiSig provides 256-sample orthogonal frequency-division multiplexing (OFDM) preamble windows at \(f_s=25\) MHz \cite{hanna2022wisig,raychaudhuri2005orbit}. Both models produce 32 tokens of width 64 and support 32, with 82,426/82,364 parameters for HStem/Long-Patch. Views V0/V1 are distinct RX splits, both using Days 1 and 2: each trains on 12 RXs and evaluates on six, with 11,468/11,500 evaluation packets. The held-out groups are disjoint; seeds are 0 and 1. Exact RX IDs are in the supplement.

Offsets \(\nu=\pm10\) kHz multiply inputs by \(e^{\mathrm j2\pi\nu n/f_s}\). For a shift of \(+9\), we zero samples 247--255, then shift the remaining 247 samples right by nine positions; for \(-9\), we zero samples 0--8, then shift left. Each shifted input is compared with its unshifted, identically masked input, preserving observed samples and padding. Without artificial perturbations, HStem and Long-Patch achieve 84.46\% and 83.60\%, respectively; the 0.86\,pp difference has a 95\% CI of \([-0.22,1.91]\) pp. HStem reduces losses by 5.05\,pp under frequency offsets and 3.51\,pp under timing shifts (Table~\ref{tab:wisig}).''',11,'missing experimental definition')
replace('The ten receivers have prior research history; prospective generalization requires independent acquisition across receiver hardware.',
        'The ten evaluation receivers come from a previously studied corpus; prospective generalization requires independent acquisitions.',12,'optional style improvement')
replace('respectively, motivating explicit synchronization characterization.',
        'respectively. These results highlight the importance of packet alignment.',12,'optional style improvement')
replace('it reduces parameters by 99.04\\% and increases batch-128 throughput by 1.96 times.',
        'it reduces the parameter count by 99.04\\% and achieves 1.96 times the throughput at a batch size of 128.',12,'semantic correction')
replace('the \\href{https://github.com/hanCChan/crossatten/tree/writing/tifs-hstem-submission}{research repository}',
        r'\url{https://github.com/hanCChan/crossatten}, branch \texttt{writing/tifs-hstem-submission}',12,'visible availability URL')

# Apply consistent interval terminology and remove only terminal table-caption dots.
for old,new in [('conditional 95\\% receiver interval','95\\% receiver-bootstrap CI'),('conditional 95\\% interval','95\\% receiver-bootstrap CI')]:
    if old in source:replace(old,new,'multiple','statistical terminology')
for stem in ('main','supplement'):
    s=source if stem=='main' else (OUT/'before/supplement.tex').read_text(encoding='utf-8')
    chunks=re.split(r'(\\begin\{table\*?\}.*?\\end\{table\*?\})',s,flags=re.S)
    for i in range(1,len(chunks),2):
        chunks[i]=re.sub(r'(\\caption\{)(.*?)(\}\s*\\label)',lambda m:m[1]+m[2].rstrip('.')+m[3],chunks[i],flags=re.S)
    s=''.join(chunks)
    (HERE/(stem+'.tex')).write_text(s,encoding='utf-8',newline='\n')

algorithm=(OUT/'before/algorithm_hstem.tex').read_text(encoding='utf-8')
algorithm=algorithm.replace(r'IQ \(x\)',r'IQ \(\mathbf x\)').replace(r'\Logits{$x;',r'\Logits{$\mathbf x;')
# The source command spelling is checked independently after compilation.
algorithm=algorithm.replace('($x;',r'($\mathbf x;').replace('($x$',r'($\mathbf x$')
(HERE/'algorithm_hstem.tex').write_text(algorithm,encoding='utf-8',newline='\n')
with (OUT/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(changes[0]),lineterminator='\n');w.writeheader();w.writerows(changes)
print(f'Applied {len(changes)} recorded revisions; no evidence inputs modified.')
