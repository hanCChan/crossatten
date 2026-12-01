"""One-off, baseline-backed editorial revision; all measurements stay frozen."""
import csv,json,re
from build_tables import HERE
OUT=HERE/'output/editorial_audit'
text=(OUT/'before/main.tex').read_text(encoding='utf-8')
changes=[]
def replace(old,new,kind='style'):
    global text
    assert old in text,old[:90]
    text=text.replace(old,new,1);changes.append(dict(kind=kind,before=old,after=new))
def paragraph(prefix,new,kind='style'):
    match=re.search(r'(?m)^'+re.escape(prefix)+r'.*?(?=\n\s*\n)',text,re.S)
    assert match,prefix
    replace(match[0],new,kind)

replace(r'\documentclass[journal]{IEEEtran}',r'\documentclass[10pt,journal,letterpaper]{IEEEtran}'+'\n'+r'\usepackage[letterpaper,margin=1in]{geometry}','format')
text=re.sub(r'% Keep the expanded architecture.*?\n\\setlength\{\\floatsep\}\{[^\n]+\}\n','',text,flags=re.S)
replace('pdfauthor={Anonymous working draft}','pdfauthor={}','metadata')
replace(r'\InputIfFileExists{author_metadata.tex}{}{\author{Anonymous working draft}}',
        r'\InputIfFileExists{author_metadata.tex}{}{\author{}}','metadata')
abstract=r'''Radio-frequency fingerprint identification supports physical-layer device identification, but heterogeneous receiver hardware can degrade reliability across gateways. We propose HStem, a hierarchical radio-frequency tokenizer that progressively aggregates overlapping feature neighborhoods into compact, discriminative tokens before global attention. A controlled comparison matches the input representation, nominal convolutional support, token geometry, and attention architecture. HStem improves accuracy by 2.835 percentage points over a direct long-patch tokenizer, with gains in all six paired training runs. Under a common LoRa evaluation protocol, HStem achieves 97.333\% mean accuracy and 93.683\% worst-receiver accuracy with 133,690 parameters. Relative to the strongest evaluated external configuration, a spectral Siamese baseline, it reduces the parameter count by 99.04\% and achieves 1.96 times the batch-128 inference throughput. Architectural ablations characterize the interaction between hierarchical convolution, normalization, and nonlinearity. Layerwise feature analysis shows improved final transmitter discrimination, while intermediate representations retain receiver-dependent structure. Experiments on wireless local-area network signals further show smaller accuracy losses under controlled frequency-offset and timing perturbations. These results identify hierarchical token construction as an effective architectural choice for parameter-efficient cross-receiver fingerprint identification.'''
match=re.search(r'\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}',text,re.S)
replace(match[1],abstract,'abstract')
intro=r'''\section{Introduction}
\IEEEPARstart{R}{adio}-frequency (RF) fingerprint identification (RFFI) recognizes transmitters (TXs) through hardware-dependent signal signatures, supporting physical-layer identification in low-power wireless networks \cite{zhang2025survey}. Reliable operation across heterogeneous receivers (RXs) is challenging: oscillators, filtering, gain, and propagation alter the observations associated with the same device. LoRa gateways therefore need representations that preserve transmitter information across receiver hardware under limited training-packet budgets.

Existing approaches improve signal representations or learning objectives. Channel-independent spectrograms (CIS) exploit repeated preamble structure \cite{shen2022scalable}. Cross-entropy (CE) classification and domain-adversarial neural network (DANN) training provide receiver-robust feature learning \cite{shen2024receiver,ganin2016domain}, while contrastive objectives pair signals across receivers and channel conditions \cite{ma2025robust}. A complementary architectural question is how local RF features should be assembled before global attention.

We propose a hierarchical RF tokenizer, termed HStem. A shared convolutional neural network (CNN) first produces an \(8192\times32\) feature array. Four strided stages then generate \(32\times64\) tokens: the first three combine one-dimensional convolution, batch normalization (BN), and a Gaussian error linear unit (GELU), and the final stage is affine. Two multi-head attention (MHA) blocks integrate the resulting tokens. Intermediate nonlinear processing allows local responses to interact before successive spatial decimation.

We compare this hierarchy with a direct Long-Patch projection at matched input views, nominal convolutional support, token geometry, and attention architecture. Kernel, normalization, and nonlinearity controls explain the observed differences, while external baselines establish the accuracy--parameter trade-off under a common packet protocol. The main contributions are as follows.
\begin{enumerate}
\item We introduce HStem, a lightweight hierarchical RF tokenizer that progressively aggregates overlapping neighborhoods into 32 tokens. We characterize its nominal support, input-dependent local response, parameter count, and multiply--accumulate (MAC) count.
\item We establish a matched tokenizer comparison in which HStem improves accuracy by 2.835 percentage points (pp), with a conditional 95\% receiver interval of \([2.253,3.530]\) pp and gains in all six paired training runs. Ablations and feature analysis characterize kernel parameterization, BN--GELU interaction, and hierarchical feature construction.
\item Under the common LoRa protocol, HStem achieves 97.333\% accuracy and 97.325\% macro-F1 with 133,690 parameters. Relative to the strongest evaluated external configuration, it reduces parameters by 99.04\% and improves batch-128 throughput by 1.96 times. Cross-waveform experiments further demonstrate robustness to controlled frequency-offset and timing perturbations.
\end{enumerate}

'''
start=text.index(r'\section{Introduction}');end=text.index(r'\begin{figure}[!t]',start)
replace(text[start:end],intro,'introduction')
related=r'''\section{Related Work}
\subsection{Receiver-Robust RF Fingerprint Identification}
Shen et al.\ combine CIS with metric learning \cite{shen2022scalable}, and study gradient reversal for receiver-agnostic learning \cite{shen2024receiver,ganin2016domain}. Ma et al.\ use time--frequency representations, augmentation, and contrastive pairing \cite{chen2020simclr,ma2025wcnc,ma2025robust}. Other approaches address transmitter-conditioned generation \cite{wang2026triad}, incomplete TX--RX coverage \cite{zhang2026rifle}, federated learning and feature alignment \cite{shen2024federated,wang2026fedalign,gul2026federated}, or information-bottleneck regularization \cite{wang2026ib}. Section~V compares seven external configurations on identical packet selections and distinguishes their original training assumptions.

\subsection{RF Representations and Attention}
In-phase and quadrature (IQ), amplitude/phase, and spectral representations expose complementary signal structure \cite{shen2022scalable,ma2025robust}. DeepCRF uses channel-state information with model-inspired augmentation for Wi-Fi identification \cite{kong2025deepcrf}; ASKNet models adaptive spectral dynamics \cite{liu2026ask}. Attention-based methods handle variable-length LoRa \cite{shen2023length}, Gaussian frequency-shift keying (GFSK) \cite{herrera2026transformer}, and segmented or multiscale Wi-Fi observations \cite{hui2025cross,yang2026sinformer}. HStem retains ordinary scaled dot-product attention \cite{vaswani2017attention} and changes the preceding local token construction.

\subsection{Hierarchical Tokenization}
The convolutional vision transformer (CvT) introduces convolutional embeddings and projections \cite{wu2021cvt}; the pyramid vision transformer (PVT) reduces spatial resolution \cite{wang2021pvt}, and Swin combines hierarchy with shifted windows \cite{liu2021swin}. Early convolutional stems improve vision-transformer optimization \cite{xiao2021early}, while Tokens-to-Token ViT progressively aggregates neighboring image tokens \cite{yuan2021t2t}. Hierarchical convolution and progressive token aggregation are thus established architectural ideas. Our contribution is their RF-specific construction and controlled cross-receiver study at matched input representation, nominal support, output geometry, and attention backend. BN, GELU, and layer normalization (LN) govern intermediate transformations \cite{ioffe2015batch,hendrycks2016gelu,ba2016layer}; phase sensitivity in strided networks motivates controlled timing tests \cite{zhang2019shift}.

'''
start=text.index(r'\section{Related Work}');end=text.index(r'\section{System Model',start)
replace(text[start:end],related,'related_work')
replace('A LoRa symbol occupies a chirp interval','LoRa uses chirp spread spectrum (CSS). A symbol occupies a chirp interval','acronym')
replace(r'The aligned \(N=8192\) sample observation spans eight such intervals.',r'The aligned observation contains \(N=8192\) samples and spans eight chirp intervals.','grammar')
replace(r'\arg\max_{j\in\mathcal Y}',r'\operatorname*{arg\,max}_{j\in\mathcal Y}','math')
paragraph('The companion signal-path study',r'''The companion signal-path study \cite{oobcompanion} provides the fixed in-band reconstruction, five-view representation, two-layer front end, and \(32\times64\) interface. We build on this common input pathway to study hierarchical token construction. Four channels use sample indices and one uses frequency-bin indices; their shared ordering defines the feature grid.''','scope')
replace('RMS normalization precedes the in-band projection.','Root-mean-square (RMS) normalization precedes fixed in-band reconstruction (TrueIB).','acronym')
replace('where \\(f_k\\) is the signed DFT-bin frequency.'.replace('\\\\','\\'),r'where \(f_k\) is the signed discrete Fourier transform (DFT) bin frequency. The DFT and its inverse are computed using the fast Fourier transform (FFT) and inverse FFT (IFFT).','acronym')
replace('The term TrueIB refers to this fixed projection followed by feature computation on the reconstructed IQ.','Feature computation follows reconstruction at the original sampling rate.','style')
replace('A BN and a LeakyReLU follow each convolution.','Each convolution is followed by BN and a leaky rectified linear unit (ReLU).','grammar')
replace(r'Let \(K_l\) be the linear part of the stage-\(l\) convolution, \(b_l\) its bias, and \(\sigma\) the GELU.',r'Let \(K_l\) denote the linear part of the stage-\(l\) convolution, \(b_l\) denote its bias, and \(\sigma\) denote the GELU activation.','grammar')
replace(r'J_l&=s_lJ_{l-1},\qquad R_l=R_{l-1}+(k_l-1)J_{l-1},\\',r'J_l&=s_lJ_{l-1},\qquad R_l=R_{l-1}+(k_l-1)J_{l-1},\label{eq:jump-support}\\','equation_reference')
replace(r'\label{eq:support}',r'\label{eq:center}','equation_reference')
replace(r'the support increment in \eqref{eq:support}',r'the support increment in \eqref{eq:jump-support}','equation_reference')
replace(r'Equation~\eqref{eq:support} gives',r'Equations~\eqref{eq:jump-support} and \eqref{eq:center} give','equation_reference')
replace('Positions outside the five-view array feature in the nominal calculation and correspond to boundary padding.','Out-of-range indices correspond to zero padding.','grammar')
replace('This identifies a functional difference, without implying reduced perturbation norms or receiver invariance.','The input-dependent Jacobian allows the hierarchy to transform local perturbations according to intermediate activation responses.','scientific_style')
paragraph('The input projection maps',r'''An affine projection maps each token to 64 channels, adds a learned \(32\times64\) position table, and applies LN: \(U_0=\operatorname{LN}(Z W_{\rm in}+b_{\rm in}+E)\). For block \(m\in\{1,2\}\) and head \(a\in\{1,\ldots,4\}\), define \(Q_{m,a}=U_{m-1}W^Q_{m,a}+b^Q_{m,a}\), with analogous independent projections for \(K_{m,a}\) and \(V_{m,a}\). All three have shape \(32\times16\), and
\begin{align}
 H_{m,a}&=\operatorname{softmax}_{\rm row}(Q_{m,a}K_{m,a}^\top/\sqrt{16})V_{m,a},\\
 U_m&=\operatorname{LN}\!\left(U_{m-1}+
        \operatorname{concat}_{a=1}^{4}(H_{m,a})W_{o,m}+b_{o,m}\right).
\end{align}
All projections and LN parameters are independent across blocks. Final LN and mean pooling produce a 64-dimensional embedding, followed by a ten-class linear TX head. All tokenizer controls share this attention architecture.''','math')
paragraph('For each architecture, three seeds',r'''Three seeds per fold give six training runs per architecture. Paired tokenizers share the front-end/backend initialization, data permutations, and additive white Gaussian noise (AWGN) draws. The selected checkpoint minimizes clean source-receiver mean TX cross-entropy, with equal receiver weights. Augmentation uses signal-to-noise ratios (SNRs) from 0 to 50 dB. Native pipeline timing uses 32-bit floating-point (FP32) network arithmetic, with automatic mixed precision (AMP) and TensorFloat-32 (TF32) disabled. Table~\ref{tab:train} lists the settings; source selection and evaluation remain separate.''','protocol')
start=text.index(r'\subsection{Native and Strict-IB Baseline Evaluations}');end=text.index(r'\subsection{Receiver-Level Aggregation',start)
baselines=r'''\subsection{Comparison Methods and Evaluation Protocols}
We evaluate seven external baseline configurations. \textit{Native} retains each method's preprocessing on identical IQ packets. The controlled in-band evaluation, \textit{Strict-IB}, applies a common in-band restriction before each external front end. Here IB denotes in-band, whereas IB-RFF below uses the information-bottleneck principle. HStem performs its in-band reconstruction internally in both evaluations.

\textit{Shen-CE} uses CIS and a residual classification encoder; \textit{Shen-DANN} adds a source-receiver classifier with gradient reversal to the same encoder \cite{shen2024receiver}. \textit{Spec+Siamese} combines spectral features with same-TX, cross-receiver pairing and normalized temperature-scaled cross-entropy (NT-Xent); we evaluate the from-scratch configuration \cite{ma2025robust}. The \textit{frequency-aware network (FAN)} learns adaptive filtering and convolutional features, while \textit{IB-RFF} fine-tunes the matching FAN with information-bottleneck regularization \cite{wang2026ib}. Both use the released backbone adapted to 8,192-sample LoRa inputs. \textit{ASKNet}, the adaptive spectral Koopman network, learns spectral transformation modes from complex input signals \cite{liu2026ask}. \textit{Gul Federated} learns across source-receiver clients using federated weight averaging; our balanced all-client adaptation uses CIS inputs \cite{gul2026federated}.

All configurations use P-H5\(\times\)160 packet selections and source-only model selection. The supplement specifies method-dependent optimizers, training resources, and original-protocol results. Shen-CE/DANN share a backbone, and IB-RFF builds on FAN; these are seven comparison configurations. The original ASKNet protocol result is reported separately from its common-protocol adaptation.

'''
replace(text[start:end],baselines,'baselines')
paragraph('We average three seeds per RX',r'''We average three seeds per receiver and then weight the ten receivers equally. Worst-receiver accuracy is the minimum receiver mean; accuracy standard deviation (SD) is the sample SD of the six training-run means. Paired effects first average seed differences per receiver. Conditional 95\% intervals use 10,000 receiver-bootstrap draws and percentile endpoints. The intervals characterize the observed receiver cohort and training runs.''','statistics')
paragraph('Table~\\ref{tab:external} tests',r'''Table~\ref{tab:external} compares HStem with all seven external configurations. HStem achieves the highest mean Native accuracy and macro-F1, 97.333\% and 97.325\%, and the highest worst-receiver accuracy, 93.683\%. Spec+Siamese is the strongest external configuration at 95.890\% accuracy and 95.690\% macro-F1. The paired accuracy difference is 1.443\,pp, with a conditional 95\% interval of \([-0.565,3.353]\) pp.''','results')
paragraph('Shen-DANN reaches',r'''Shen-DANN reaches 94.208\% Native accuracy, compared with 93.535\% for Shen-CE. FAN, IB-RFF, ASKNet, and Gul Federated reach 72.555\%, 73.533\%, 65.092\%, and 42.725\%, respectively. Under Strict-IB, Shen-CE reaches 94.702\%, leaving a paired 2.632\,pp gap to HStem with interval \([0.287,6.942]\) pp. Strict-IB changes spectral access while retaining each model's representation and objective; the matched-tokenizer comparison in Section~\ref{sec:ablation} isolates local token construction.''','results')
replace('Primary LoRa comparisons on P-H5','All LoRa comparison configurations on P-H5','table')
replace(r'Spec+Siamese is available in Native.',r'Native retains method-specific preprocessing; Strict-IB applies the common in-band restriction. Dashes denote unevaluated configurations.','table')
replace('the designated common-protocol baseline session','the common-protocol external comparisons','style')
paragraph('Figure~\\ref{fig:receivers} reports',r'''Figure~\ref{fig:receivers} shows the Native means for all ten receivers. HStem improves accuracy across all seven RTL receivers, with a maximum gain of 6.02\,pp on RTL-2 (97.533\% versus 91.517\%). Spec+Siamese leads on B200-mini-1, Pluto-1, and B210-1 by 2.45, 4.48, and 1.02\,pp. Pluto-1 is HStem's weakest receiver at 93.683\%, compared with 98.167\% for Spec+Siamese.''','results')
paragraph('The Strict-IB comparison also',r'''Receiver-level analysis also explains the Strict-IB contrast. On Pluto-1, Shen-CE achieves 72.150\% versus 93.683\% for HStem, contributing substantially to the receiver-equal difference. Further receiver and transmitter results are provided in the supplement.''','results')
replace('Frozen Native TX confusion','Native transmitter confusion','style')
replace('These are repeated predictions of the registered packets, not 60,000 independent acquisitions.','The seeds reuse the selected packets, so these events are not independent physical acquisitions.','statistics')
paragraph('Figure~\\ref{fig:confusion} recovers',r'''Figure~\ref{fig:confusion} compares transmitter confusion patterns. HStem makes 1,600 errors, versus 2,466 for Spec+Siamese and 3,475 for Shen-DANN. Relative to Spec+Siamese, this is a 35.1\% reduction. TX~35 accuracy improves from 88.3\% to 96.2\%, TX~32 from 93.6\% to 95.1\%, and TX~37 from 94.0\% to 98.6\%. Spec+Siamese retains higher accuracy on TX~38 (98.5\% versus 97.0\%). The largest reductions occur in confusions from TX~35 to TX~32 and from TX~37 to TX~38.''','results')
paragraph('Figure~\\ref{fig:efficiency}(a) places',r'''With 133,690 parameters, HStem reduces the parameter count by 99.04\% relative to Spec+Siamese's 13,935,882 [Fig.~\ref{fig:efficiency}(a)]. On the same NVIDIA GeForce RTX 4060 Laptop graphics processing unit (GPU), batch-128 throughput increases from 4,320 to 8,451 packets/s, a factor of 1.96. Table~\ref{tab:costs} also reports single-packet latency and peak memory. Measurements cover GPU-resident IQ-to-logits inference and exclude packet detection, host transfers, and queueing.''','results')
paragraph('Table~\\ref{tab:costs} shows',r'''Peak batch-128 memory is 356.6\,MiB for HStem, 382.9\,MiB for Spec+Siamese, and 328.5\,MiB for Shen-DANN. Thus HStem combines compact parameter storage with high measured batched throughput; the matched tokenizer convolution counts are reported separately in Section~IV.''','results')
paragraph('We first test how much',r'''The paired tokenizer evaluation compares HStem with Long-Patch at the same nominal support and output interface. HStem achieves 97.335\%, compared with 94.500\% for Long-Patch (Table~\ref{tab:long}), a gain of 2.835\,pp with conditional 95\% interval \([2.253,3.530]\) pp. All six paired training runs and all ten seed-averaged receiver differences favor HStem. Individual run gains range from 1.640 to 5.310\,pp, with fold means of 2.897 and 2.773\,pp (Fig.~\ref{fig:pairs}).''','results')
paragraph('Patch-Lite is an additional',r'''Patch-Lite provides a parameter control with 134,266 parameters and a shorter nominal support of 266 positions. It achieves 94.648\%, 2.687\,pp below HStem. Long-Patch differs from Patch-Lite by \(-0.148\)\,pp, with interval \([-0.765,0.312]\) pp. The improvement from hierarchical construction therefore exceeds the effect of simply replacing the shorter projection with a wider affine projection.''','results')
paragraph('Two controls based on Patch-Lite',r'''Two Patch-Lite controls distinguish fixed-support reparameterization from kernel expansion. Let \(L_{a\to b}\) linearly interpolate taps from length \(a\) to \(b\), with half-pixel centers. The expanded interpolated kernel uses \(w_{\rm exp}=\sqrt{256/340}\,L_{256\to340}w\), stride 256, and padding 42. The round-trip kernel uses \(w_{\rm rt}=\sqrt{256/340}\,L_{340\to256}L_{256\to340}w\) at the original support. Both retain the learned \(w\in\mathbb R^{256}\) and Patch-Lite's parameter count. The full-rank round-trip map spans the original linear kernel space while changing optimization through its parameterization.''','terminology')
paragraph('At fixed support, S1',r'''The round-trip kernel improves accuracy over Patch-Lite by 0.878\,pp; the expanded kernel further improves over the round-trip kernel by 0.818\,pp [Fig.~\ref{fig:ablations}(a)]. Kernel parameterization thus affects learning within the same effective linear space. Combined with the Long-Patch comparison, these controls characterize optimization and local aggregation alongside the hierarchical construction.''','results')
replace('The factorial and affine-replacement contrasts share components and are interpreted without summing them as independent effects.','These complementary controls characterize normalization, nonlinearity, and convolutional factorization.','scientific_style')
replace('Three registered layer taps','Three feature stages','style')
replace('the fixed first cohort (fold 0, seed 201)','fold 0, seed 201','style')
replace('All six fold--seed fits','All six paired training runs','style')
replace('two kernel controls and two normalization controls','two kernel and two normalization controls','style')
replace('Per-packet L2 normalization','Per-packet \\(\\ell_2\\) normalization'.replace('\\\\','\\'),'math')
paragraph('HStem raises mean final',r'''HStem increases final \(J_w\) from 4.270 to 5.449, with positive paired changes in every training run. Final \(J_c\) increases from 27.585 to 35.577 and favors HStem in five runs. Intermediate features show a different ordering: tokenizer-output conditional receiver scatter is 0.003004 for HStem versus 0.000185 for Patch-Lite, and pre-attention \(J_c\) is 33.983 versus 41.241. The improved joint separation therefore emerges after tokenization and attention have acted together (Fig.~\ref{fig:geometry}). Principal component analysis (PCA) visualizes the final packet features; the quantitative ratios use the original normalized embeddings.''','results')
replace(r'\section{Cross-Waveform Evaluation}',r'\section{Cross-Waveform Robustness Evaluation}','section')
replace('WiSig ManyRx OFDM preamble windows','WiSig ManyRx orthogonal frequency-division multiplexing (OFDM) preamble windows','acronym')
replace('under the frequency stress','under the frequency-offset perturbation','terminology')
replace('under the time-shift stress','under the timing perturbation','terminology')
start=text.index(r'\section{Discussion and Conclusion}');end=text.index(r'\bibliographystyle',start)
ending=r'''\section{Discussion}
The LoRa evaluation uses aligned windows and closed-set identification of enrolled devices. The ten receivers have prior research history; prospective generalization requires independent acquisition across receiver hardware. Four-sample circular shifts reduce clean source accuracy from 98.175\% to 21.858\% or 17.775\%, motivating explicit synchronization characterization. Unknown-transmitter rejection and adversarial operating conditions require separate evaluation.

The inherited representation and front end are shared with the companion signal-path study \cite{oobcompanion}. The present work studies local token construction, matched-support comparisons, operator interactions, and representation geometry; the companion work investigates receiver-sensitive out-of-band dependencies on separate evaluation receivers.

\section{Conclusion}
This paper presented HStem, a hierarchical RF tokenizer for parameter-efficient cross-receiver LoRa fingerprint identification. Progressive local aggregation improves accuracy by 2.835\,pp over a direct tokenizer with matched nominal support, output geometry, and attention architecture. Under the common LoRa protocol, HStem achieves 97.333\% mean accuracy and 93.683\% worst-receiver accuracy with 133,690 parameters. Relative to the strongest evaluated external configuration, it reduces parameters by 99.04\% and increases batch-128 throughput by 1.96 times. Ablations and feature analysis characterize the roles of kernel parameterization, normalization, nonlinearity, and hierarchical processing. Cross-waveform experiments further show improved robustness to controlled frequency-offset and timing perturbations. These findings support hierarchical RF tokenization as an effective design for efficient device identification across heterogeneous receivers.

\section*{Data and Code Availability}
The \href{https://github.com/hanCChan/crossatten/tree/writing/tifs-hstem-submission}{research repository} provides source code, configurations, and aggregate results. The supplement details dataset selection, adaptations, and reproduction checks. The public LoRa and WiSig datasets are described in \cite{shen2024receiver,hanna2022wisig}; waveform archives and full prediction files are maintained separately.

'''
replace(text[start:end],ending,'conclusion')
# Terminology in ordinary prose; reference titles are in a separate file.
text=text.replace('front-end','front end').replace('WiFi','Wi-Fi')
text=text.replace('held-RX','held-out receiver').replace('held receivers','held-out receivers').replace('fold--seed fits','fold--seed training runs')
(HERE/'main.tex').write_text(text,encoding='utf-8',newline='\n')
with (OUT/'editorial_changes.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=['kind','before','after'],lineterminator='\n');writer.writeheader();writer.writerows(changes)
(OUT/'abstract_words.json').write_text(json.dumps(dict(words=len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",re.sub(r'\\%','%',abstract)))),indent=2),encoding='utf-8')
print(f'Applied {len(changes)} recorded editorial changes; frozen results untouched.')
