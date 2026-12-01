"""Retain supplemental findings while moving terse implementation logs out of prose."""
import re
from build_tables import HERE
p=HERE/'supplement.tex';text=p.read_text(encoding='utf-8')
def paragraph(prefix,new):
    global text
    m=re.search(r'(?m)^'+re.escape(prefix)+r'.*?(?=\n\s*\n)',text,re.S);assert m,prefix
    text=text[:m.start()]+new+text[m.end():]
paragraph(r'\textit{Shen CE and DANN.}',r'''\textit{Shen-CE and Shen-DANN.} Both use a $52\times126$ channel-independent spectrogram (CIS) and the same residual encoder/TX head \cite{shen2024receiver}. A TensorFlow-to-PyTorch implementation passed 103 forward/gradient parity checks. Training uses batch 64, stochastic gradient descent (SGD) at $10^{-3}$ with momentum .9, and a 500-epoch cap with source-validation stopping. DANN adds a gradient-reversed RX classifier. DANN minus CE is $+0.673$ pp Native, interval $[0.208,1.233]$, and $-0.070$ pp Strict-IB, interval $[-0.247,0.152]$.''')
paragraph(r'\textit{Ma Spec+Siamese.}',r'''\textit{Spec+Siamese.} The from-scratch configuration uses nine convolutions, pooling, 512-/256-unit layers, and a TX head \cite{ma2025robust}. Batches contain 32 same-TX, different-source-RX pairs (64 views). Cross-entropy and normalized temperature-scaled cross-entropy (NT-Xent), temperature .05, train the model. A 128-sample rectangular short-time Fourier transform (STFT), hop 64, gives a centered $52\times127$ spectral input. Independent augmentation uses 5--300 ns channel delays, 0--5 Hz Doppler, and 10--40 dB signal-to-noise ratios (SNRs).''')
paragraph('Adam starts at',r'''Adam starts at $3\times10^{-4}$, halves after ten stalled validation epochs, and stops after 30 unimproved epochs or 160 total epochs. Training uses bfloat16 (BF16) autocast; validation and inference use 32-bit floating-point (FP32). Source accuracy is 99.05--99.45\%; one run stops at epoch 156 and five reach 160, totaling 239,000 updates. The published pretrained variant uses additional data; our comparison uses the from-scratch variant.''')
paragraph(r'\textit{ASKNet.}',r'''\textit{ASKNet.} Six common-protocol runs use the released default cutoff candidates, 8191 complex modes, batch 128, Adam at $10^{-3}$, a 200-epoch cap, and patience 20 \cite{liu2026ask}. Held accuracies are 87.220/40.670/74.520/87.130/89.320/11.690\%; the last run selects epoch 1. Weak training/validation performance contributes to the large dispersion. Separately, the \href{https://github.com/BeechburgPieStar/ASKNet-RFF}{author implementation} uses eight cutoff candidates and 4095 modes on the original receiver-drift protocol. Our source-selected, single-seed rerun reaches 95.48\% on RTL-6 Days 2--4, versus 84.52\% in the author log (Table~\ref{tab:protocol-context}). This result is distinct from the 65.092\% Native adaptation; \href{https://github.com/hanCChan/crossatten/blob/59c44e1/research/s44_baseline_verification/RESULTS.zh-CN.md}{the verification record} retains configurations and correct counts.''')
paragraph(r'\textit{Gul Federated.}',r'''\textit{Gul Federated.} Each source receiver is a client \cite{gul2026federated}. A $52\times126$ CIS feeds residual widths 32/32/64/64, a 512-dimensional embedding, TX classification, and a reversed RX head. Each of 200 all-client rounds uses five local SGD epochs, batch 64, rate $10^{-3}$, and reversal weight .01; averaging is weighted by packet count. Six runs use 125,000 updates each and source-only selection, with source accuracies of 34.600--44.250\%. The paper's five-client setting uses 720 training segments per TX/RX and peak test accuracy, whereas this adaptation uses 160 and source validation. The \href{https://github.com/hanCChan/crossatten/tree/2fe246263f75/research/s43_gul_federated}{experiment record} contains full trajectories and the source-only momentum diagnostic.''')
paragraph('The shared Native timing session',r'''Native costs use a shared RTX 4060 Laptop GPU, PyTorch 2.5.0, and CUDA 12.4. Synthetic IQ is GPU-resident; networks use FP32 with automatic mixed precision (AMP) and TensorFloat-32 (TF32) disabled. Shen's CIS retains double-precision arithmetic. Each model/batch has 12 warmups and 72 timed forwards in 24 balanced orders. CUDA peaks include weights, buffers, inputs, and temporary tensors. The \href{https://github.com/hanCChan/crossatten/tree/2fe246263f75/research/s43_gul_federated/evidence}{raw timing record} includes Gul's B1 median 1.187 ms and B128 throughput 3,823 packets/s.''')
text=text.replace('CPU normalized-HSIC','CPU normalized Hilbert--Schmidt independence criterion (HSIC)')
text=text.replace('per-packet L2-normalized',r'per-packet $\ell_2$-normalized')
text=text.replace(r'\IEEEtriggeratref{5}'+'\n','')
start=text.index(r'\clearpage'+'\n'+r'\onecolumn')
text=text[:start]+r'''
\clearpage
\begin{figure*}[p]\centering
\includegraphics[width=.94\textwidth]{supp_pca_f0_s201.pdf}\par
\includegraphics[width=.94\textwidth]{supp_pca_f0_s202.pdf}\par
\includegraphics[width=.94\textwidth]{supp_pca_f0_s203.pdf}
\caption{All fold-0 PCA cohorts, seeds 201--203 top to bottom. Each row shows Patch-Lite, round-trip kernel (S1), expanded kernel (H1), and HStem. Each model has an independent top-two basis fitted to per-packet $\ell_2$-normalized final embeddings. The 50 TX--RX centroids use TX colors and source-RX markers. Cross-model distances are incomparable.}
\end{figure*}
\begin{figure*}[p]\centering
\includegraphics[width=.94\textwidth]{supp_pca_f1_s201.pdf}\par
\includegraphics[width=.94\textwidth]{supp_pca_f1_s202.pdf}\par
\includegraphics[width=.94\textwidth]{supp_pca_f1_s203.pdf}
\caption{All fold-1 PCA cohorts, seeds 201--203 top to bottom, with the same definitions as the preceding figure. Main-paper packet projections use fold 0/seed 201; original-dimensional results include all six cohorts.}
\end{figure*}
\end{document}
'''
p.write_text(text,encoding='utf-8',newline='\n')
print('Supplement edited; all baseline metrics, paired intervals and six PCA cohorts retained.')
