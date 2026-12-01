# 图表与算法正文引用检查

全部 9 张图、8 张表和 Algorithm 1 均有正文引用；各类对象的首次正文引用按编号递增。以下页码是当前浮动体所在页，引用可能出现在更早的正文页。

| 对象 | 编号 | 图表所在页 | 首次正文引用上下文 |
|---|---:|---:|---|
| fig:system | 1 | 2 | j\). RX identities determine splits and validation weights (Fig.~\ref{fig:system}).  \subsection{Why Token Formation Matters} Tokenization reduces attention scores per hea |
| fig:architecture | 2 | 4 | ation} \subsection{Fixed RF Representation} The pipeline in Fig.~\ref{fig:architecture} starts from an aligned, complex baseband window \(\mathbf x\). Root-mean-square (RMS) nor |
| fig:matched-tokenizers | 3 | 5 | n. Its support is 266 with the same center and output grid. Fig.~\ref{fig:matched-tokenizers} contrasts the support-matched constructions. Nominal support describes convolution paths |
| fig:receivers | 4 | 8 | \subsection{Performance Across Heterogeneous Receivers} Fig.~\ref{fig:receivers} shows the Native means for all ten receivers. HStem improves accuracy across all seven RT |
| fig:confusion | 5 | 9 | erence.         \subsection{Transmitter Confusion Patterns} Fig.~\ref{fig:confusion} compares transmitter confusion patterns. HStem makes 1,600 errors, versus 2,466 for Spec+ |
| fig:efficiency | 6 | 10 | 0 parameters, 99.04\% fewer than Spec+Siamese's 13,935,882 [Fig.~\ref{fig:efficiency}(a)]. On the shared NVIDIA GeForce RTX 4060 Laptop GPU, it achieves 1.96 times the through |
| fig:pairs | 7 | 11 | 1.640 to 5.310\,pp, with fold means of 2.897 and 2.773\,pp (Fig.~\ref{fig:pairs}).        Patch-Lite provides a parameter control with 134,266 parameters and a shorter no |
| fig:ablations | 8 | 11 | ns 0.878\,pp over Patch-Lite, and expansion adds 0.818\,pp [Fig.~\ref{fig:ablations}(a)]. These controls distinguish reparameterization from expansion.   \subsection{Interact |
| fig:geometry | 9 | 12 | ecomes evident in the final representation after attention (Fig.~\ref{fig:geometry}). PC1/PC2 denote the first/second principal components; ratios use the original normalize |
| tab:arch | I | 4 | l K_4(\mathbf H_3)+\mathbf b_4\in\mathbb R^{32\times64}\). Table~\ref{tab:arch} lists the dimensions and support.  \subsection{Matched Convolution-Path Geometry} Let \(N |
| tab:folds | II | 6 | 31, and complementary five-receiver source/held-out folds (Table~\ref{tab:folds}). Each TX--RX cell has 200 selected packets. Source cells use 160 for training and 40 for |
| tab:train | III | 6 | mixed precision (AMP) and TensorFloat-32 (TF32) disabled (Table~\ref{tab:train}).     \subsection{Comparison Methods and Evaluation Protocols} We evaluate seven external |
| tab:external | IV | 8 | valuation} \subsection{Overall Identification Performance} Table~\ref{tab:external} compares HStem with all seven external configurations. HStem achieves the highest mean Na |
| tab:paired | V | 8 | ms it by 2.632\,pp with a 95\% CI of \([0.287,6.942]\) pp. Table~\ref{tab:paired} summarizes the paired differences and CIs. Strict-IB controls spectral access; the matche |
| tab:costs | VI | 9 | eds Spec+Siamese's 1.164\,ms and Shen-DANN's 1.086\,ms. In Table~\ref{tab:costs}, B1/B128 denote batch sizes 1/128, p50/p95 are latency percentiles, and memory is in mebi |
| tab:long | VII | 10 | achieves 97.335\%, compared with 94.500\% for Long-Patch (Table~\ref{tab:long}), a gain of 2.835\,pp with a 95\% receiver-bootstrap CI \([2.253,3.530]\) pp. All six pai |
| tab:wisig | VIII | 12 | under frequency offsets and 3.51\,pp under timing shifts (Table~\ref{tab:wisig}).     \section{Discussion} The LoRa evaluation uses aligned windows and closed-set identi |
| alg:hstem | 1 | 5 | zation statistics and returns the maximum-logit class. Algorithm~\ref{alg:hstem} summarizes training and inference. \input{algorithm_hstem.tex}  \subsection{Parameter and |

使用 LaTeX 自动编号和引用。表题移除末尾句号，保留句内必要标点。补充材料不重复主表已有的四行适配成绩；原始数据及表格源文件完整保留。

## 补充材料

| 对象 | 连续编号 | 页码 |
|---|---:|---:|
| fig:kernels | 10 | 4 |
| fig:limits | 11 | 4 |
| fig:pca-fold0 | 12 | 5 |
| fig:pca-fold1 | 13 | 6 |
| tab:protocol-context | IX | 2 |
| tab:paired-gul | X | 2 |
| tab:factorial | XI | 2 |
| tab:source-geometry | XII | 3 |
| tab:structure-timing | XIII | 3 |
