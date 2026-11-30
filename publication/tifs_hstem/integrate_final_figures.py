"""Integrate the reviewed redesign without changing frozen result values."""
import json,re
from pathlib import Path
from build_tables import HERE,read_inputs

def main():
    path=HERE/'main.tex';s=path.read_text(encoding='utf-8')
    if '\\usepackage{algorithm,algpseudocode}' not in s:s=s.replace('\\usepackage{xurl}','\\usepackage{xurl}\n\\usepackage{algorithm,algpseudocode}')
    captions={
      'cross_receiver_system':'Closed-set cross-receiver LoRa identification. Five source receivers provide labeled fitting data and validation for checkpoint selection. Dashed arrows transfer selected weights to a frozen model. Analytic IQ is schematic. The held receiver supplies inference packets from the same ten enrolled transmitters and does not enter fitting or selection.',
      'identification_pipeline':'HStem identification architecture. (a) Fixed RF representation, shared CNN, hierarchical tokens, and ordinary attention readout. (b) The three nonlinear stages and affine final stage progressively reduce the feature grid. Labels give positions by channels, kernel/stride/padding, and nominal support with BN frozen; tensor geometry is schematic. (c) Two overlapping eight-tap neighborhoods illustrate the local Conv1D--BN--GELU stage. The two MHA blocks have independent weights.',
      'matched_tokenizers':'Token formation at matched convolution-path support. (a) Grouped affine Long-Patch projection and pointwise mixing. (b) HStem stages and selected valid convolution fan-ins for token 1; row labels give all participating zero-based indices and per-position support. Other paths are omitted. Metrics use the matched GPU evaluation. (c) Adjacent nominal supports overlap in 94 of 350 five-view coordinates. Hatching denotes padding; this support does not bound the complete physical IQ dependence.',
      'receiver_performance':'Native accuracy on all ten held receivers. (a) Open markers show three-seed receiver means; receivers are discrete categories and are not joined. (b) Paired HStem minus Ma differences in pp, including all three negative differences. The dashed rule separates the evaluation folds.',
      'paired_tokenizers':'Matched tokenizer evaluation. (a) All six fold--seed fits; blue solid and orange dashed lines identify folds 0 and 1. Open markers show individual fits and filled markers show model means. (b) Six paired HStem minus Long-Patch differences and the RX-equal mean with its conditional 95\\% receiver-bootstrap interval.',
      'representation_geometry':'Source-validation representation analysis. (a)--(c) Three registered layer taps, averaged over all six fits: TX separation relative to total within-TX scatter ($J_w$), relative to conditional RX scatter ($J_c$), and conditional RX scatter on a log scale. (d)--(e) All 2,000 final packet embeddings for Patch-Lite and HStem from the fixed first cohort (fold 0, seed 201), colored and marked by TX. Each model has an independent PCA basis; coordinate distances are not comparable across models. The supplement retains all six centroid cohorts.'}
    for stem,caption in captions.items():
        pat=r'(\\includegraphics\[[^\]]+\]\{'+re.escape(stem)+r'\.pdf\}\s*\n)\\caption\{[^\n]*\}'
        s,n=re.subn(pat,lambda m:m[1]+'\\caption{'+caption+'}',s);assert n==1,stem
    for stem in ('cross_receiver_system','native_efficiency'):
        pat=r'\\begin\{figure\*\}(\[!t\]\\centering\s*\n\\includegraphics\[width=)\\textwidth(\]\{'+stem+r'\.pdf\}.*?\\end\{figure)\*\}'
        s,n=re.subn(pat,lambda m:'\\begin{figure}'+m[1]+'\\columnwidth'+m[2]+'}',s,flags=re.S);assert n==1,stem
    if '\\label{fig:confusion}' not in s:
        pos=s.index('\\subsection{Model Efficiency and Deployment Cost}')
        cm=json.loads((HERE/'figure_data/confusion_native.json').read_text())
        h=cm['matrices']['h0'];m=cm['matrices']['ma'];joint=cm['hstem_ma_joint_prediction_counts']
        fragment=r'''
\begin{figure*}[!t]\centering
\includegraphics[width=\textwidth]{confusion_matrices.pdf}
\caption{Frozen Native TX confusion, with the same class order and 0--100\% row-normalized color scale. Each matrix aggregates 60,000 prediction events across two folds, three seeds and ten held RXs, including 6,000 events per true TX. These are repeated predictions of the registered packets, not 60,000 independent acquisitions. Diagonal cells and off-diagonal cells of at least 0.5\% are labeled. Full counts and per-RX matrices accompany the source package.}
\label{fig:confusion}
\end{figure*}

\subsection{Transmitter Confusion Patterns}
Figure~\ref{fig:confusion} recovers all entries from frozen prediction counts, including hash-verified Spec+Siamese logits with identical packet rows and labels. HStem makes 1,600 errors, versus 2,466 for Spec+Siamese and 3,475 for Shen-DANN. Thus it reduces the cumulative error count by 866 and 1,875 events, respectively. The paired HStem--Ma predictions contain JOINT_H events where HStem is correct and Ma is wrong, and JOINT_M with the reverse outcome. The methods therefore retain different residual errors on this cohort; this descriptive comparison does not establish an ensemble result.

'''.replace('JOINT_H',f"{joint['hstem_correct_ma_wrong']:,}").replace('JOINT_M',f"{joint['ma_correct_hstem_wrong']:,}")
        s=s[:pos]+fragment+s[pos:]
    if '\\input{algorithm_hstem.tex}' not in s:
        at=s.index('\\subsection{Parameter and Convolution Cost}')
        s=s[:at]+'\\input{algorithm_hstem.tex}\n\n'+s[at:]
    pat=r'\\begin\{table\}\[!t\]\\centering\s*\n\\caption\{Common HStem and LoRa tokenizer control training configuration\.\}.*?\\end\{table\}'
    repl='\\begin{table}[!t]\\centering\n\\caption{HStem and matched LoRa tokenizer configuration.}\n\\label{tab:train}\\input{tables/hyperparameters.tex}\n\\end{table}'
    s,n=re.subn(pat,lambda m:repl,s,flags=re.S);assert n==1
    path.write_text(s,encoding='utf-8',newline='\n')
    supplement=HERE/'supplement.tex';s=supplement.read_text(encoding='utf-8').replace('\\setcounter{figure}{8}','\\setcounter{figure}{9}')
    s=s.replace('The original-dimensional results are in the main manuscript and Table~\\ref{tab:source-geometry}.','The main manuscript uses packet-level projections for Patch-Lite and HStem from fold 0, seed 201. These panels retain all model-specific centroid cohorts; the original-dimensional results are in Table~\\ref{tab:source-geometry}.')
    supplement.write_text(s,encoding='utf-8',newline='\n')

if __name__=='__main__':main()
