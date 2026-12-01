# Cover letter

Dear Editor,

We submit “Hierarchical RF Tokenization for Parameter-Efficient Cross-Receiver LoRa Fingerprint Identification” for consideration as a Regular Paper in *IEEE Transactions on Information Forensics and Security*. The paper studies physical-layer identification of enrolled devices when the receiving gateway changes.

Our method progressively aggregates local RF features before a shared attention backend. We compare it with a dense Long-Patch projection and a full-resolution control, CM-LP-FR, that matches the tokenizer convolution budget with a similar number of parameters. HStem achieves 97.335% accuracy using 133,690 parameters and improves accuracy by 2.130 percentage points over CM-LP-FR. All six paired fits and ten historical receiver means favor HStem. On a shared laptop GPU, it achieves 2.05 times the batch-128 throughput with a higher single-packet p95. The comparisons distinguish convolution budgets from measured inference costs.

The paired mechanism study connects stronger transmitter separation to the final embedding and shows fewer classification flips under common-content timing perturbations. Carrier frequency offsets produce mixed results. The manuscript provides registered protocols, receiver-level outcomes, and source mappings. A separate WiSig study probes performance on an OFDM waveform.

Sincerely,

The corresponding author
