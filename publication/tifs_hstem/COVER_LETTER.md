# Cover letter

Dear Editor,

We submit “Hierarchical RF Tokenization for Parameter-Efficient Cross-Receiver LoRa Fingerprint Identification” for consideration as a Regular Paper in *IEEE Transactions on Information Forensics and Security*. The paper studies physical-layer identification of enrolled devices when the receiving gateway changes.

Our method progressively aggregates local RF features before a shared attention backend. We compare it with a dense Long-Patch projection and a full-resolution control, CM-LP-FR, that matches the tokenizer convolution budget with a similar number of parameters. HStem achieves 97.335% accuracy using 133,690 parameters and improves accuracy by 2.130 percentage points over CM-LP-FR. All six paired fits and ten historical receiver means favor HStem. On a shared laptop GPU, it achieves 2.05 times the batch-128 throughput with a higher single-packet p95. The comparisons distinguish convolution budgets from measured inference costs.

The paired mechanism study connects stronger transmitter separation to the final embedding and shows fewer classification flips under common-content timing perturbations. Carrier frequency offsets produce mixed results. The manuscript provides registered protocols, receiver-level outcomes, and source mappings. A separate WiSig study probes performance on an OFDM waveform.

We disclose the unpublished manuscript “Diagnosing Receiver-Sensitive Out-of-Band Dependencies in LoRa Radio-Frequency Fingerprint Identification” (IoT-75211-2026), rejected by *IEEE Internet of Things Journal* on 1 December 2026. The studies share the LoRa corpus, in-band reconstruction, five-view front end, and token interface. That work intervenes on frozen classifier paths to diagnose out-of-band dependence. This work compares trained tokenizers with matched budgets and studies their feature geometry and inference costs. The accompanying disclosure describes the shared materials and receiver exposure. The corresponding author will confirm the applicable submission classification and provide the documentation required for it.

Sincerely,

The corresponding author
