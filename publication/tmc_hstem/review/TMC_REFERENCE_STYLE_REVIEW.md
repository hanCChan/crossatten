# TMC reference and format review

Read and inspected on 2026-12-11, Asia/Shanghai. Five real TMC papers were
downloaded, text-read across their complete PDFs, and inspected through all-page
rendered sheets plus enlarged method/result pages. Download URLs, byte counts,
page counts, and SHA-256 are in `REFERENCE_PDF_RECEIPTS.json`. Reference PDFs stay
outside this project and are not redistributed in the Overleaf ZIP.

| Paper and verified publication | PDF inspected | Design/writing lesson applied |
|---|---|---|
| G. Shen et al., *Towards Receiver-Agnostic and Collaborative Radio Frequency Fingerprint Identification*, TMC 23(7), 7618–7634, 2024. [DOI](https://doi.org/10.1109/TMC.2023.3340039) | [Author manuscript, 14 pages](https://arxiv.org/pdf/2207.02999); enlarged method page 5 | Establish the gateway/receiver problem before a network diagram; distinguish source training and receiver-side inference. Our system figure preserves the same enrolled TX population across receivers and transfers parameters rather than suggesting disjoint device sets. |
| T. Jian et al., *Radio Frequency Fingerprinting on the Edge*, TMC 21(11), 4078–4093, 2022. [DOI](https://doi.org/10.1109/TMC.2021.3064466) | [Author manuscript, 16 pages](https://genesys-lab.org/papers/RF-edge.pdf); enlarged page 4 | Connect structural efficiency to measured hardware execution. Our analysis keeps parameters, arithmetic, operator outputs, latency, and allocated memory distinct. Their smartphone/FPGA evidence is not transferred to our GPU measurements. |
| T. Zhao, J. Zhang, S. Mao, X. Wang, *Explanation-Guided Backdoor Attacks Against Model-Agnostic RF Fingerprinting Systems*, TMC 24(3), 2029–2042, 2025. [DOI](https://doi.org/10.1109/TMC.2024.3487967) | [Published PDF, 14 pages](https://www.eng.auburn.edu/~szm0001/papers/ZhaoTMC25.pdf); enlarged method page 4 | Use actual signal and module flow, compact multi-panel comparisons, and concise captions. Our architecture depicts changing tensors and overlapping windows rather than repeated decorative cards. This security study informs scope, not a benign-classification baseline. |
| T. Zhao et al., *Unveiling the Threat: Data-Free Backdoor Attacks on Pre-Trained Models for RF Fingerprinting*, TMC 25(4), 5421–5433, 2026. [DOI](https://doi.org/10.1109/TMC.2025.3628527) | [Repository PDF, 13 pages](https://livrepository.liverpool.ac.uk/3195117/1/TMC2025_Backdoor_PTM.pdf); enlarged page 5 | Give each method component a clear role before reporting outcomes. Separate the mechanism from the evaluation narrative. We use this organization without adopting its backdoor threat model or claiming an evaluated defense. |
| Q. Pan, Z. An, X. Zhao, L. Yang, *The Power of Precision: High-Resolution Backscatter Frequency Drift in RFID Identification*, TMC 23(8), 8370–8385, 2024. [DOI](https://doi.org/10.1109/TMC.2023.3347681) | [Author PDF, 16 pages](https://web.comp.polyu.edu.hk/csyanglei/data/files/bfd-tmc.pdf); enlarged result page 12 | Relate a physically meaningful quantity to device discrimination, with explicit measurement units. Our CFO figure uses source distributions, a training intervention, and location/device outcomes. RFID drift evidence is not treated as a causal explanation for LoRa results. |

The final manuscript follows these papers' connection between a mobile-systems
question, method mechanism, and measured results. The seven figures are original
drawings with new layouts; none copies another paper's artwork or wording.

## Official formatting sources and verification boundary

- [IEEE graphics resolution/size](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/):
  approximately 3.5-inch single-column and 7.16-inch double-column widths; vector
  PDF/PS/EPS are supported. The figures use these actual physical widths.
- [IEEE graphics file formatting](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/):
  exported PDFs have embedded fonts and contain vector paths/text.
- [TMC scope](https://www.computer.org/digital-library/journals/tm/cfp-ieee-transactions-mobile-computing):
  the accessible official guidance connects ML research to mobile problems,
  system benefits, overhead, and robustness. Receiving-side costs and receiver
  hardware transfer therefore anchor the new Introduction and Discussion.
- [IEEE template selector](https://template-selector.ieee.org/) and
  [TMC write-for-us](https://www.computer.org/csdl/journal/tm/write-for-us/15035):
  the dynamic selector/journal-specific instructions were not fully readable in
  this environment. A browser-start attempt in the earlier verification was
  rejected by automatic approval review (`blocked by policy`); regular web
  search/read was used for accessible official guidance. The unmodified official
  IEEEtran v1.8b Computer Society journal class is used as the working template.
  **The exact current TMC page maximum, review stage, and anonymity requirements
  are not claimed as verified.** The user's approximately 12-page internal target
  is met by the 11-page main draft. Third-party 18-page statements are not adopted
  as current journal rules.
- [IEEE AI content policy](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/):
  actual generated text/code/figure assistance is identified in the main
  Acknowledgment and the accompanying disclosure notes.

Bibliographic metadata: 17 DOI records verified against Crossref; seven foundational
references checked against retained records and accessible official proceedings or
arXiv pages. The two software citations use current arXiv metadata, without version
suffixes. References include formal publication years (for example Jian 2022,
not its 2021 accepted-manuscript date) and correct author order.
