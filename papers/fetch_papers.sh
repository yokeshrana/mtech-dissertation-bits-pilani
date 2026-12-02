#!/usr/bin/env bash
# Download the papers cited in the dissertation outline (refs [1]-[12]) plus the two dataset papers.
# Run from the project root on your own machine (needs normal internet access):
#   bash papers/fetch_papers.sh
# Already-downloaded files are skipped. PDFs are for personal study; check each licence before redistributing.
set -uo pipefail
cd "$(dirname "$0")"
fetch() {  # fetch <file> <url>
  if [ -s "$1" ]; then echo "skip  $1"; return; fi
  if curl -fsSL -A "Mozilla/5.0 (dissertation reference download)" -o "$1.part" "$2" && head -c 4 "$1.part" | grep -q "%PDF"; then
    mv "$1.part" "$1"; echo "ok    $1"
  else
    rm -f "$1.part"; echo "FAIL  $1  <- $2"
  fi
  sleep 3   # be polite to arXiv
}
fetch 01_FrugalGPT_Chen2023.pdf                   https://arxiv.org/pdf/2305.05176
fetch 02_RouteLLM_Ong2024.pdf                     https://arxiv.org/pdf/2406.18665
fetch 03_AutoMix_Aggarwal2023.pdf                 https://arxiv.org/pdf/2310.12963
fetch 04_HybridLLM_Ding2024.pdf                   https://arxiv.org/pdf/2404.14618
fetch 05_EcoAssistant_Zhang2023.pdf               https://arxiv.org/pdf/2310.03046
fetch 06_KnowledgeDistillation_Hinton2015.pdf     https://arxiv.org/pdf/1503.02531
fetch 07_DistillingStepByStep_Hsieh2023.pdf       https://arxiv.org/pdf/2305.02301
fetch 08_QLoRA_Dettmers2023.pdf                   https://arxiv.org/pdf/2305.14314
fetch 09_LoRA_Hu2022.pdf                          https://arxiv.org/pdf/2106.09685
fetch 10_Calibration_Guo2017.pdf                  https://arxiv.org/pdf/1706.04599
fetch 11_SentenceBERT_Reimers2019.pdf             https://arxiv.org/pdf/1908.10084
fetch 12_LLMvsNLU_Rodrigues2026.pdf               https://arxiv.org/pdf/2608.20371
fetch D1_Banking77_Casanueva2020.pdf              https://arxiv.org/pdf/2003.04807
fetch D2_CLINC150_Larson2019.pdf                  https://aclanthology.org/D19-1131.pdf
echo; ls -1 *.pdf 2>/dev/null | wc -l | xargs echo "PDFs in papers/:"
