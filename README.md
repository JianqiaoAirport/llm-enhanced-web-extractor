# LLM-Enhanced Web Content Extraction

A multi-agent LLM-based pipeline for extracting clean article text from raw HTML, combining traditional rule-based extractors with LLM-driven refinement and control agents.

## Project Structure

```
├── datasets/                   # Evaluation datasets (html + ground-truth labels)
│   ├── fundus/                 # Fundus dataset (80 articles)
│   ├── google_news_ours/       # Google News dataset (5 categories)
│   ├── l3s-gn1/                # L3S-GN1 dataset
│   └── scrapinghub/            # ScrapingHub dataset
│
├── output/                     # Extraction results from all models
│   ├── BTE/                    # Rule-based baseline
│   ├── Goose3/                 # Rule-based baseline
│   ├── jusText/                # Rule-based baseline
│   ├── Trafilatura/            # Rule-based baseline
│   ├── Newspaper3k/            # Rule-based baseline
│   ├── MinerU-HTML/            # LLM-based baseline
│   ├── ReaderLM-V2/            # LLM-based baseline
│   ├── ours-deepseek-v4-flash/ # Our method (DeepSeek V4 Flash)
│   └── ours-deepseek-v4-pro/   # Our method (DeepSeek V4 Pro)
│
├── baselines/                  # Baseline extractor implementations
│   ├── BTE/BTE.py              # Body Text Extraction (Finn et al.)
│   ├── Goose3/Goose3.py
│   ├── jusText/jusText.py
│   ├── Newspaper3k/Newspaper3k.py
│   ├── Trafilatura/Trafilatura.py
│   ├── ReaderLM-V2/ReaderLM-V2.py
│   └── Dripper/Dripper.py      # MinerU-HTML based
│
├── multi_agent_extractor/      # Our proposed multi-agent pipeline
│   ├── extraction_pipeline.py  # Main pipeline (LLM + traditional fusion)
│   ├── llm_html_parser.py      # Pure LLM extraction
│   ├── refine_agent.py         # Structural refinement agent
│   ├── ctrl_agent.py           # Control (selection/check) agent
│   ├── agent_utils.py          # Traditional extractors & utilities
│   ├── api_utils.py            # OpenAI-compatible API helpers
│   ├── prompt.py               # Agent prompts
│   ├── log.py                  # Logging & token aggregation
│   ├── test_single.py          # Single-file test runner
│   ├── my_env.env              # API credentials template
│   └── deepseek_v3_tokenizer/  # DeepSeek V3 tokenizer
│
├── evaluation/                 # Evaluation scripts
│   ├── metrics.py              # ROUGE-Lsum + BLEU computation
│   └── success_rate.py         # Strict (>.99) & Acceptable (>.90) accuracy
│
└── scripts/                    # Dataset statistics & visualization
```

## Quick Start

> **Note:** The `datasets/` and `output/` directories are distributed as zip files due to size.
> Unzip them into the project root before proceeding:
> ```bash
> # Datasets
> unzip dataset_fundus.zip -d datasets/
> unzip dataset_google_news_ours.zip -d datasets/
> unzip dataset_l3s-gn1.zip -d datasets/
> unzip dataset_scrapinghub.zip -d datasets/
> 
> # Output (9 methods)
> unzip 'output_*.zip' -d output/
> ```

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For ReaderLM-V2, additionally install `vllm`. For MinerU-HTML / Dripper, install `magic-pdf`.

### 2. Run a baseline extractor

```bash
python baselines/Trafilatura/Trafilatura.py datasets/fundus output/Trafilatura/fundus
```

### 3. Run our multi-agent pipeline

```bash
cd multi_agent_extractor
python extraction_pipeline.py ../datasets/fundus ../output/Ours-NewModel/fundus -w 10
```

Requires an OpenAI-compatible API endpoint. Edit `my_env.env` in `multi_agent_extractor/` with your credentials:

```
API_KEY_LLM_SIL_GLM=your_api_key
BASE_URL_SIL_GLM=https://your.api.endpoint/v1
MODEL_SIL_GLM=your_model_name
```

### 4. Evaluate results

```bash
python evaluation/metrics.py
python evaluation/success_rate.py
```

## Evaluation Metrics

- **ROUGE-Lsum**: Longest common subsequence based summarization metric
- **BLEU**: Bilingual Evaluation Understudy (corpus-level)
- **Strict Accuracy**: ROUGE-Lsum F1 > 0.99
- **Acceptable Accuracy**: ROUGE-Lsum F1 > 0.90

## License

This project is for academic research purposes.
