# TVIR: Building Deep Research Agents Towards Text--Visual Interleaved Report Generation

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2606.02320-b31b1b.svg)](https://arxiv.org/abs/2606.02320)
[![Project Page](https://img.shields.io/badge/Homepage-TVIR-green)](https://nju-link.github.io/TVIR/)
[![Dataset](https://img.shields.io/badge/Huggingface-Dataset-yellow)](https://huggingface.co/datasets/NJU-LINK/TVIR-Bench)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

</div>

---

## 📖 Overview

Deep Research Agents have shown strong capability in multi-step information retrieval, reasoning, and long-form report generation, but existing benchmarks and systems remain predominantly **text-centric**. We introduce **TVIR** (**T**ext-**V**isual **I**nterleaved **R**eport Generation), which includes:

- 📊 **TVIR-Bench**: A benchmark of 100 expert-curated multimodal deep research tasks across 10 domains
- 🤖 **TVIR-Agent**: A hierarchical multi-agent framework for text-visual interleaved report generation
- 📈 **Dual-Path Evaluation**: Combining Textual Assessment (TA) and Visual Assessment (VA)

## 📊 TVIR-Bench

A comprehensive multimodal deep research benchmark with **100 expert-curated tasks** spanning **10 domains** and **2 languages** (Chinese/English).

### Domain Coverage

<p align="center">
  <img src="docs/static/images/fig2_domain_taxonomy.png" width="70%" alt="Domain taxonomy of TVIR-Bench">
</p>

### Task Design Principles

| Principle                  | Description                               |
| -------------------------- | ----------------------------------------- |
| **Role-Driven**            | Tasks grounded in realistic user needs    |
| **Demand-Oriented**        | Focused on practical requirements         |
| **Deep Research**          | Requires substantive analytical synthesis |
| **Frontier-Focused**       | Novel and timely topics                   |
| **Multimodal Integration** | Explicit multimodal elements required     |

### Data Construction & Evaluation Pipeline

<p align="center">
  <img src="docs/static/images/fig3_bench_overview.png" width="90%" alt="TVIR-Bench pipeline">
</p>

## 🤖 TVIR-Agent

A hierarchical multi-agent framework for text-visual interleaved report generation.

<p align="center">
  <img src="docs/static/images/fig4_agent_framework.png" width="90%" alt="TVIR-Agent Architecture">
</p>

| Stage | Component                            | Description                                                                                          |
| ----- | ------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| 1     | **Research-Grounded Planning**       | Planner parses tasks, invokes search tools, synthesizes structured outlines with visual requirements |
| 2     | **Visual Asset Instantiation**       | Image Searcher retrieves images via Google Image Search; Chart Generator creates data visualizations |
| 3     | **Context-Aware Sequential Writing** | Writer generates report section by section with interleaved text and visual elements                 |
| 4     | **Global Index Polishing**           | Polisher removes uncited references, deduplicates, and renumbers figures                             |

## 📈 Main Results

| System                             | Overall   | TA        | VA        | CS        | IA        | WQ        | ADB       | FLC       | FQ        | MC        | FCQ       | FCI       | CSC       |
| ---------------------------------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| **TVIR-Agent (Claude-4.5-Sonnet)** | **74.44** | 70.12     | **78.76** | 51.20     | 81.09     | 69.88     | **72.22** | 76.20     | 87.17     | **77.80** | **74.49** | **76.75** | 77.58     |
| **TVIR-Agent (Qwen3-Max)**         | 73.53     | 70.03     | 77.03     | 53.68     | 76.69     | 69.30     | 67.48     | 83.00     | 91.71     | 67.80     | 72.44     | 74.56     | **78.63** |
| **TVIR-Agent (GLM-4.7)**           | 72.62     | **71.64** | 73.61     | **68.64** | 71.98     | 69.20     | 68.16     | 80.20     | 84.61     | 62.55     | 70.13     | 73.39     | 77.35     |
| Manus-1.6                          | 69.73     | 69.42     | 70.04     | 45.57     | 74.12     | **72.15** | 62.84     | **92.40** | 86.27     | 70.75     | 66.14     | 71.03     | 56.02     |
| Claude-4.5-Sonnet w/Search         | 68.72     | 70.15     | 67.30     | 47.53     | 79.32     | 69.37     | 70.52     | 84.00     | 90.24     | 63.85     | 61.47     | 53.43     | 67.49     |
| Genspark Deep Research             | 66.99     | 68.70     | 65.29     | 35.27     | **83.71** | 69.28     | 70.64     | 84.60     | **92.87** | 70.70     | 63.58     | 59.00     | 40.28     |
| Perplexity Deep Research           | 61.20     | 68.95     | 53.46     | 44.60     | 81.03     | 67.60     | 70.64     | 80.90     | 73.62     | 62.90     | 59.02     | 63.41     | 8.35      |
| Grok-4.1-Thinking DeepSearch       | 52.49     | 58.56     | 46.43     | 17.72     | 60.65     | 67.68     | 57.58     | 89.20     | 80.43     | 52.15     | 47.04     | 46.76     | 5.75      |
| Gemini-3-Pro Deep Research         | -         | 58.52     | -         | 14.96     | 58.31     | 66.88     | 63.94     | 88.50     | -         | -         | -         | -         | -         |

## 🏗️ Project Architecture

```
TVIR/
├── agent/                     # Agent core module
│   ├── main.py                # Main entry point
│   ├── run_agent.sh           # Run script
│   ├── conf/                  # Configuration files
│   │   ├── config.yaml        # Main configuration
│   │   ├── agent/             # Agent configurations
│   │   └── llm/               # LLM model configurations
│   └── src/                   # Source code
│       ├── core/              # Core logic (orchestrator, pipeline)
│       ├── io/                # Input/output handling
│       ├── llm/               # LLM client wrappers
│       ├── logging/           # Logging system
│       └── utils/             # Utility functions
├── benchmark/                 # Evaluation benchmark
│   ├── eval.py                # Evaluation script
│   ├── preprocess.py          # Preprocessing script
│   ├── data/                  # Benchmark dataset
│   ├── reports/               # Reports to be evaluated
│   └── scripts/               # Evaluation scripts
│       ├── preprocess/        # Preprocessing modules
│       └── evaluation/        # Evaluation metric modules
├── libs/                      # Third-party libraries
│   └── miroflow-tools/        # MCP tool integration
└── logs/                      # Log output directory
```

## 🚀 Quick Start

### Requirements

- Python 3.12+
- macOS / Linux / Windows
- [uv](https://github.com/astral-sh/uv) package manager

### Installation

#### 1. Install uv Package Manager

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

#### 2. Clone the Repository

```bash
git clone https://github.com/NJU-LINK/TVIR.git
cd TVIR
```

#### 3. Configure Environment Variables

Copy the environment variable template and fill in the required API keys:

```bash
cp .env.example .env
```

Edit the `.env` file and configure the following required API keys:

```bash
# ============================================
# Required Configuration for Agent
# ============================================

# API for Google Search
SERPER_API_KEY=your_serper_key
SERPER_BASE_URL=https://google.serper.dev

# API for Linux Sandbox
E2B_API_KEY=your_e2b_key

# Model for VQA
VQA_MODEL_NAME=gpt-41-0414-global

# API for OpenAI
OPENAI_API_KEY=your_openai_key
OPENAI_BASE_URL=https://api.openai.com/v1

# ============================================
# Required Configuration for Benchmark
# ============================================

# API for Google Search
SERPER_API_KEY=your_serper_key
SERPER_BASE_URL=https://google.serper.dev

# API for OpenAI
OPENAI_API_KEY=your_openai_key
OPENAI_BASE_URL=https://api.openai.com/v1

# Evaluation Settings
EVAL_MODEL_NAME=gpt-5.2-1211-global
MAX_RETRIES=3
TEMPERATURE=0
STREAMING=true
```

#### 4. Install Dependencies

```bash
uv sync
```

## 💻 Usage

### Running the Agent to Generate Reports

#### Method 1: Using Benchmark Dataset

Load predefined query tasks from `benchmark/data/query.json`:

```bash
cd agent
bash run_agent.sh claude-4-5 000001
```

**Parameters:**

- `claude-4-5`: LLM model configuration to use (options: `claude-4-5`, `qwen-3`, `glm-4-7`, etc.)
- `000001`: Query ID corresponding to a task in `benchmark/data/query.json`

#### Method 2: Custom Task Description

Write your task description directly in `agent/main.py`:

```python
# Modify task description in main.py
task_description = """
Write a technical analysis report on memory mechanisms in large language model agents, including architecture diagrams, timelines, and other visualizations...
"""
```

Then run:

```bash
cd agent
bash run_agent.sh claude-4-5
```

### Running Benchmark Evaluation

#### Step 1: Prepare Report Files

Organize reports to be evaluated in the following directory structure:

```
benchmark/reports/{eval_system_name}/{query_id}/
├── report.md          # Main report file
├── images/            # Images retrieved from web
│   ├── image1.jpg
│   └── image2.png
└── charts/            # Charts generated by tools
    ├── chart1.png
    └── chart2.svg
```

**Notes:**

- Images in `report.md` can use local paths (e.g., `./images/pic.jpg`) or HTTP links
- `eval_system_name` is the evaluation system name (e.g., `claude`, `gpt4`, `qwen`)
- `query_id` must correspond to an ID in `benchmark/data/query.json`

#### Step 2: Preprocess Reports

Preprocess reports to extract citations, charts, and other information:

```bash
cd benchmark

# Preprocess a single report
uv run python preprocess.py \
  --report_root_dir reports \
  --eval_system_name claude \
  --query_id 000001

# Batch preprocessing
uv run python preprocess.py \
  --report_root_dir reports \
  --eval_system_name claude gpt4 \
  --query_id 000001 000002 000003
```

**Parameters:**

- `--report_root_dir`: Report root directory (default: `reports`)
- `--eval_system_name`: Evaluation system name(s), supports multiple
- `--query_id`: Query ID(s), supports multiple

#### Step 3: Run Evaluation

Execute automated evaluation to generate results:

```bash
cd benchmark

# Evaluate a single report
uv run python eval.py \
  --report_root_dir reports \
  --result_root_dir eval_results \
  --eval_system_name claude \
  --query_id 000001

# Batch evaluation
uv run python eval.py \
  --report_root_dir reports \
  --result_root_dir eval_results \
  --eval_system_name claude gpt4 \
  --query_id 000001 000002 000003
```

**Parameters:**

- `--report_root_dir`: Report root directory
- `--result_root_dir`: Evaluation result output directory
- `--eval_system_name`: Evaluation system name(s), supports multiple
- `--query_id`: Query ID(s), supports multiple

#### Step 4: Generate Summary Report

Run the summary script to aggregate evaluation results across all models and dimensions:

```bash
uv run python score_generate_result.py
```

This will generate `model_dimension_summary.xlsx` containing average scores for each model across text dimensions, visual dimensions, and overall performance.

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{ma2026tvirbuildingdeepresearch,
      title={TVIR: Building Deep Research Agents Towards Text--Visual Interleaved Report Generation},
      author={Xinkai Ma and Zhiqi Bai and Dingling Zhang and Pei Liu and Yishuo Yuan and He Zhu and Jiakai Wang and Qianqian Xie and Yifan Zhao and Xinlong Yang and Hao Cong and Zhiheng Yao and Fengxia Xie and Zihao Xu and Haoran Xu and Zhaohui Wang and Minghao Liu and Shirong Lin and Yingshui Tan and Yuchi Xu and Wenbo Su and Zhaoxiang Zhang and Bo Zheng and Jiaheng Liu},
      year={2026},
      eprint={2606.02320},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2606.02320},
}
```

## 📄 License

This project is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## 🌟 Star History

If this project helps you, please give us a Star ⭐️

<a href="https://star-history.com/#NJU-LINK/TVIR&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=NJU-LINK/TVIR&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=NJU-LINK/TVIR&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=NJU-LINK/TVIR&type=Date" />
 </picture>
</a>

---
