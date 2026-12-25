<div align= "center">
    <h1>AgenticDataBench: A Comprehensive Benchmark for Data Agents</h1>
</div>


<p align="center">
  <a href="#-leaderboard">Leaderboard</a> •
  <a href="#-submit-your-results">Submit Your Results</a> •
  <a href="#-data">Benchmark Data</a> •
  <a href="#-quickstart">QuickStart</a> •
  <a href="#-contact">Contact</a>
</p>

<br>

<div align="center">
<img src="docs/img/example.png" width="600px">
</div>

<br>

AgenticDataBench is a comprehensive benchmark for evaluating LLM-based data agents that automate real-world data science workflows. It addresses the lack of rigorous evaluation by providing diverse, realistic tasks with fine-grained ground-truth labels.

The benchmark spans 15 domains, including real B2B fintech use cases, and is structured around reusable data science skills—core operational patterns extracted from large-scale task solutions (see [`skill_cluster`](./skill_cluster)). It combines curated real-world tasks with systematically generated ones (see [`generator`](./generator)) to ensure broad coverage and minimal redundancy.

AgenticDataBench enables detailed evaluation of data agents, offering both overall accuracy and fine-grained, skill-level performance insights.

## Community

We deeply appreciate the invaluable effort contributed by our dedicated team of developers, supportive users, and esteemed industry partners.

- [Tsinghua University](https://www.tsinghua.edu.cn/en)
- [Ant Digital Technologies, Ant Group](https://intl.antdigital.com/en)

<span id="-leaderboard"></span>

## 🏆 Leaderboard

Benchmark results are stored in [`testbed/results`](./testbed/results). Initial experiments cover [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), [Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5), and [Claude Sonnet 4.6](https://platform.claude.com/docs/en/about-claude/models/overview) across [Smolagents](https://github.com/huggingface/smolagents), [DA-Agent](https://github.com/yiyihum/da-code/tree/main), [Claude Code](https://claude.com/product/claude-code), and [CodeX](https://github.com/openai/codex) harnesses.

<div align="center">
<img src="docs/img/cost_score_scatter.png" width="400px">
</div>

<span id="-submit-your-results"></span>

## 📮 Submit Your Results

We welcome community submissions to the [AgenticDataBench Leaderboard](https://agenticdatabench.github.io) across two tracks:

- **DevSet Evaluation (246 public tasks)**: Run your agent locally with the official evaluator (`v1.2.4`) and submit your results (`.json` / `.jsonl`) for verification and DevSet ranking.
- **TestSet Evaluation (98 private tasks)**: Submit your runnable agent code archive (`.tar.gz` or `.zip`) for sandboxed execution on the withheld private test set.

**How to submit:**

1. **Recommended (GitHub Issue Form)**: Open a [Leaderboard Submission Issue](https://github.com/AgenticDataBench/AgenticDataBench/issues/new?template=leaderboard_submission.yml) with your agent metadata, benchmark version, reported scores, and results/archive link.
2. **Email (alternative, or for private code archives)**: Send your submission to `agenticdatabench@163.com` using the subject format:
   - DevSet: `[AgenticDataBench-DevSet][Team][Method][Model]`
   - TestSet: `[AgenticDataBench-TestSet][Team][Method][Model]`

Please refer to the [submission guidelines](https://agenticdatabench.github.io) before submitting. Submissions are typically reviewed within 3–5 business days.

<span id="-data"></span>

## 📁 Benchmark Data

- **Datasets**: [Download from HuggingFace](https://huggingface.co/datasets/shawnzzzh/AgenticDataBench) → `testbed/datasets/`
- **Skills**: [`skill_cluster/data/skill-descriptions.jsonl`](./skill_cluster/data/skill-descriptions.jsonl)
- **Tasks**: [`testbed/tasks`](./testbed/tasks)
- **Ground-truth**: [`testbed/gold`](./testbed/gold)

For leaderboard integrity, we withhold 98 tasks as a private test set. These tasks will be publicly released once the benchmark loses its evaluation significance.

<span id="-quickstart"></span>

## Quickstart

### 🔑 Set API Keys

Configure your API keys in a `.env` file:

```bash
# For Qwen models (DashScope)
echo "DASHSCOPE_API_KEY=your_key_here" > .env
```

### 🔧 Installation

```bash
pip install -r testbed/requirements.txt
```

### 🚀 Run Benchmark

You can also explore task generation and skill construction via [`generator`](./generator) and [`skill_cluster`](./skill_cluster).

```bash
# For da-agent
cd testbed && ./run_da_agent.sh

# For smolagents
cd testbed && ./run_smolagents.sh

# For claude code
cd testbed && ./run_claude_code.sh

# For codex
cd testbed && ./run_codex.sh
```

After running, evaluate the results:

```bash
cd testbed
python3 evaluate.py --output_dir output/da-agent-qwen-{experiment_id}
```

The evaluator lists the tasks that have no result and prints two averages: `average_score` covers only the results found (useful when you ran a subset), and `average_score_all_tasks` covers every task in `--eval_json`, with a missing result counted as 0. The two are equal when every task has a result.

<div align="center">
<img src="docs/img/pipeline.png" width="400px">
</div>

## 📎 Citation
Feel free to cite us ([paper link](https://arxiv.org/abs/2607.01647)) if you like this project.

```bibtex
@article{sun2026agenticdatabench,
  title   = {AgenticDataBench: A Comprehensive Benchmark for Data Agents},
  author  = {Zhaoyan Sun and Shan Zhong and Daizhou Wen and Jiaxing Han and Guoliang Li and Ying Yan and Peng Zhang and Yu Su and Xiang Qi and Baolin Sun and Chengyuan Yang and Tao Fang and Huaiyu Ruan},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {20},
  number  = {2},
  pages   = {452--465},
  year    = {2026},
  doi     = {10.14778/3849423.3849452},
  url     = {https://www.vldb.org/pvldb/vol20/p452-li.pdf}
}
```

<span id="-contact"></span>

## ✉️ Contact

- You may use the [Github Issues](https://github.com/AgenticDataBench/AgenticDataBench/issues) to leave feedback or anything you want to discuss
- Email: agenticdatabench@163.com
