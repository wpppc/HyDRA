# HyDRA

**Equivalent Factorizations, Different Aggregates: Coordinate-Aligned Federated PEFT**  
AAAI 2027 · Main Track

Qicen Wu, Meina Song, Wen Chen, Han Zhu, Jian Wu, Yifan Zhu

[Overview](#overview) · [Results](#main-results) · [Quick start](#run-the-eight-client-example) · [Citation](#citation)

## Overview

![Figure 2. HyDRA training and aggregation](assets/figure2.png)

*Figure 2. Clients share one effective vector and keep their private branches local.*

HyDRA trains two gated adapters on a frozen language model. Each client sends a single vector, **u = gz**, and keeps its private adapter across rounds. The server averages uploads in proportion to local sample counts. At the start of the next round, each client sets the shared gate to one and the shared vector to the server average **e**. Local training penalizes the squared distance between **gz** and **e**.

Two factorizations with the same upload produce the same server update and shared initialization. Their local forward passes can differ because the latent vector reconstructs both LoRA factors.

## Main results

With LLaMA2-7B across eight task-specific clients, HyDRA gains **2.8 points** in final Task-Macro ROUGE-1 F1 over Fed-PLoRA while uploading **80.2% fewer parameters** per client per round.

| Method | Best ↑ | Final ↑ | Last-5 ↑ | Drop ↓ |
|:--|--:|--:|--:|--:|
| HyDRA | 76.33 ± 0.35 | 75.18 ± 0.89 | 75.18 ± 0.74 | 1.16 ± 1.22 |
| Fed-PLoRA | 74.81 ± 0.74 | 72.38 ± 0.27 | 73.67 ± 0.41 | 2.42 ± 0.88 |
| FLoRG | 74.05 ± 1.36 | 62.01 ± 15.77 | 61.96 ± 15.68 | 12.03 ± 17.12 |
| FedALT | 73.92 ± 1.64 | 55.05 ± 5.62 | 55.16 ± 5.76 | 18.88 ± 7.23 |
| FedDPA | 73.27 ± 0.13 | 71.52 ± 0.86 | 71.49 ± 0.62 | 1.74 ± 0.99 |
| FedIT | 72.41 ± 2.14 | 14.22 ± 5.67 | 14.75 ± 5.79 | 58.18 ± 5.94 |
| GLoRA | 71.63 ± 4.07 | 3.36 ± 1.78 | 6.09 ± 3.43 | 68.27 ± 4.65 |
| FedLocal | 70.53 ± 0.34 | 68.01 ± 0.62 | 68.55 ± 0.50 | 2.52 ± 0.88 |
| FedP2EFT | 70.12 ± 0.96 | 66.69 ± 0.60 | 67.34 ± 1.09 | 3.43 ± 1.53 |

Table 1(a) reports means and sample standard deviations across three runs. Best is the peak in each run, Final is the last round, Last-5 averages the last five rounds, and Drop is Best minus Final.

**Release scope.** These are the original paper results. This implementation clears residual gradients at each client entry and has not been rerun at paper scale. Original data partitions and run seeds are not bundled.

## Run the eight-client example

Use Python 3.10 or 3.11 with a CUDA GPU and an accessible Llama 2 checkpoint. Run these commands from the repository root in Bash.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Provide a model and eight public NLP datasets formatted as instruction–response pairs following the FLAN approach, one task per client. Each client needs a training file named `client_<id>.json` and an evaluation file named `test_<id>.json`. Use IDs 0 through 7 in this order: sentiment analysis, natural language inference, text classification, commonsense reasoning, paraphrase detection, structure-to-text generation, multiple-choice question answering (OpenBookQA), and coreference resolution. The training script uses the legacy label `Reading Comprehension` for client 6 in its CSV output.

Each file contains a nonempty JSON array of input/output pairs. For example:

```json
[{"input":"Classify the sentiment: I loved this movie.","output":"positive"}]
```

Choose two unsigned 32-bit integers. Keep the projection seed fixed across clients and rounds. To compare optimization runs, change only the optimization seed and use a fresh output directory.

```bash
read -rp "Model directory or Hugging Face model ID: " FED_MODEL
read -rp "Directory containing the client files: " FED_DATA
read -rp "Optimization seed: " FED_OPT_SEED
read -rp "Projection seed: " FED_PROJECTION_SEED
export FED_MODEL FED_DATA FED_OPT_SEED FED_PROJECTION_SEED
export FED_OUTPUT_DIR="outputs/run-$(date +%s)"
python code/main_hydra.py
```

## Training and evaluation

The [example configuration](configs/hydra_llama2_flan.yaml) uses 20 rounds, full participation, five local epochs, a batch size of two, and eight accumulation steps. Each branch reconstructs rank-eight factors for the query and value projections. The shared and private vectors each contain 520,000 parameters. Only the shared gate-vector product is uploaded. The anchor coefficient is 0.01.

The simulator evaluates each active client after local training and before aggregation. It uses up to the first 100 evaluation examples per client, generates up to 50 new tokens, and reports unigram F1 averaged equally across evaluated clients. The provided configuration covers the HyDRA method on eight clients. Model weights, data partitions, and baseline implementations are external to this repository.

## Outputs

- `summary_table.csv` contains task scores and the round average.
- `experiment_results.csv` contains client measurements.
- `checkpoint_round*.pt` stores the shared vector. The simulator keeps private parameters separately in `local_states/`.
- `run_metadata.json` records your runtime settings, including your chosen seeds.

Use a new output directory for each independent experiment. Reusing a directory resumes from its latest round checkpoint and reads the stored client states. Keep all generated files local.

## Implementation

- [Round orchestration](code/main_hydra.py)
- [Local objective and upload](code/federated/client_dual_mix.py)
- [Weighted aggregation](code/federated/server.py)
- [Gated forward pass](code/models/llama_wrapper_dual_mix.py)
- [Fixed projection](code/subspace/projection.py)

## Citation

Pre-publication BibTeX for the accepted paper:

```bibtex
@inproceedings{wu2027hydra,
  title = {Equivalent Factorizations, Different Aggregates: Coordinate-Aligned Federated {PEFT}},
  author = {Wu, Qicen and Song, Meina and Chen, Wen and Zhu, Han and Wu, Jian and Zhu, Yifan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## License

[Apache License 2.0](LICENSE)
