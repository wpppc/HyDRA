import os
import yaml
import torch
import json
import re
import csv
import time
import gc
import math
import random
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from data.dataset_tasks import GenericGenDataset, GenCollator
from data.eval_utils import compute_choice_accuracy
from models.lora_utils import extract_lora_shapes
from models.llama_wrapper_dual_mix import FedDualMixModelWrapper
from federated.client_dual_mix import FedDualMixClient
from federated.server import FedSubspaceServer

CLIENT_TASK_MAPPING = {
    0: "Sentiment Analysis", 1: "Natural Language Inference", 2: "Text Classification",
    3: "Commonsense Reasoning", 4: "Paraphrase Detection", 5: "Struct to Text",
    6: "Reading Comprehension", 7: "Coreference Resolution"
}

def configure_random_seeds(cfg):
    """Keep optimization randomness separate from the fixed projection."""
    optimization_seed = int(os.environ["FED_OPT_SEED"])
    projection_seed = int(os.environ["FED_PROJECTION_SEED"])
    if not all(0 <= n < 2**32 for n in (optimization_seed, projection_seed)):
        raise ValueError("Seeds must be unsigned 32-bit integers.")
    cfg["model"]["path"] = os.environ["FED_MODEL"]
    cfg["data"]["root"] = os.environ["FED_DATA"]
    cfg["subspace"]["seed"] = projection_seed
    cfg["_optimization_seed"] = optimization_seed

    random.seed(optimization_seed)
    np.random.seed(optimization_seed)
    torch.manual_seed(optimization_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(optimization_seed)
    print(
        f">> [Seeds] optimization={optimization_seed}, "
        f"projection={projection_seed}"
    )
    return optimization_seed, projection_seed

def select_active_clients(client_dataloaders, cfg, round_num):
    available = [cid for cid, info in enumerate(client_dataloaders) if info]
    fraction = float(cfg["federated"].get("client_fraction", 1.0))
    if not 0 < fraction <= 1:
        raise ValueError(f"client_fraction must be in (0, 1], got {fraction}")
    count = max(1, math.ceil(fraction * len(available)))
    if count == len(available):
        return available
    seed = int(cfg["_optimization_seed"]) + int(round_num)
    return sorted(random.Random(seed).sample(available, count))

def get_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        num_params = param.numel()
        if num_params == 0 and hasattr(param, "ds_numel"): num_params = param.ds_numel
        if param.__class__.__name__ == "Params4bit": num_params = num_params * 2
        all_param += num_params
        if param.requires_grad: trainable_params += num_params
    return trainable_params, all_param

def update_summary_csv(output_dir, method_name, round_num, client_scores):
    summary_file = os.path.join(output_dir, "summary_table.csv")
    task_columns = sorted(list(set(CLIENT_TASK_MAPPING.values())))
    columns = ["Method", "Round"] + task_columns + ["Average"]
    file_exists = os.path.exists(summary_file)
    row_data = {"Method": method_name, "Round": round_num, "Average": 0.0}
    total_score = 0; count = 0
    for cid, score in client_scores.items():
        task_name = CLIENT_TASK_MAPPING.get(cid, f"Client {cid}")
        row_data[task_name] = f"{score * 100:.2f}"
        total_score += score
        count += 1
    if count > 0: row_data["Average"] = f"{(total_score / count) * 100:.2f}"
    with open(summary_file, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not file_exists: writer.writeheader()
        writer.writerow(row_data)
    print(f">> [Summary] Updated {summary_file}")

def compute_rouge1(prediction, reference):
    from collections import Counter
    def get_unigrams(text): return re.findall(r'\w+', text.lower())
    pred_tokens, ref_tokens = get_unigrams(prediction), get_unigrams(reference)
    if not pred_tokens or not ref_tokens: return 0.0
    pred_counts, ref_counts = Counter(pred_tokens), Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    p, r = overlap / len(pred_tokens), overlap / len(ref_tokens)
    if p + r == 0: return 0.0
    return 2 * (p * r) / (p + r)

def main():
    global CLIENT_TASK_MAPPING
    cfg_path = os.getenv("FED_CFG", "configs/hydra_llama2_flan.yaml")
    with open(cfg_path, "r") as f: cfg = yaml.safe_load(f)
    optimization_seed, projection_seed = configure_random_seeds(cfg)
    cfg["output_dir"] = os.getenv(
        "FED_OUTPUT_DIR", cfg.get("output_dir", "outputs/hydra")
    )
    client_labels = cfg["data"].get("client_labels")
    if client_labels:
        CLIENT_TASK_MAPPING = {cid: label for cid, label in enumerate(client_labels)}
    canonical_reset_gate = 1.0
    eval_metric = cfg["eval"].get("metric", "rouge1").lower()
    metric_name = "Choice Accuracy" if eval_metric == "choice_accuracy" else "ROUGE-1"
    max_new_tokens = int(cfg["eval"].get("max_new_tokens", 50))
    
    local_state_dir = os.path.join(cfg["output_dir"], "local_states")
    os.makedirs(local_state_dir, exist_ok=True)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    metadata = {
        "optimization_seed": optimization_seed,
        "projection_seed": projection_seed,
        "rounds": int(cfg["federated"]["rounds"]),
        "client_fraction": float(cfg["federated"].get("client_fraction", 1.0)),
        "local_epochs": int(cfg["train"]["local_epochs"]),
        "base_learning_rate": float(cfg["train"]["lr"]),
        "round_lr_schedule": cfg["train"].get("round_lr_schedule", "cosine"),
        "lr_floor": float(cfg["train"].get("lr_floor", 1e-6)),
        "regularization_lambda": float(cfg["train"].get("reg_lambda", 0.01)),
        "metric": cfg["eval"].get("metric", "rouge1"),
    }
    meta_path = os.path.join(cfg["output_dir"], "run_metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as previous:
            if json.load(previous) != metadata:
                raise ValueError("Run settings changed. Choose a fresh FED_OUTPUT_DIR.")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f">> [HyDRA] Output Dir: {cfg['output_dir']}")
    print(f">> [HyDRA] Local States Dir: {local_state_dir}")

    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["path"], torch_dtype=torch_dtype, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"]); tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    for p in base.parameters(): p.requires_grad=False

    lora_shapes = extract_lora_shapes(base, cfg["lora"]["target_modules"], cfg["lora"]["r"])
    shared_model = FedDualMixModelWrapper(base, lora_shapes, cfg["subspace"]["dim"], seed=cfg["subspace"]["seed"], target_modules=cfg["lora"]["target_modules"])
    
    server = FedSubspaceServer(cfg["subspace"]["dim"])
    torch.nn.init.constant_(shared_model.gate_g, 0.1)
    server.global_theta = (shared_model.gate_g * shared_model.adapter_global.theta_s).detach().cpu().clone()

    # Stats
    full_lora_params = sum(A.numel() + B.numel() for A, B in lora_shapes.values())
    subspace_params = cfg["subspace"]["dim"]
    trainable_params, all_param = get_trainable_parameters(shared_model)
    trainable_ratio_str = f"{100 * trainable_params / all_param:.4f}%"
    print(f">> [Stats] Trainable: {trainable_params:,} ({trainable_ratio_str})")

    # CSV
    csv_path = os.path.join(cfg["output_dir"], "experiment_results.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerow(["Timestamp", "BaseModel", "Dataset", "Round", "Metric", "Value", 
                             "SubspaceParams", "FullLoRAParams", "TrainableParams", "AllParams", "TrainableRatio"])

    client_dataloaders = []
    for cid in range(cfg["data"]["num_clients"]):
        path = os.path.join(cfg["data"]["root"], f"client_{cid}.json")
        if not os.path.isfile(path): raise FileNotFoundError(path)
        ds = GenericGenDataset(path)
        col = GenCollator(tokenizer, max_len=cfg["data"]["cutoff_len"], train_on_inputs=cfg["data"]["train_on_inputs"])
        client_dataloaders.append((DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=col), col))

    rounds = cfg["federated"]["rounds"]
    start_r = 0
    
    # --- [RESUME LOGIC] ---
    cps = [int(m.group(1)) for f in os.listdir(cfg["output_dir"]) if (m:=re.match(r"checkpoint_round(\d+).pt", f))]
    if cps:
        start_r = max(cps) + 1
        ckpt_path = os.path.join(cfg["output_dir"], f"checkpoint_round{max(cps)}.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        server.global_theta = ckpt["combined_theta"]
        print(f">> [Resume] Loaded {ckpt_path}, starting from Round {start_r}")

    for r in range(start_r, rounds):
        print(f"\n=== HyDRA Round {r} ===")
        progress = r / rounds
        lr_floor = float(cfg["train"].get("lr_floor", 1e-6))
        lr = lr_floor + 0.5 * (float(cfg["train"]["lr"]) - lr_floor) * (
            1 + math.cos(progress * math.pi)
        )
        
        updates = []; sizes = []
        client_scores_round = {}
        
        active_client_ids = select_active_clients(client_dataloaders, cfg, r)
        print(f">> [Participation] round={r} clients={active_client_ids}")
        pbar = tqdm(active_client_ids, total=len(active_client_ids))
        for cid in pbar:
            info = client_dataloaders[cid]
            dl, col = info
            
            # 1. SWAP-IN
            shared_model.adapter_global.theta_s.data.copy_(server.global_theta.to(base.device) / canonical_reset_gate)
            torch.nn.init.constant_(shared_model.gate_g, canonical_reset_gate)
            
            local_path = os.path.join(local_state_dir, f"client_{cid}.pt")
            if os.path.exists(local_path):
                l_state = torch.load(local_path, map_location=base.device)
                shared_model.adapter_local.theta_s.data.copy_(l_state["theta_l"])
                shared_model.gate_l.data.copy_(l_state["gate_l"])
            else:
                torch.nn.init.normal_(shared_model.adapter_local.theta_s, std=0.01)
                torch.nn.init.constant_(shared_model.gate_l, 0.1)

            # 2. Train
            client = FedDualMixClient(
                cid, shared_model, tokenizer, dl, cfg["output_dir"],
                local_epochs=cfg["train"]["local_epochs"], lr=lr, device="cuda",
                data_collator=col, dtype=torch_dtype, batch_size=cfg["train"]["batch_size"],
                gradient_accumulation_steps=cfg["train"].get("gradient_accumulation_steps", 1),
                reg_lambda=float(cfg["train"].get("reg_lambda", 0.01)),
                canonical_reset_gate=canonical_reset_gate,
            )
            # Reg needs anchor
            client.load_state({"combined_theta": server.global_theta}) 
            
            client.train()
            
            # 3. Evaluate
            if cfg["eval"]["enabled"] and (r % cfg["eval"].get("eval_every", 1) == 0):
                t_path = os.path.join(cfg["data"]["root"], f"test_{cid}.json")
                if not os.path.isfile(t_path): raise FileNotFoundError(t_path)
                with open(t_path) as f: t_data = json.load(f)[:cfg["eval"]["max_samples"]]
                scores = []
                for ex in t_data:
                    prompt = f"### Instruction:\n{ex['input']}\n\n### Response:\n"
                    inps = tokenizer(prompt, return_tensors="pt").to(base.device)
                    with torch.no_grad():
                        out = base.generate(**inps, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
                    pred = tokenizer.decode(out[0][inps.input_ids.shape[1]:], skip_special_tokens=True).split("###")[0].strip()
                    if eval_metric == "choice_accuracy":
                        scores.append(compute_choice_accuracy(pred, ex["output"]))
                    else:
                        scores.append(compute_rouge1(pred, ex["output"]))
                avg = sum(scores)/len(scores)
                client_scores_round[cid] = avg
                
                # Log
                task_name = CLIENT_TASK_MAPPING.get(cid, f"Client {cid}")
                base_model_name = os.path.basename(cfg["model"]["path"])
                with open(csv_path, 'a', newline='') as f:
                    writer = csv.writer(f, delimiter='\t')
                    writer.writerow([
                        time.strftime("%Y/%m/%d %H:%M"), base_model_name,
                        f"HyDRA ({task_name})", r, metric_name, round(avg, 4),
                        subspace_params, full_lora_params, trainable_params, all_param, trainable_ratio_str
                    ])
                pbar.set_postfix({"Eval": f"{avg:.4f}"})
            # 4. SWAP-OUT
            torch.save({
                "theta_l": shared_model.adapter_local.theta_s.detach().cpu().clone(),
                "gate_l": shared_model.gate_l.detach().cpu().clone()
            }, local_path)
            
            updates.append(client.get_parameters()) 
            sizes.append(len(dl.dataset))
            del client; gc.collect(); torch.cuda.empty_cache()

        agg = server.aggregate(updates, sizes)
        server.global_theta = agg["combined_theta"]
        torch.save({"combined_theta": server.global_theta}, os.path.join(cfg["output_dir"], f"checkpoint_round{r}.pt"))
        
        if client_scores_round:
            update_summary_csv(cfg["output_dir"], "HyDRA", r, client_scores_round)

if __name__ == "__main__":
    main()
