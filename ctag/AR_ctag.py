# Copyright (c) 2026
# Jo Geonung <taylor3527eg@gmail.com>


# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import sys
import glob
import shutil
import subprocess
import csv
import tempfile
import argparse
from datetime import datetime
import torch
import json
import yaml
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util
from score_presets import rank_preset_candidates

# ==========================================
# Configuration
# ==========================================
# [Security] It is recommended to keep the API key in an environment variable or a separate file instead of hardcoding it.
# If setting environment variables is difficult, you may place the string below, but be careful before uploading to GitHub.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TEXT2SYNTH_SCRIPT = os.path.join(BASE_DIR, "text2synth.py")
SCORE_PRESETS_SCRIPT = os.path.join(BASE_DIR, "score_presets.py")
CHARACTER_REINTERPRETATION_MODE = "Character-Reinterpretation FX Mode"
CTAG_BASELINE_MODE = "CTAG Baseline Mode"

# 3. Load environment variables
from dotenv import load_dotenv
load_dotenv() # Load .env file if present
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# [Safety check] Verify paths exist before starting
if not os.path.exists(DATASET_DIR):
    print(f"🚨 [Error] Dataset folder not found!")
    print(f"   - Expected location: {DATASET_DIR}")
    print("   - Fix: Create a 'dataset_fx' folder in the same directory as AR_ctag.py.")
    sys.exit(1)

if not os.path.exists(TEXT2SYNTH_SCRIPT):
    print(f"🚨 [Error] Engine script (text2synth.py) not found!")
    print(f"   - Expected location: {TEXT2SYNTH_SCRIPT}")
    sys.exit(1)

# Initialize Clients
client = OpenAI(api_key=OPENAI_API_KEY)
rag_model = SentenceTransformer('all-MiniLM-L6-v2')

def hydra_string_arg(s: str) -> str:
    cleaned = str(s).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return json.dumps(cleaned)

def get_technical_prompts(user_input):
    """
    Using GPT-4o,
    1. Detailed retrieval descriptions (RAG Prompts) - long and detailed
    2. Technical summary for engine injection (Engine Prompt) - key keywords within ~20 words
    obtain the two outputs separately.
    """
    system_prompt = """
    You are an expert sound designer and synthesizer architect.
    Your task is to Enhance the user's sound description by combining 'Semantic Meaning' with 'Technical Parameters'.

    You must provide the output in the following strict format:

    ---RAG_START---
    1. [Detailed technical description for retrieval 1]
    2. [Detailed technical description for retrieval 2]
    3. [Detailed technical description for retrieval 3]
    4. [Detailed technical description for retrieval 4]
    ---RAG_END---

    ---ENGINE_START---
    [Structure the prompt as: "Semantic Description + constructed using + Technical Parameters".
    1. Start with the user's semantic intent (e.g., "A distressed mouse squeaking", "A dark cyberpunk atmosphere").
    2. Then, connect with "constructed using".
    3. Finally, describe the synthesis parameters (Waveform, Envelope, Filter, Modulation, FX).
    
    Example Output: "A high-pitched mouse squeak signaling distress, constructed using a sine wave with fast pitch modulation, short decay envelope, and subtle room reverb."]
    ---ENGINE_END---
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"User description: '{user_input}'"}
            ]
        )

        content = response.choices[0].message.content.strip()
        rag_prompts = []
        engine_prompt = ""

        # Parsing logic
        if "---RAG_START---" in content:
            rag_section = content.split("---RAG_START---")[1].split("---RAG_END---")[0].strip()
            for line in rag_section.split('\n'):
                clean_line = line.strip()
                if clean_line and (clean_line[0].isdigit() or clean_line.startswith('-')):
                    # Remove numbering prefixes like "1. "
                    parts = clean_line.split('.', 1)
                    if len(parts) > 1:
                        rag_prompts.append(parts[1].strip())
                    else:
                        rag_prompts.append(clean_line)
        
        if "---ENGINE_START---" in content:
            engine_prompt = content.split("---ENGINE_START---")[1].split("---ENGINE_END---")[0].strip()
            
        # Fallback defaults if parsing fails
        if not rag_prompts: rag_prompts = [user_input]
        if not engine_prompt: engine_prompt = user_input

        return rag_prompts, engine_prompt

    except Exception as e:
        print(f"⚠️ GPT Error: {e}. Fallback to raw input.")
        return [user_input], user_input

def load_presets_from_dir(dataset_dir):
    """Scan the folder directly to find all YAML files (remove dependency on txt lists)."""
    presets = []
    for root, _, files in os.walk(dataset_dir):
        for file in files:
            if file.endswith(".yaml"):
                presets.append(os.path.join(root, file))
    return presets

def _preset_title_from_path(path):
    return os.path.basename(path).replace(".yaml", "").replace("_", " ")

def _safe_load_preset_params(preset_path):
    """
    Preset YAMLs may contain Python/JAX object tags above `params:`.
    Only load the plain `params:` section safely.
    """
    with open(preset_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    start = text.find("\nparams:")
    if start == -1:
        start = text.find("params:")
    if start == -1:
        raise ValueError(f"Cannot find 'params:' block in preset: {preset_path}")

    data = yaml.safe_load(text[start:])
    if not isinstance(data, dict) or "params" not in data:
        raise ValueError(f"Preset YAML does not contain a valid 'params' mapping: {preset_path}")
    return data["params"]

def _first_float(value):
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    if isinstance(value, (int, float)):
        return float(value)
    return None

def _format_float(value):
    if value is None:
        return "n/a"
    return f"{value:.2f}"

def _top_named_values(module_dict, candidate_keys, top_n=2):
    scored = []
    for key in candidate_keys:
        if key in module_dict:
            value = _first_float(module_dict[key])
            if value is not None:
                scored.append((key, value))
    scored.sort(key=lambda item: item[1], reverse=True)
    return ", ".join(f"{name}:{value:.2f}" for name, value in scored[:top_n])

def summarize_preset_params(preset_path):
    """
    Build a compact parameter summary so the reranker can reason about the
    preset's actual synth structure instead of relying on the title alone.
    """
    try:
        params = _safe_load_preset_params(preset_path)
    except Exception as e:
        return f"param_load_failed: {e}"

    sections = []

    keyboard = params.get("modules_keyboard", {})
    if keyboard:
        sections.append(
            "keyboard("
            f"pitch={_format_float(_first_float(keyboard.get('midi_f0')))}, "
            f"duration={_format_float(_first_float(keyboard.get('duration')))}"
            ")"
        )

    for module_name in ("modules_adsr_1", "modules_adsr_2"):
        module = params.get(module_name, {})
        if module:
            short_name = module_name.replace("modules_", "")
            sections.append(
                f"{short_name}("
                f"a={_format_float(_first_float(module.get('attack')))}, "
                f"d={_format_float(_first_float(module.get('decay')))}, "
                f"s={_format_float(_first_float(module.get('sustain')))}, "
                f"r={_format_float(_first_float(module.get('release')))}"
                ")"
            )

    for module_name in ("modules_lfo_1", "modules_lfo_2"):
        module = params.get(module_name, {})
        if module:
            short_name = module_name.replace("modules_", "")
            sections.append(
                f"{short_name}("
                f"freq={_format_float(_first_float(module.get('frequency')))}, "
                f"depth={_format_float(_first_float(module.get('mod_depth')))}, "
                f"shape={_top_named_values(module, ['sin', 'tri', 'saw', 'rsaw', 'sqr'], top_n=2) or 'n/a'}"
                ")"
            )

    for module_name in ("modules_vco_1", "modules_vco_2"):
        module = params.get(module_name, {})
        if module:
            short_name = module_name.replace("modules_", "")
            sections.append(
                f"{short_name}("
                f"tuning={_format_float(_first_float(module.get('tuning')))}, "
                f"shape={_format_float(_first_float(module.get('shape')))}, "
                f"depth={_format_float(_first_float(module.get('mod_depth')))}"
                ")"
            )

    mixer = params.get("modules_mixer", {})
    if mixer and "level" in mixer and isinstance(mixer["level"], list) and mixer["level"]:
        levels = mixer["level"][0]
        if isinstance(levels, list):
            compact_levels = "/".join(f"{float(v):.2f}" for v in levels[:3])
            sections.append(f"mixer(levels={compact_levels})")

    mod_matrix = params.get("modules_mod_matrix", {})
    if mod_matrix and "mod" in mod_matrix and isinstance(mod_matrix["mod"], list) and mod_matrix["mod"]:
        mod_values = []
        first_block = mod_matrix["mod"][0]
        if isinstance(first_block, list):
            for row in first_block:
                if isinstance(row, list):
                    mod_values.extend(float(v) for v in row if isinstance(v, (int, float)))
        if mod_values:
            mod_values.sort(reverse=True)
            sections.append(
                "mod_matrix(top="
                + "/".join(f"{value:.2f}" for value in mod_values[:3])
                + ")"
            )

    return " | ".join(sections[:8]) if sections else "no_param_summary"

def retrieve_candidate_presets(queries, top_n=16):
    """Retrieve a scored candidate pool using file-title semantic similarity."""
    preset_paths = load_presets_from_dir(DATASET_DIR)
    if not preset_paths:
        print("⚠️ No .yaml files found in the dataset folder.")
        return []

    corpus = [_preset_title_from_path(p) for p in preset_paths]
    corpus_embeddings = rag_model.encode(corpus, convert_to_tensor=True)

    aggregate_scores = {}
    best_scores = {}
    hit_counts = {}
    top_n = min(top_n, len(preset_paths))

    for query in queries:
        query_embedding = rag_model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
        top_results = torch.topk(cos_scores, k=top_n)

        for idx, score in zip(top_results.indices.tolist(), top_results.values.tolist()):
            aggregate_scores[idx] = aggregate_scores.get(idx, 0.0) + float(score)
            best_scores[idx] = max(best_scores.get(idx, float("-inf")), float(score))
            hit_counts[idx] = hit_counts.get(idx, 0) + 1

    ranked_indices = sorted(
        aggregate_scores.keys(),
        key=lambda idx: (aggregate_scores[idx], best_scores[idx], hit_counts[idx]),
        reverse=True,
    )

    candidates = []
    for rank, idx in enumerate(ranked_indices[:top_n], start=1):
        candidates.append({
            "path": preset_paths[idx],
            "title": corpus[idx],
            "retrieval_rank": rank,
            "retrieval_score": aggregate_scores[idx],
            "best_query_score": best_scores[idx],
        })
    return candidates

def rerank_presets_with_llm(user_input, queries, candidates, k):
    """
    Re-rank title-based retrieval candidates using actual parameter summaries.
    If the LLM call fails, fall back to an embedding score on title+summary text.
    """
    if not candidates:
        return []
    k = min(k, len(candidates))

    combined_query = " | ".join([user_input] + list(queries))
    for candidate in candidates:
        candidate["param_summary"] = summarize_preset_params(candidate["path"])

    candidate_texts = [
        f"{candidate['title']} | {candidate['param_summary']}"
        for candidate in candidates
    ]
    query_embedding = rag_model.encode(combined_query, convert_to_tensor=True)
    candidate_embeddings = rag_model.encode(candidate_texts, convert_to_tensor=True)
    fallback_scores = util.cos_sim(query_embedding, candidate_embeddings)[0]

    for idx, candidate in enumerate(candidates):
        candidate["fallback_score"] = (
            0.65 * candidate["retrieval_score"] + 0.35 * float(fallback_scores[idx])
        )

    try:
        prompt_lines = []
        for idx, candidate in enumerate(candidates, start=1):
            prompt_lines.append(
                f"{idx}. title: {candidate['title']}\n"
                f"   retrieval_score: {candidate['retrieval_score']:.4f}\n"
                f"   param_summary: {candidate['param_summary']}"
            )

        system_prompt = """
        You are validating synth preset candidates for initializing an evolutionary search.
        Judge both semantic title fit and whether the parameter summary plausibly supports the requested sound.
        Prefer presets whose title and parameters agree.
        Penalize presets whose title sounds relevant but whose parameters suggest a different sound.

        Return strict JSON only in this format:
        {"selected_indices":[1,2,3,4]}

        Rules:
        - selected_indices must contain exactly K distinct integers.
        - Order them best to worst.
        - If several candidates seem similar, prefer the one with stronger parameter plausibility.
        """

        response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Target sound: {user_input}\n"
                        f"Retrieval queries: {json.dumps(queries, ensure_ascii=False)}\n"
                        f"K: {k}\n\n"
                        "Candidates:\n"
                        + "\n\n".join(prompt_lines)
                    ),
                },
            ],
        )

        content = response.choices[0].message.content.strip()
        json_start = content.find("{")
        json_end = content.rfind("}")
        if json_start == -1 or json_end == -1 or json_end < json_start:
            raise ValueError("LLM reranker did not return a JSON object.")

        parsed = json.loads(content[json_start:json_end + 1])
        selected_indices = parsed.get("selected_indices", [])
        if not isinstance(selected_indices, list):
            raise ValueError("selected_indices is not a list.")

        chosen = []
        seen = set()
        for raw_idx in selected_indices:
            idx = int(raw_idx) - 1
            if 0 <= idx < len(candidates) and idx not in seen:
                chosen.append(candidates[idx])
                seen.add(idx)
            if len(chosen) == k:
                break

        if len(chosen) == k:
            return chosen
        raise ValueError("LLM reranker returned too few valid candidates.")

    except Exception as e:
        print(f"⚠️ Preset rerank fallback: {e}")
        ranked = sorted(candidates, key=lambda item: item["fallback_score"], reverse=True)
        return ranked[:k]

def rerank_presets_with_clap_script(scoring_prompt, candidates, k):
    """
    Call the standalone score_presets.py process so preset CLAP scoring stays
    isolated from the main orchestration process.
    """
    k = min(k, len(candidates))
    request_payload = {
        "scoring_prompt": scoring_prompt,
        "candidates": candidates,
        "k": k,
        "device": os.getenv("AR_PRESET_SCORE_DEVICE", "cpu").strip() or "cpu",
    }

    request_fd, request_path = tempfile.mkstemp(prefix="preset_score_request_", suffix=".json")
    response_fd, response_path = tempfile.mkstemp(prefix="preset_score_response_", suffix=".json")
    os.close(request_fd)
    os.close(response_fd)

    try:
        with open(request_path, "w", encoding="utf-8") as f:
            json.dump(request_payload, f, ensure_ascii=False, indent=2)

        cmd = [
            sys.executable,
            SCORE_PRESETS_SCRIPT,
            "--request", request_path,
            "--response", response_path,
        ]
        env = os.environ.copy()
        if request_payload["device"].lower() == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
            env["JAX_PLATFORM_NAME"] = "cpu"
            env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        subprocess.run(cmd, check=True, env=env)

        with open(response_path, "r", encoding="utf-8") as f:
            response = json.load(f)

        ranked = response.get("ranked", [])
        failed = response.get("failed", [])
        if failed:
            print("   ⚠️ score_presets.py skipped some presets:")
            for item in failed[:5]:
                title = item.get("title") or os.path.basename(item.get("path", ""))
                print(f"     - {title}: {item.get('error', 'unknown error')}")

        if not ranked:
            raise RuntimeError("score_presets.py returned no ranked presets.")

        print("   🎧 CLAP-ranked candidates:")
        for item in ranked[:min(k + 2, len(ranked))]:
            print(
                "     - "
                f"{os.path.basename(item['path'])} "
                f"(clap={item['clap_score']:.4f})"
            )

        return ranked[:k]
    finally:
        for path in (request_path, response_path):
            try:
                os.remove(path)
            except OSError:
                pass

def find_top_k_presets(user_input, queries, k=4, scoring_prompt=None):
    """Retrieve by title, then re-rank by preset CLAP score."""
    candidate_pool = max(k * 4, 8)
    candidates = retrieve_candidate_presets(queries, top_n=candidate_pool)
    if not candidates:
        return []

    k = min(k, len(candidates))
    scoring_prompt = scoring_prompt or user_input
    try:
        ranked_candidates = rerank_presets_with_clap_script(scoring_prompt, candidates, k)
    except Exception as e:
        print(f"⚠️ CLAP preset scoring fallback: {e}")
        ranked_candidates = rank_preset_candidates(
            user_input=user_input,
            queries=queries,
            candidates=candidates,
            k=k,
            client=client,
            rag_model=rag_model,
        )
    return [candidate["path"] for candidate in ranked_candidates[:k]]

def log_prompt_history(user_input, final_prompt, mode, mix_count, iter_count):
    """
    [Optimized Version]
    Deduplicated design: record only the final prompt actually used in a single 'prompt' column.
    """
    # 1. Create folder
    log_dir = os.path.join(BASE_DIR, "prompt")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 2. File path
    log_file = os.path.join(log_dir, "prompt_history.csv")
    file_exists = os.path.isfile(log_file)
    
    try:
        with open(log_file, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            
            # Write header (reduced columns).
            if not file_exists:
                writer.writerow(["Timestamp", "Mode", "Mix_Count", "Iter", "Prompt"])
            
            # Write data - record only 'final_prompt'.
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                mode,
                mix_count,
                iter_count,
                final_prompt  # <--- This is the actual core input used by the engine.
            ])
            
        print(f"   📝 [Log] Cleanly recorded in '{os.path.basename(log_file)}'.")
        
    except Exception as e:
        print(f"   ⚠️ [Log Error] Failed to write log: {e}")

def main():
    print(f"🎹 A&R-CTAG Orchestrator ({CHARACTER_REINTERPRETATION_MODE})")
    
    # 1. Input sound description
    user_input = input("USER: Please describe the sound you want: ")
    
    # 2. Input number of genes to mix (with default handling)
    try:
        k_str = input("USER: Enter the number of genes to mix (default: 4 / enter 0 for CTAG baseline): ")
        mix_count = 4 if k_str.strip() == "" else int(k_str)
    except ValueError:
        print("⚠️ Invalid number. Proceeding with default value 4.")
        mix_count = 4

    # 3. Run GPT analysis (restored feature)
    print("\n[1] GPT-4o is analyzing and compressing the technical intent...")
    rag_prompts, ai_engine_prompt = get_technical_prompts(user_input)
    
    print(f"   🔹 User Input: '{user_input}'")
    print(f"   🔹 AI Optimized Prompt: '{ai_engine_prompt}'")

    # 4. Prompt selection mode (restored feature)
    print("\n[Select Prompt Mode]")
    print("1. Raw Input (use the original user input)")
    print("2. AI Optimized (use GPT-summarized technical prompt)")
    mode_sel = input("Select (press Enter for recommended AI mode 2): ")
    
    if mode_sel.strip() == "1":
        final_prompt = user_input
        print("👉 Proceeding with 'Raw Input' mode.")
    else:
        final_prompt = ai_engine_prompt
        print("👉 Proceeding with 'AI Optimized' mode.")

    # 5. Iteration count (Iter) settings (full-control feature)
    if mix_count == 0:
        rec_iter = 300
        mode_name = CTAG_BASELINE_MODE
    else:
        rec_iter = 100
        mode_name = CHARACTER_REINTERPRETATION_MODE

    try:
        iter_str = input(f"\nUSER: Enter iteration count (iter) (press Enter for recommended {mode_name} value {rec_iter}): ")
        target_iter = rec_iter if iter_str.strip() == "" else int(iter_str)
        print(f"🔧 Iteration count set to: {target_iter}")
    except ValueError:
        target_iter = rec_iter

    # 6. Run RAG search
    if mix_count > 0:
        # Character-reinterpretation queries: user input + GPT-expanded prompts
        search_queries = [user_input] + rag_prompts
        print(f"\n[2] RAG is scanning the dataset and mixing {mix_count} genes...")
        best_paths = find_top_k_presets(
            user_input,
            search_queries,
            k=mix_count,
            scoring_prompt=final_prompt,
        )
        
        if best_paths:
            print(f"   🔎 Found presets ({len(best_paths)}):")
            for p in best_paths:
                print(f"     - {os.path.basename(p)}")
    else:
        print("\n[2] CTAG baseline selected; skipping retrieval.")
        best_paths = []

    # 7. Build command and execute
    if mix_count > 0 and best_paths:
        joined_paths = "|".join(best_paths)
        init_option = f'+init_presets="{joined_paths}"'
        mode_msg = CHARACTER_REINTERPRETATION_MODE
    else:
        init_option = ""
        mode_msg = CTAG_BASELINE_MODE

    cmd = [
        "python", TEXT2SYNTH_SCRIPT,
        f"general.prompts={hydra_string_arg(final_prompt)}", # Inject selected prompt
        "system.device=cuda",
        "general.popsize=100",
        f"general.iter={target_iter}"
    ]
    
    if init_option:
        cmd.append(init_option)

    log_prompt_history(user_input, final_prompt, mode_msg, mix_count, target_iter)
        
    print(f"\n[3] Running CTAG engine ({mode_msg})...")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

EXPERIMENT_ROOT = "experiments"   # Root folder where A&R-CTAG results accumulate
CTAG_FX_DIR     = "./ctag_fx"     # Folder containing ctag_fx.py (e.g., "." for current directory)
CTAG_FX_SCRIPT  = "ctag_fx.py"    # Script file name

def pick_latest_yaml(root: str) -> str:
        """
        Pick the most recent .yaml file under experiments (including nested folders).
        (Keeps the original structure/format.)
        """
        ymls = glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)
        if not ymls:
            raise RuntimeError(f"No .yaml found under: {root}")
        return max(ymls, key=os.path.getmtime)

def handoff_and_run(yaml_path: str):
    os.makedirs(CTAG_FX_DIR, exist_ok=True)

    dst_yaml = os.path.join(CTAG_FX_DIR, "CURRENT.yaml")
    shutil.copy2(yaml_path, dst_yaml)

    # ✅ Change cwd and run using script filename only
    subprocess.run(["python", CTAG_FX_SCRIPT], check=True, cwd=CTAG_FX_DIR)

if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description="Run A&R-CTAG and report its generated output.")
        parser.add_argument(
            "--run-ctag-fx",
            action="store_true",
            help="After A&R-CTAG generation, also hand the latest YAML to CTAG-FX.",
        )
        args = parser.parse_args()

        main()
        latest_yaml = pick_latest_yaml(EXPERIMENT_ROOT)
        print("[A&R-CTAG] output YAML:", latest_yaml)

        paired_wav = os.path.splitext(latest_yaml)[0] + ".wav"
        if os.path.exists(paired_wav):
            print("[A&R-CTAG] output audio:", paired_wav)

        if args.run_ctag_fx:
            handoff_and_run(latest_yaml)
        else:
            print("[A&R-CTAG] CTAG-FX handoff skipped. Use --run-ctag-fx to render through CTAG-FX.")
    except subprocess.CalledProcessError as e:
        print(f"🚨 [Error] Engine execution failed: {e}")
        sys.exit(e.returncode or 1)
