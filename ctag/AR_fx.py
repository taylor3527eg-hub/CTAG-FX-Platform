import os
import sys
import glob
import shutil
import subprocess
import csv
from datetime import datetime
import torch
import json
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util

# ==========================================
# Configuration
# ==========================================
# [Security] It is recommended to keep the API key in an environment variable or a separate file instead of hardcoding it.
# If setting environment variables is difficult, you may place the string below, but be careful before uploading to GitHub.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TEXT2SYNTH_SCRIPT = os.path.join(BASE_DIR, "text2synth.py")

# 3. Load environment variables
from dotenv import load_dotenv
load_dotenv() # Load .env file if present
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# [Safety check] Verify paths exist before starting
if not os.path.exists(DATASET_DIR):
    print(f"🚨 [Error] Dataset folder not found!")
    print(f"   - Expected location: {DATASET_DIR}")
    print("   - Fix: Create a 'dataset_fx' folder in the same directory as AR_fx.py.")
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

def find_top_k_presets(queries, k=4):
    """RAG: find presets most similar to the queries."""
    # 1. Load files directly (improved robustness)
    preset_paths = load_presets_from_dir(DATASET_DIR)
    if not preset_paths:
        print("⚠️ No .yaml files found in the dataset folder.")
        return []
    
    # Use only file names (from paths) as the search corpus
    corpus = [os.path.basename(p).replace(".yaml", "").replace("_", " ") for p in preset_paths]
    
    # 2. Compute embeddings
    corpus_embeddings = rag_model.encode(corpus, convert_to_tensor=True)
    
    top_paths_indices = set() # Prevent duplicates
    
    # 3. Search for each query
    for query in queries:
        query_embedding = rag_model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
        
        # Extract top-k
        top_results = torch.topk(cos_scores, k=k)
        
        for idx in top_results.indices:
            top_paths_indices.add(int(idx))
            
    # Convert indices back to paths
    unique_paths = [preset_paths[i] for i in top_paths_indices]
    
    # If too many results are collected, trim to k (you may also shuffle for diversity)
    return unique_paths[:k]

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
    print("🎹 A&R-CTAG Orchestrator (Ultimate Integrated Mode)")
    
    # 1. Input sound description
    user_input = input("USER: Please describe the sound you want: ")
    
    # 2. Input number of genes to mix (with default handling)
    try:
        k_str = input("USER: Enter the number of genes to mix (default: 4 / enter 0 for original mode): ")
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
        mode_name = "Original Mode"
    else:
        rec_iter = 100
        mode_name = "Hybrid Mode"

    try:
        iter_str = input(f"\nUSER: Enter iteration count (iter) (press Enter for recommended {mode_name} value {rec_iter}): ")
        target_iter = rec_iter if iter_str.strip() == "" else int(iter_str)
        print(f"🔧 Iteration count set to: {target_iter}")
    except ValueError:
        target_iter = rec_iter

    # 6. Run RAG search
    if mix_count > 0:
        # Hybrid queries: user input + GPT-expanded prompts
        search_queries = [user_input] + rag_prompts
        print(f"\n[2] RAG is scanning the dataset and mixing {mix_count} genes...")
        best_paths = find_top_k_presets(search_queries, k=mix_count)
        
        if best_paths:
            print(f"   🔎 Found presets ({len(best_paths)}):")
            for p in best_paths:
                print(f"     - {os.path.basename(p)}")
    else:
        print("\n[2] Original CTAG mode selected; skipping retrieval.")
        best_paths = []

    # 7. Build command and execute
    if mix_count > 0 and best_paths:
        joined_paths = "|".join(best_paths)
        init_option = f'+init_presets="{joined_paths}"'
        mode_msg = "Hybrid Genetic Injection"
    else:
        init_option = ""
        mode_msg = "Original Random Noise Start"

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
    # subprocess.run(cmd) # Uncomment for actual execution if needed
    # Debug output
    print(" ".join(cmd))
    subprocess.run(cmd)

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
    main()
    latest_yaml = pick_latest_yaml(EXPERIMENT_ROOT)
    print("[V1] picked yaml:", latest_yaml)
    handoff_and_run(latest_yaml)
