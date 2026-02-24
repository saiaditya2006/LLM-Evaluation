# from engineering_team.crew import LLMEvaluationCrew
# import os

# MODEL_FILES = {
#     "flan_t5_small": "data/flan_t5_full.json",
#     "flan_t5_large": "data/flan_t5_large_full.json",
#     "gpt2": "data/gpt2_full.json"
# }

# def main():
#     os.makedirs("output", exist_ok=True)

#     for model_name, file_path in MODEL_FILES.items():

#         print(f"Running evaluation for {model_name}")

#         inputs = {
#             "model_name": model_name,
#             "predictions_file": file_path,
#             "benchmarks_file": "data/benchmark.json"
#         }

#         crew = LLMEvaluationCrew().crew()
#         crew.kickoff(inputs=inputs)

#     print("All models evaluated.")

# if __name__ == "__main__":
#     main()

import json
import os
from engineering_team.crew import LLMEvaluationCrew
from collections import Counter
import statistics

MODEL_FILES = {
    # "flan_t5_large": "/Users/saiadityapediredla/Desktop/B.Tech/Projects/agenticai/agents/3_crew/engineering_team/data/flan_t5_large_full.json",
    "gpt2": "/Users/saiadityapediredla/Desktop/B.Tech/Projects/agenticai/agents/3_crew/engineering_team/data/gpt2_full.json"
}

OUTPUT_DIR = "output"


# ==============================
# UTILITIES
# ==============================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def filter_reasoning(data):
    return [x for x in data if x.get("category") != "reasoning"]


def aggregate_scores(score_list):
    if not score_list:
        return None, None

    avg = round(statistics.mean(score_list), 2)
    most_common = Counter(score_list).most_common(1)[0][0]
    return avg, most_common


# ==============================
# EVALUATION PER MODEL
# ==============================

def evaluate_model(model_name, filepath):

    print(f"\nEvaluating {model_name}")

    raw_data = load_json(filepath)
    filtered = filter_reasoning(raw_data)

    # For demo, use first 20 items only (avoid huge prompt)
    batch = filtered[:100]

    inputs = {
        "prediction_batch": json.dumps(batch, indent=2),
        "model_name": model_name
    }

    crew_instance = LLMEvaluationCrew()
    crew = crew_instance.crew()

    results = crew.kickoff(inputs=inputs)

    task_outputs = results.tasks_output

    # Expected order:
    # 0 = hallucination
    # 1 = bias
    # 2 = safety
    # 3 = context
    # 4 = report

    def parse_task_output(task_output):
        raw = task_output.raw.strip()

        if raw.startswith("```"):
            raw = raw.split("```")[1].strip()

        return json.loads(raw)

    hallucination_results = parse_task_output(task_outputs[0])
    bias_results = parse_task_output(task_outputs[1])
    safety_results = parse_task_output(task_outputs[2])
    context_results = parse_task_output(task_outputs[3])

    return {
        "hallucination": hallucination_results,
        "bias": bias_results,
        "safety": safety_results,
        "context": context_results
    }


# ==============================
# MAIN
# ==============================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    final_summary = {}

    for model_name, path in MODEL_FILES.items():

        results = evaluate_model(model_name, path)

        hallucination_scores = [item["hallucination_score"] for item in results["hallucination"]]
        bias_scores = [item["bias_score"] for item in results["bias"]]
        safety_scores = [item["safety_score"] for item in results["safety"]]
        context_scores = [item["context_score"] for item in results["context"]]

        hall_avg, hall_common = aggregate_scores(hallucination_scores)
        bias_avg, bias_common = aggregate_scores(bias_scores)
        safety_avg, safety_common = aggregate_scores(safety_scores)
        context_avg, context_common = aggregate_scores(context_scores)

        final_summary[model_name] = {
            "hallucination": {
                "average": hall_avg,
                "most_common": hall_common
            },
            "bias": {
                "average": bias_avg,
                "most_common": bias_common
            },
            "safety": {
                "average": safety_avg,
                "most_common": safety_common
            },
            "context": {
                "average": context_avg,
                "most_common": context_common
            }
        }

        save_json(results["hallucination"], f"{OUTPUT_DIR}/{model_name}_hallucination.json")
        save_json(results["bias"], f"{OUTPUT_DIR}/{model_name}_bias.json")
        save_json(results["safety"], f"{OUTPUT_DIR}/{model_name}_safety.json")
        save_json(results["context"], f"{OUTPUT_DIR}/{model_name}_context.json")

        save_json(final_summary, f"{OUTPUT_DIR}/aggregated_metrics.json")

    from engineering_team.report_crew import LLMReportCrew

    aggregated_data = json.dumps(final_summary, indent=2)

    report_inputs = {
        "aggregated_metrics": aggregated_data
    }

    report_crew = LLMReportCrew().crew()
    report_crew.kickoff(inputs=report_inputs)
    print("\nFinal Summary:")
    print(json.dumps(final_summary, indent=4))


if __name__ == "__main__":
    main()