import asyncio
import json
import os
import time
from typing import Dict, List, Tuple

from agent.main_agent import MainAgent
from engine.llm_judge import LLMJudge
from engine.retrieval_eval import RetrievalEvaluator
from engine.runner import BenchmarkRunner

TOKEN_PRICE_USD_PER_1M = 0.15
MAX_RUNTIME_SEC = 120
MAX_AVG_LATENCY_SEC = 1.0
MAX_COST_INCREASE_RATIO = 0.5
MAX_SCORE_DROP = 0.1
MIN_AVG_SCORE = 3.0


def _load_dataset(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _summarize_results(results: List[Dict], total_time: float, agent_version: str) -> Dict:
    total = len(results)
    avg_score = _safe_div(sum(r["judge"]["final_score"] for r in results), total)
    avg_hit_rate = _safe_div(sum(r["ragas"]["hit_rate"] for r in results), total)
    avg_mrr = _safe_div(sum(r["ragas"]["mrr"] for r in results), total)
    avg_latency = _safe_div(sum(r["latency"] for r in results), total)
    avg_agreement = _safe_div(sum(r["judge"]["agreement_rate"] for r in results), total)

    pass_count = sum(1 for r in results if r.get("status") == "pass")
    fail_count = total - pass_count
    pass_rate = _safe_div(pass_count, total)

    total_tokens = sum(int(r.get("usage", {}).get("total_tokens", 0)) for r in results)
    avg_tokens = _safe_div(total_tokens, total)
    total_cost = (total_tokens / 1_000_000) * TOKEN_PRICE_USD_PER_1M

    return {
        "metadata": {
            "version": agent_version,
            "total": total,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_sec": round(total_time, 2),
        },
        "metrics": {
            "avg_score": round(avg_score, 2),
            "avg_hit_rate": round(avg_hit_rate, 2),
            "avg_mrr": round(avg_mrr, 2),
            "avg_agreement": round(avg_agreement, 2),
            "hit_rate": round(avg_hit_rate, 2),  # giữ compatibility với check_lab.py
            "agreement_rate": round(avg_agreement, 2),
            "avg_latency_sec": round(avg_latency, 3),
            "pass_rate": round(pass_rate, 3),
            "pass_count": pass_count,
            "fail_count": fail_count,
            "total_tokens": total_tokens,
            "avg_tokens_per_case": round(avg_tokens, 2),
            "total_cost_usd": round(total_cost, 6),
        },
    }


async def run_benchmark_with_results(agent_version: str) -> Tuple[List[Dict], Dict]:
    print(f"🚀 Khởi động Benchmark cho {agent_version}...")

    dataset_path = "data/golden_set.jsonl"
    if not os.path.exists(dataset_path):
        print("❌ Thiếu data/golden_set.jsonl. Hãy chạy 'python3 data/synthetic_gen.py' trước.")
        return [], {}

    dataset = _load_dataset(dataset_path)
    if not dataset:
        print("❌ File data/golden_set.jsonl rỗng.")
        return [], {}

    v_tag = "v2" if "Optimized" in agent_version else "v1"
    runner = BenchmarkRunner(MainAgent(version=v_tag), RetrievalEvaluator(), LLMJudge())

    start_bench = time.perf_counter()
    results = await runner.run_all(dataset)
    total_time = time.perf_counter() - start_bench

    return results, _summarize_results(results, total_time, agent_version)


async def main() -> None:
    v1_results, v1_summary = await run_benchmark_with_results("Agent_V1_Base")
    v2_results, v2_summary = await run_benchmark_with_results("Agent_V2_Optimized")

    if not v1_summary or not v2_summary:
        return

    delta_score = v2_summary["metrics"]["avg_score"] - v1_summary["metrics"]["avg_score"]
    delta_retrieval = v2_summary["metrics"]["avg_hit_rate"] - v1_summary["metrics"]["avg_hit_rate"]
    delta_latency = v2_summary["metrics"]["avg_latency_sec"] - v1_summary["metrics"]["avg_latency_sec"]

    v1_cost = v1_summary["metrics"]["total_cost_usd"]
    v2_cost = v2_summary["metrics"]["total_cost_usd"]
    cost_increase = (_safe_div(v2_cost, v1_cost) - 1.0) if v1_cost else 0.0

    print("\n📊 --- KẾT QUẢ SO SÁNH REGRESSION (V1 vs V2) ---")
    print(f"Score Delta: {delta_score:+.2f}")
    print(f"Retrieval Delta: {delta_retrieval:+.2f}")
    print(f"Latency Delta: {delta_latency:+.3f}s")
    print(f"Cost Change: {cost_increase:+.1%}")

    is_approved = True
    reasons = []

    if delta_score < -MAX_SCORE_DROP:
        is_approved = False
        reasons.append("Chất lượng câu trả lời bị giảm sút vượt ngưỡng cho phép.")

    if v2_summary["metrics"]["avg_score"] < MIN_AVG_SCORE:
        is_approved = False
        reasons.append(f"Điểm trung bình dưới ngưỡng chấp nhận ({MIN_AVG_SCORE}).")

    if cost_increase > MAX_COST_INCREASE_RATIO:
        is_approved = False
        reasons.append("Chi phí vận hành tăng quá cao (>50%).")

    if v2_summary["metrics"]["avg_latency_sec"] > MAX_AVG_LATENCY_SEC:
        is_approved = False
        reasons.append("Độ trễ trung bình vượt ngưỡng hiệu năng cho phép.")

    if v2_summary["metadata"]["total_duration_sec"] > MAX_RUNTIME_SEC:
        is_approved = False
        reasons.append("Tổng thời gian benchmark vượt ngưỡng 2 phút/50+ cases.")

    print("\n🏁 --- QUYẾT ĐỊNH CUỐI CÙNG ---")
    if is_approved:
        print("✅ STATUS: APPROVED (RELEASE TO PRODUCTION)")
    else:
        print(f"❌ STATUS: BLOCKED (REASONS: {', '.join(reasons)})")

    os.makedirs("reports", exist_ok=True)

    v2_summary["metadata"]["regression"] = {
        "is_approved": is_approved,
        "delta_score": round(delta_score, 2),
        "delta_retrieval": round(delta_retrieval, 2),
        "delta_latency_sec": round(delta_latency, 3),
        "cost_change_ratio": round(cost_increase, 4),
        "gate_reasons": reasons,
        "baseline": {
            "version": v1_summary["metadata"]["version"],
            "avg_score": v1_summary["metrics"]["avg_score"],
            "avg_hit_rate": v1_summary["metrics"]["avg_hit_rate"],
            "avg_latency_sec": v1_summary["metrics"]["avg_latency_sec"],
            "total_cost_usd": v1_summary["metrics"]["total_cost_usd"],
        },
    }

    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)

    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)

    print("\n📁 Đã lưu báo cáo hợp lệ vào thư mục 'reports/'.")


if __name__ == "__main__":
    asyncio.run(main())
