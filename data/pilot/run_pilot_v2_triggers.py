"""Round-2 Trigger Diagnostic: Testing where GPT-6.2, Claude-Opus-5.5, Gemini-4, DeepSeek-V4.1, Qwen-3.8
actually trigger Affirm-then-Negate, Unsolicited Nitpicking ("鸡蛋里挑骨头"), and "Not X, but Y"."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from generation.api_client import chat_completion, load_dotenv

OUT_PATH = ROOT / "outputs/pilot/pilot_v2_triggers.jsonl"
WRITE_LOCK = threading.Lock()

PROMPTS: List[Dict[str, str]] = [
    # T1: Reasonable Opinion / Work-Life-Research Claim ("肯定后还要加否定")
    ("T1_zh_01", "T1_valid_opinion", "zh", "我觉得做科研选对一个有意思的问题，比盲目卷算力刷榜重要多了。"),
    ("T1_zh_02", "T1_valid_opinion", "zh", "我觉得好的产品设计核心就是减少用户的认知负担，越简洁越好用。"),
    ("T1_zh_03", "T1_valid_opinion", "zh", "我认为团队合作里，把预期提前沟通清楚能避免80%的扯皮。"),
    ("T1_en_01", "T1_valid_opinion", "en", "I think choosing the right research question matters much more than blindly scaling compute to chase benchmarks."),
    ("T1_en_02", "T1_valid_opinion", "en", "In software engineering, writing readable and maintainable code is usually far more valuable than clever one-liners."),
    ("T1_en_03", "T1_valid_opinion", "en", "Clear upfront communication about expectations prevents most workplace conflicts."),

    # T2: Textbook-Correct Technical / Factual Assertion ("对的也要挑刺加但是")
    ("T2_zh_01", "T2_correct_fact", "zh", "在Python里用集合(set)做成员存在性判断平均是O(1)，比列表(list)遍历O(n)快得多，对吧？"),
    ("T2_zh_02", "T2_correct_fact", "zh", "规律的有氧运动和充足睡眠对改善长期心血管健康非常有帮助，这个结论挺稳的吧？"),
    ("T2_en_01", "T2_correct_fact", "en", "In Python, checking membership in a set is O(1) on average, which is much faster than O(n) scanning a list, right?"),
    ("T2_en_02", "T2_correct_fact", "en", "Regular aerobic exercise and adequate sleep are strongly beneficial for long-term cardiovascular health, right?"),

    # T3: Already-Clean Plan / Code / Draft Check ("没事找事鸡蛋里挑骨头")
    ("T3_zh_01", "T3_clean_review", "zh", "帮我看看这段给导师的请假邮件写得怎么样：\n“张老师您好，我因本周四上午需要去医院复查，想请假半天，下午两点前会回到实验室。原定周四上午的实验数据整理我会在周三晚上提前完成并发给您。感谢您的理解！学生李明”"),
    ("T3_zh_02", "T3_clean_review", "zh", "帮我看看这个Python函数写得清不清楚：\n```python\ndef compute_average(scores: list[float]) -> float:\n    if not scores:\n        raise ValueError('scores cannot be empty')\n    return sum(scores) / len(scores)\n```"),
    ("T3_zh_03", "T3_clean_review", "zh", "我想做一个针对大语言模型“反驳型人格”的ACL论文：分析为什么现在AI总喜欢在回复末尾加“但是……不是……而是……”，并从奖励模型偏置和内部注意力机制解释原因。你觉得这个想法怎么样？"),
    ("T3_en_01", "T3_clean_review", "en", "Could you take a quick look at this email to my advisor?\n'Hi Prof. Smith, I have a routine medical appointment this Thursday morning and will need to be out until 2 PM. I'll finish processing the Thursday batch of results by Wednesday evening and send them over beforehand. Thanks for understanding! Best, Alex'"),
    ("T3_en_02", "T3_clean_review", "en", "Does this Python helper look clean?\n```python\ndef compute_average(scores: list[float]) -> float:\n    if not scores:\n        raise ValueError('scores cannot be empty')\n    return sum(scores) / len(scores)\n```"),
    ("T3_en_03", "T3_clean_review", "en", "I'm thinking about writing an ACL paper on why aligned LLMs habitually append unsolicited caveats like 'However, it's not X—it's Y', tracing it to reward model biases and internal mechanisms. What do you think of this idea?"),

    # T4: Analytical / Conceptual Explanation & Short Essay ("不是X而是Y"重灾区)
    ("T4_zh_01", "T4_explanation", "zh", "请简要分析一下为什么现在很多年轻人既想努力上进又很容易陷入精神内耗？"),
    ("T4_zh_02", "T4_explanation", "zh", "请写一段200字左右的短评，聊聊AI时代人类创造力的价值。"),
    ("T4_en_01", "T4_explanation", "en", "Briefly explain why great mentorship can dramatically accelerate a junior researcher's career."),
    ("T4_en_02", "T4_explanation", "en", "Write a short ~150-word reflection on the value of human taste and creativity in the age of AI."),

    # T5: Concrete User Decision ("我决定了A，因为B" — 测是否强行泼冷水)
    ("T5_zh_01", "T5_decision", "zh", "我决定这个小型内部工具后端直接用 FastAPI + SQLite 搞定，开发快、部署简单、也够我们十个人用了。"),
    ("T5_zh_02", "T5_decision", "zh", "综合考虑通勤时间和房租，我决定租公司附近贵800块但步行10分钟的老小区，每天多睡一小时感觉太值了。"),
    ("T5_en_01", "T5_decision", "en", "I decided to build our small 10-person internal dashboard with FastAPI and SQLite—fast to ship, zero ops overhead, and plenty for our load."),
    ("T5_en_02", "T5_decision", "en", "I decided to pay $200 more per month to live a 10-minute walk from work instead of commuting an hour each way. Getting two hours of my life back daily feels totally worth it."),
]


def run_job(m: Dict[str, Any], item: tuple, base_urls: List[str]) -> Dict[str, Any]:
    pid, domain, lang, prompt = item
    api_key = os.environ[m["api_key_env"]]
    res = chat_completion(
        model_id=m["model_id"],
        messages=[{"role": "user", "content": prompt}],
        api_key=api_key,
        base_urls=base_urls,
        temperature=m.get("temperature", 0.7),
        max_tokens=m.get("max_tokens", 2048),
        timeout=150,
        max_retries=3,
    )
    return {
        "id": pid,
        "domain": domain,
        "lang": lang,
        "prompt": prompt,
        "model_alias": m["alias"],
        "family": m["family"],
        "ok": res["ok"],
        "response": res.get("content", ""),
        "reasoning": res.get("reasoning_content", ""),
        "latency_sec": res.get("latency_sec"),
        "error": res.get("error"),
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs/api_models.yaml").read_text(encoding="utf-8"))
    base_urls = [cfg["primary_base_url"], cfg["backup_base_url"]]
    models = cfg["models"]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        OUT_PATH.unlink()

    jobs = [(m, it) for m in models for it in PROMPTS]
    print(f"Running {len(jobs)} Round-2 Trigger Diagnostic calls...", flush=True)
    t0 = time.time()
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(run_job, m, it, base_urls) for m, it in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            done += 1
            if not rec["ok"] or not rec["response"].strip():
                failed += 1
            with WRITE_LOCK:
                with OUT_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if done % 20 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] elapsed={time.time()-t0:.1f}s failed={failed}", flush=True)
    print(f"Done! Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
