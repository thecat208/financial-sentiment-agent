"""
前置领域分流 + 查询改写评测（README问题④）。

三个评测段：
- 段1 分类混淆矩阵：eval_classifier_corpus 三类语料 + eval_corpus 40条回归，
  跑 chains/query_classifier.classify_domain，输出误杀率/拦截率/库外放行率/
  分backend命中与延迟。硬验收：误杀率=0（库内金融被判闲聊直接拦截的比例）。
- 段2 阈值网格扫描：对 embedding 级判定阈值做网格遍历，输出满足
  "误杀率=0 且 库外零拦截" 约束下拦截率最高的推荐组合。
- 段3 查询改写 A/B：对第一轮检索（近30天窗口）Recall@5<1.0 的查询模拟
  retry=1 场景，A组=原查询放宽时间重试，B组=改写后重试，对比 Recall@5/MRR；
  keyword 类单独核对零回退（needs_rewrite 应跳过它们）。

运行：venv python scripts/eval_classifier.py（需先有可用的 embedding 模型与 LLM 端点）
产出：scripts/eval_results/classifier_eval_report.md + classifier_detail.json
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

# ---- 环境隔离 + 配置覆盖（必须在导入项目模块之前）----
EVAL_DIR = os.path.join(PROJECT_ROOT, "scripts", "eval_results")
DB_PATH = os.path.join(EVAL_DIR, "eval_sentiment.db")
CHROMA_DIR = os.path.join(EVAL_DIR, "eval_chroma")
os.makedirs(EVAL_DIR, exist_ok=True)
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)
if os.path.exists(CHROMA_DIR):
    import shutil
    shutil.rmtree(CHROMA_DIR)

os.environ["SQLITE_DB_PATH"] = DB_PATH
os.environ["CHROMA_PERSIST_DIR"] = CHROMA_DIR
os.environ["CHROMA_ACTIVE_POINTER"] = os.path.join(EVAL_DIR, "eval_active.json")
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from eval_classifier_corpus import CHITCHAT, FINANCIAL_COLLOQUIAL, all_items  # noqa: E402
from eval_retrieval_corpus import QUERIES, DOCS  # noqa: E402

TOPN = 10
FIN_GRID = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
CHAT_GRID = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
MARGIN_GRID = [0.03, 0.05, 0.10]


def pctl(values: list, p: float) -> float:
    vs = sorted(values)
    if not vs:
        return 0.0
    idx = min(int(len(vs) * p), len(vs) - 1)
    return vs[idx]


def metrics_for(ranked: list[str], relevant: list[str]) -> dict:
    rel = set(relevant)
    top5, top10 = ranked[:5], ranked[:TOPN]
    recall5 = len(rel.intersection(top5)) / len(rel) if rel else 0.0
    mrr = 0.0
    for i, d in enumerate(top10, start=1):
        if d in rel:
            mrr = 1.0 / i
            break
    return {"recall5": recall5, "mrr": mrr}


def build_regression_items() -> list:
    """eval_retrieval_corpus 40条标注查询并入 financial_in（回归：分流层绝不能拦它们）。"""
    return [
        {"id": f"E{i:03d}", "q": q["q"], "label": "financial_in", "sub": f"eval_{q['type']}"}
        for i, q in enumerate(QUERIES, start=1)
    ]


# ============ 段1：分类混淆矩阵 ============

def sec1_classify_all():
    from chains.query_classifier import classify_domain
    items = all_items() + build_regression_items()
    rows = []
    print(f"== 段1 分类评测（{len(items)} 条）==")
    for i, it in enumerate(items, start=1):
        t = time.perf_counter()
        res = classify_domain(it["q"])
        cost = (time.perf_counter() - t) * 1000
        rows.append({
            **it,
            "pred": res["domain"],
            "backend": res["backend"],
            "confidence": res.get("confidence"),
            "cost_ms": round(cost, 2),
        })
        flag = {"general": "拦截", "financial": "放行", "uncertain": "灰区"}[res["domain"]]
        print(f"   [{flag}] {i:>2}/{len(items)} {it['q']}  ({res['backend']}, {cost:.1f}ms)")
    return rows


def summarize_sec1(rows: list) -> dict:
    def sub(label):
        return [r for r in rows if r["label"] == label]

    def rate(rs, pred):
        return sum(r["pred"] == pred for r in rs) / len(rs) if rs else 0.0

    fin_in, chat, fin_out = sub("financial_in"), sub("general"), sub("financial_out")
    s = {
        "n": len(rows),
        "false_kill_rate": rate(fin_in, "general"),          # 误杀率（硬验收=0）
        "intercept_rate": rate(chat, "general"),             # 闲聊拦截率
        "out_pass_rate": 1.0 - rate(fin_out, "general"),     # 库外金融放行率（硬验收=1.0）
        "gray_rate_fin_in": rate(fin_in, "uncertain"),
        "gray_rate_chat": rate(chat, "uncertain"),
        "gray_rate_out": rate(fin_out, "uncertain"),
        "by_backend": {},
    }
    for backend in sorted({r["backend"].split("|")[0] for r in rows}):
        rs = [r for r in rows if r["backend"].split("|")[0] == backend]
        s["by_backend"][backend] = {
            "n": len(rs),
            "p50_ms": round(pctl([r["cost_ms"] for r in rs], 0.5), 2),
            "p95_ms": round(pctl([r["cost_ms"] for r in rs], 0.95), 2),
        }
    return s


# ============ 段2：阈值网格扫描 ============

def sec2_threshold_scan(rows: list) -> dict:
    """对 embedding 级判定重放不同阈值组合（规则级结果与阈值无关，直接复用段1）。"""
    from chains.query_classifier import _rule_classify, _cosine, _load_anchor_vectors
    from retrieval.vectorstore import get_embeddings

    items = all_items() + build_regression_items()
    fin_vecs, chat_vecs = _load_anchor_vectors()
    embeddings = get_embeddings()

    print("== 段2 阈值网格扫描（先embed全部查询，只算一次）==")
    sims = {}
    for it in items:
        rule = _rule_classify(it["q"])
        if rule:
            sims[it["id"]] = {"rule": rule}
        else:
            qvec = embeddings.embed_query(it["q"])
            sims[it["id"]] = {
                "rule": None,
                "sim_fin": max(_cosine(qvec, v) for v in fin_vecs),
                "sim_chat": max(_cosine(qvec, v) for v in chat_vecs),
            }

    def replay(fin_thr, chat_thr, margin):
        preds = {}
        for it in items:
            s = sims[it["id"]]
            if s["rule"]:
                preds[it["id"]] = s["rule"]["domain"]
                continue
            sf, sc = s["sim_fin"], s["sim_chat"]
            if sc >= chat_thr and sc - sf >= margin:
                preds[it["id"]] = "general"
            elif sf >= fin_thr and sf - sc >= margin:
                preds[it["id"]] = "financial"
            else:
                preds[it["id"]] = "uncertain"
        fin_in = [r for r in items if r["label"] == "financial_in"]
        chat = [r for r in items if r["label"] == "general"]
        fin_out = [r for r in items if r["label"] == "financial_out"]
        return {
            "false_kill": sum(preds[r["id"]] == "general" for r in fin_in),
            "out_blocked": sum(preds[r["id"]] == "general" for r in fin_out),
            "intercept": sum(preds[r["id"]] == "general" for r in chat),
            "n_chat": len(chat),
        }

    grid = []
    for ft in FIN_GRID:
        for ct in CHAT_GRID:
            for mg in MARGIN_GRID:
                r = replay(ft, ct, mg)
                grid.append({"fin_thr": ft, "chat_thr": ct, "margin": mg, **r})
    feasible = [g for g in grid if g["false_kill"] == 0 and g["out_blocked"] == 0]
    best = max(feasible, key=lambda g: g["intercept"]) if feasible else None
    print(f"   网格 {len(grid)} 组合，可行（误杀=0且库外零拦截）{len(feasible)} 组")
    if best:
        print(f"   推荐：FIN={best['fin_thr']} CHAT={best['chat_thr']} MARGIN={best['margin']} "
              f"→ 拦截 {best['intercept']}/{best['n_chat']}")
    else:
        print("   无可行组合：需扩充锚点或改用LLM升级路径")
    return {"grid": grid, "best": best, "n_feasible": len(feasible)}


# ============ 段3：查询改写 A/B（对检索 Recall@5 的影响）============

def sec3_rewrite_ab():
    print("== 段3 查询改写 A/B ==")
    from storage.db import init_db
    from storage import repository
    init_db()
    text2id = {}
    for d in DOCS:
        repository.insert_record({
            "raw_text": d["text"], "cleaned_text": d["text"],
            "source": d["source"], "date": d["date"], "company": d["company"],
            "source_type": "研报", "tenant_id": "default",
        })
        text2id[d["text"]] = d["id"]

    from retrieval.rebuild import rebuild_vector_index
    res = rebuild_vector_index()
    assert res.get("rebuild"), "向量索引重建失败"

    from retrieval.retriever import hybrid_retrieve
    from retrieval.query_rewrite import rewrite_query, needs_rewrite

    def ranked_ids(docs):
        return [text2id[d.page_content] for d in docs if d.page_content in text2id]

    retry_rows, rewrite_costs = [], []
    for i, q in enumerate(QUERIES, start=1):
        query = q["q"]
        base = hybrid_retrieve(query, days=30, k=TOPN)
        base_m = metrics_for(ranked_ids(base), q["relevant"])
        if base_m["recall5"] >= 1.0:
            print(f"   [SKIP] {i:>2}/40 {query}  retry0 已满分")
            continue
        # 模拟 qa_graph retry=1：A=原查询放宽时间；B=改写后放宽时间
        a_docs = hybrid_retrieve(query, days=None, k=TOPN)
        a_m = metrics_for(ranked_ids(a_docs), q["relevant"])
        t = time.perf_counter()
        rw = rewrite_query(query, retry_desc="混合检索：精确匹配（指定公司 + 近30天）")
        rewrite_costs.append((time.perf_counter() - t) * 1000)
        if rw["done"]:
            b_docs = hybrid_retrieve(rw["rewritten"], days=None, k=TOPN)
            b_m = metrics_for(ranked_ids(b_docs), q["relevant"])
        else:
            b_m = a_m
        retry_rows.append({
            "q": query, "type": q["type"],
            "recall5_retry0": base_m["recall5"],
            "recall5_A": a_m["recall5"], "mrr_A": a_m["mrr"],
            "recall5_B": b_m["recall5"], "mrr_B": b_m["mrr"],
            "rewritten": rw.get("rewritten") if rw["done"] else "",
            "rewrite_backend": rw["backend"],
        })
        print(f"   [AB] {i:>2}/40 {query}  R@5 retry0={base_m['recall5']:.2f} "
              f"A={a_m['recall5']:.2f} B={b_m['recall5']:.2f}")

    summary = {"n_retried": len(retry_rows)}
    if retry_rows:
        summary["recall5_A"] = sum(r["recall5_A"] for r in retry_rows) / len(retry_rows)
        summary["recall5_B"] = sum(r["recall5_B"] for r in retry_rows) / len(retry_rows)
        summary["mrr_A"] = sum(r["mrr_A"] for r in retry_rows) / len(retry_rows)
        summary["mrr_B"] = sum(r["mrr_B"] for r in retry_rows) / len(retry_rows)
        kw = [r for r in retry_rows if r["type"] == "keyword"]
        summary["keyword_regression"] = [
            r["q"] for r in kw if r["recall5_B"] < r["recall5_A"]
        ]
        summary["rewrite_p50_ms"] = round(pctl(rewrite_costs, 0.5), 1) if rewrite_costs else 0.0
    return {"summary": summary, "rows": retry_rows}


def main():
    t0 = time.time()

    rows = sec1_classify_all()
    s1 = summarize_sec1(rows)
    print(f"\n   误杀率={s1['false_kill_rate']:.3f}（硬验收=0）  "
          f"拦截率={s1['intercept_rate']:.2%}  库外放行率={s1['out_pass_rate']:.2%}")

    s2 = sec2_threshold_scan(rows)

    s3 = sec3_rewrite_ab()

    report = {
        "sec1": s1,
        "sec1_rows": rows,
        "sec2": {"best": s2["best"], "n_feasible": s2["n_feasible"], "grid": s2["grid"]},
        "sec3": s3,
        "cost_seconds": round(time.time() - t0, 1),
    }
    out_json = os.path.join(EVAL_DIR, "classifier_detail.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ---- markdown 报告 ----
    md = ["# 前置领域分流 + 查询改写评测报告（README问题④）\n"]
    md.append(f"- 日期：{time.strftime('%Y-%m-%d %H:%M')}")
    md.append(f"- 语料：闲聊 {len(CHITCHAT)} / 口语金融 {len(FINANCIAL_COLLOQUIAL)} "
              f"/ 库外金融 15（复用幻觉评测out类）/ eval_retrieval_corpus 回归 {len(QUERIES)}\n")
    md.append("## 段1 分类混淆指标\n")
    md.append("| 指标 | 值 | 验收 |")
    md.append("|---|---|---|")
    ok1 = "PASS" if s1["false_kill_rate"] == 0 else "FAIL"
    ok2 = "PASS" if s1["out_pass_rate"] == 1.0 else "FAIL"
    ok3 = "PASS" if s1["intercept_rate"] >= 0.95 else "CHECK"
    md.append(f"| 误杀率（库内金融被判general） | {s1['false_kill_rate']:.3f} | =0（{ok1}） |")
    md.append(f"| 闲聊拦截率 | {s1['intercept_rate']:.2%} | ≥95%（{ok3}） |")
    md.append(f"| 库外金融放行率 | {s1['out_pass_rate']:.2%} | =100%（{ok2}） |")
    md.append(f"| 灰区占比（库内/闲聊/库外） | {s1['gray_rate_fin_in']:.2%} / "
              f"{s1['gray_rate_chat']:.2%} / {s1['gray_rate_out']:.2%} | 灰区一律放行 |")
    md.append("\n### 分backend延迟\n")
    md.append("| backend | 条数 | P50(ms) | P95(ms) |")
    md.append("|---|---|---|---|")
    for bk, v in s1["by_backend"].items():
        md.append(f"| {bk} | {v['n']} | {v['p50_ms']} | {v['p95_ms']} |")

    md.append("\n## 段2 阈值扫描推荐\n")
    b = s2["best"]
    if b:
        md.append(f"- 可行组合 {s2['n_feasible']} 个（硬约束：误杀=0 且库外零拦截）")
        md.append(f"- **推荐：CLASSIFIER_FIN_THRESHOLD={b['fin_thr']} "
                  f"CLASSIFIER_CHAT_THRESHOLD={b['chat_thr']} CLASSIFIER_GRAY_MARGIN={b['margin']}**"
                  f"（拦截 {b['intercept']}/{b['n_chat']}）")
    else:
        md.append("- 无可行组合，需扩充锚点或依赖 LLM 升级路径")

    md.append("\n## 段3 查询改写 A/B（retry=1 模拟）\n")
    s3 = report["sec3"]["summary"]
    if s3.get("n_retried"):
        md.append(f"- 进入A/B的查询数：{s3['n_retried']}（retry0 Recall@5<1.0）")
        md.append(f"| 组 | Recall@5 | MRR |")
        md.append("|---|---|---|")
        md.append(f"| A 原查询放宽时间 | {s3['recall5_A']:.3f} | {s3['mrr_A']:.3f} |")
        md.append(f"| B 改写后放宽时间 | {s3['recall5_B']:.3f} | {s3['mrr_B']:.3f} |")
        md.append(f"- keyword类回退查询：{s3['keyword_regression'] or '无'}")
        md.append(f"- 改写耗时 P50：{s3['rewrite_p50_ms']}ms")
    else:
        md.append("- retry0 全部满分，无A/B样本")

    out_md = os.path.join(EVAL_DIR, "classifier_eval_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\n明细已保存: {out_json}")
    print(f"报告已保存: {out_md}")
    print(f"总耗时 {report['cost_seconds']}s")


if __name__ == "__main__":
    main()
