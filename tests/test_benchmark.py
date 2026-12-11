from src.eval.benchmark import run_ablation_benchmark


def test_ablation_benchmark_runs_all_four_configurations() -> None:
    report = run_ablation_benchmark()
    assert report.total_cases >= 35
    assert [r.config_name for r in report.rows] == [
        "dense_only",
        "hybrid_no_rerank",
        "hybrid_plus_rerank",
        "hybrid_rerank_warm_cache",
    ]

    by_name = {r.config_name: r for r in report.rows}
    assert (
        by_name["hybrid_plus_rerank"].retrieval_hit_rate >= by_name["dense_only"].retrieval_hit_rate
    )
    assert (
        by_name["hybrid_plus_rerank"].avg_answer_relevance
        >= by_name["dense_only"].avg_answer_relevance
    )
    assert by_name["hybrid_rerank_warm_cache"].cache_hit_rate == 1.0
    assert by_name["hybrid_rerank_warm_cache"].llm_calls == 0
    assert (
        by_name["hybrid_rerank_warm_cache"].avg_latency_ms
        < by_name["hybrid_plus_rerank"].avg_latency_ms
    )
