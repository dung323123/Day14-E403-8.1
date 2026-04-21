from typing import Any, Dict, List

class RetrievalEvaluator:
    def __init__(self):
        pass

    @staticmethod
    def _normalize_ids(ids: Any) -> List[str]:
        if ids is None:
            return []
        if isinstance(ids, str):
            return [ids]
        if isinstance(ids, list):
            return [str(v) for v in ids if v is not None]
        return []

    def calculate_hit_rate(self, expected_ids: List[str], retrieved_ids: List[str], top_k: int = 3) -> float:
        """
        Hit@k:
        - Có ground-truth: 1 nếu ít nhất 1 expected_id xuất hiện trong top_k.
        - Không có ground-truth: 1 nếu top_k rỗng (agent không retrieve bừa), ngược lại 0.
        """
        expected = self._normalize_ids(expected_ids)
        top_retrieved = self._normalize_ids(retrieved_ids)[:top_k]

        if not expected:
            return 1.0 if not top_retrieved else 0.0

        hit = any(doc_id in top_retrieved for doc_id in expected)
        return 1.0 if hit else 0.0

    def calculate_mrr(self, expected_ids: List[str], retrieved_ids: List[str]) -> float:
        """
        Reciprocal Rank:
        - Có ground-truth: 1/rank của expected_id đầu tiên tìm thấy.
        - Không có ground-truth: 1 nếu không retrieve gì, ngược lại 0.
        """
        expected = set(self._normalize_ids(expected_ids))
        retrieved = self._normalize_ids(retrieved_ids)

        if not expected:
            return 1.0 if not retrieved else 0.0

        for i, doc_id in enumerate(retrieved):
            if doc_id in expected:
                return 1.0 / (i + 1)
        return 0.0

    async def score(self, test_case: Dict, response: Dict) -> Dict:
        """
        Tính toán Hit Rate và MRR cho một kết quả duy nhất.
        """
        expected_ids = self._normalize_ids(test_case.get("expected_retrieval_ids", []))
        # Một số Agent có thể trả về 'retrieved_ids' trong metadata hoặc root
        retrieved_ids = self._normalize_ids(
            response.get("retrieved_ids", response.get("metadata", {}).get("retrieved_ids", []))
        )

        hit_rate = self.calculate_hit_rate(expected_ids, retrieved_ids)
        mrr = self.calculate_mrr(expected_ids, retrieved_ids)

        return {
            "hit_rate": hit_rate,
            "mrr": mrr
        }

    async def evaluate_batch(self, evaluation_results: List[Dict]) -> Dict:
        """
        Tính toán các chỉ số trung bình cho toàn bộ đợt đánh giá.
        evaluation_results: Danh sách các dict chứa 'expected_retrieval_ids' và 'retrieved_ids'.
        """
        if not evaluation_results:
            return {"avg_hit_rate": 0.0, "avg_mrr": 0.0}

        total_hit_rate = 0.0
        total_mrr = 0.0
        
        for res in evaluation_results:
            expected = res.get("expected_retrieval_ids", [])
            retrieved = res.get("retrieved_ids", [])
            
            total_hit_rate += self.calculate_hit_rate(expected, retrieved)
            total_mrr += self.calculate_mrr(expected, retrieved)
            
        count = len(evaluation_results)
        return {
            "avg_hit_rate": total_hit_rate / count,
            "avg_mrr": total_mrr / count,
            "total_samples": count
        }
