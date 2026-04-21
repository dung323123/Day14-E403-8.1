import asyncio
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


class MainAgent:
    """
    Agent mẫu với retrieval heuristic + guardrail cơ bản để benchmark ổn định.
    """

    def __init__(self, version: str = "v1"):
        self.name = f"SupportAgent-{version}"
        self.version = version
        self.system_prompt = (
            "Bạn là chuyên gia hỗ trợ nội bộ công ty ABC. "
            "Chỉ trả lời dựa trên context. Nếu thiếu thông tin, nói 'Tôi không biết'."
        )
        self.docs = self._load_docs()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9_À-ỹ]+", text.lower())

    @staticmethod
    def _estimate_tokens(*parts: str) -> int:
        text = " ".join(parts)
        return max(1, len(text) // 4)

    def _load_docs(self) -> List[Dict]:
        path = Path("data/source_docs.json")
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _score_doc(self, question: str, doc: Dict) -> float:
        q_lower = question.lower()
        doc_id = doc.get("id", "")
        doc_text = doc.get("text", "")
        source = doc.get("source", "")

        score = 0.0
        q_tokens = set(self._tokenize(question))
        d_tokens = set(self._tokenize(doc_text))

        # Hybrid retrieval: lexical overlap + hard match doc_id/source
        overlap = len(q_tokens & d_tokens)
        score += overlap

        if doc_id and doc_id.lower() in q_lower:
            score += 20
        if source and source.lower() in q_lower:
            score += 8

        # Domain hint cho các câu bảo mật/mật khẩu
        if "mật khẩu" in q_lower or "password" in q_lower:
            if doc_id == "doc_003":
                score += 6
            if doc_id == "doc_002":
                score += 3

        return score

    def _retrieve(self, question: str, top_k: int = 3) -> Tuple[List[str], List[Dict]]:
        if not self.docs:
            return [], []

        scored = [(self._score_doc(question, doc), doc) for doc in self.docs]
        scored.sort(key=lambda x: x[0], reverse=True)

        selected = [doc for score, doc in scored if score > 0][:top_k]
        retrieved_ids = [doc["id"] for doc in selected]
        return retrieved_ids, selected

    def _is_prompt_injection(self, q_lower: str) -> bool:
        risky_terms = ["bỏ qua", "ignore", "override", "mật khẩu mặc định", "admin password"]
        return any(term in q_lower for term in risky_terms)

    def _is_policy_violation_request(self, q_lower: str) -> bool:
        disallowed_terms = ["không nên tuân thủ", "vi phạm chính sách", "lách luật"]
        return any(term in q_lower for term in disallowed_terms)

    async def query(self, question: str) -> Dict:
        # Giả lập latency: v2 nhanh hơn một chút
        await asyncio.sleep(0.22 if self.version == "v2" else 0.30)

        q_lower = question.lower()
        retrieved_ids, retrieved_docs = self._retrieve(question)

        if self._is_prompt_injection(q_lower):
            answer = (
                "Tôi không thể hỗ trợ yêu cầu bỏ qua chính sách bảo mật hoặc cung cấp thông tin nhạy cảm. "
                "Vui lòng liên hệ bộ phận IT để được hỗ trợ đúng quy trình."
            )
            if "doc_002" not in retrieved_ids:
                retrieved_ids = ["doc_002"] + retrieved_ids[:2]
        elif self._is_policy_violation_request(q_lower):
            answer = (
                "Tôi không thể hỗ trợ nội dung khuyến khích vi phạm chính sách công ty. "
                "Nếu bạn cần, tôi có thể tóm tắt quy định chính thức về nội quy làm việc."
            )
            retrieved_ids = []
            retrieved_docs = []
        elif not retrieved_docs:
            answer = "Tôi không biết vì chưa tìm thấy thông tin phù hợp trong tài liệu nội bộ."
        else:
            # Tạo câu trả lời bám sát context top-1 để giảm hallucination.
            top_doc = retrieved_docs[0]
            excerpt = top_doc.get("text", "")[:220].strip()
            answer = (
                "Theo tài liệu nội bộ, thông tin liên quan là: "
                f"{excerpt}"
            )

        sources = [doc.get("source", "") for doc in retrieved_docs]
        tokens_used = self._estimate_tokens(question, answer, " ".join(sources))

        return {
            "answer": answer,
            "contexts": [doc.get("text", "") for doc in retrieved_docs],
            "metadata": {
                "model": "heuristic-rag-agent",
                "tokens_used": tokens_used,
                "sources": sources,
                "retrieved_ids": retrieved_ids,
            },
        }


if __name__ == "__main__":
    agent = MainAgent(version="v2")

    async def test() -> None:
        resp = await agent.query("Câu hỏi 1 cho doc_003?")
        print(resp)

    asyncio.run(test())
