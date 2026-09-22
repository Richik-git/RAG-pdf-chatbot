from flashrank import Ranker, RerankRequest


class Reranker:

    def __init__(self, top_k):
        self.top_k = top_k

        self.ranker = Ranker(
            model_name="ms-marco-MiniLM-L-12-v2"
        )

    def rerank(
        self,
        query,
        documents
    ):
        passages = []

        for index, document in enumerate(documents):
            passages.append({
                "id": str(index),
                "text": document.page_content,
                "meta": document.metadata
            })

        request = RerankRequest(
            query=query,
            passages=passages
        )

        results = self.ranker.rerank(request)

        results = results[:self.top_k]

        reranked_documents = []

        for result in results:
            index = int(result["id"])

            document = documents[index]

            document.metadata["rerank_score"] = float(
                result["score"]
            )

            reranked_documents.append(
                document
            )

        return reranked_documents