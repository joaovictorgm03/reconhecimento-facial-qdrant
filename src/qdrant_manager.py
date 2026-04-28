from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import numpy as np
import uuid
from typing import List, Dict, Optional

COLLECTION_NAME = "faces"
VECTOR_SIZE = 512


class QdrantFaceManager:
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port)
        self._setup_collection()

    def _setup_collection(self):
        """Cria a coleção se não existir, usando similaridade de cosseno."""
        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE  # ⭐ Aqui está a similaridade de cosseno
                )
            )
            print(f"Coleção '{COLLECTION_NAME}' criada com distância COSINE")

    def add_face(self, embedding: np.ndarray, name: str, metadata: Optional[Dict] = None) -> str:
        """Cadastra um rosto no Qdrant."""
        point_id = str(uuid.uuid4())
        payload = {"name": name}
        if metadata:
            payload.update(metadata)

        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[PointStruct(id=point_id, vector=embedding.tolist(), payload=payload)]
        )
        return point_id

    def search_face(self, embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """Busca os rostos mais similares usando cosseno."""
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=embedding.tolist(),
            limit=top_k,
            with_payload=True
        ).points

        return [
            {
                "name": r.payload.get("name", "Desconhecido"),
                "score": r.score,  # Score de 0 a 1 (cosseno)
                "id": r.id
            }
            for r in results
        ]

    def list_all_faces(self) -> List[Dict]:
        """Lista todos os rostos cadastrados."""
        results, _ = self.client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            with_payload=True
        )
        return [{"id": r.id, "name": r.payload.get("name")} for r in results]

    def delete_collection(self):
        """Limpa tudo (útil para reset durante testes)."""
        self.client.delete_collection(COLLECTION_NAME)
        self._setup_collection()

    def count(self) -> int:
        return self.client.count(COLLECTION_NAME).count