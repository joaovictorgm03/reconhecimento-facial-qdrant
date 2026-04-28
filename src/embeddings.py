from deepface import DeepFace
import numpy as np
from typing import Optional

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "retinaface"
EMBEDDING_SIZE = 512


def generate_embedding(image_path: str) -> Optional[np.ndarray]:
    """
    Gera embedding facial de uma imagem.
    Retorna vetor de 512 dimensões ou None se nenhum rosto for detectado.
    """
    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True
        )
        if result and len(result) > 0:
            embedding = np.array(result[0]["embedding"])
            # Normaliza para usar com similaridade de cosseno
            embedding = embedding / np.linalg.norm(embedding)
            return embedding
        return None
    except Exception as e:
        print(f"Erro ao gerar embedding: {e}")
        return None


def generate_embedding_from_array(img_array: np.ndarray) -> Optional[np.ndarray]:
    """Versão para arrays numpy (útil para upload via Streamlit)."""
    try:
        result = DeepFace.represent(
            img_path=img_array,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True
        )
        if result and len(result) > 0:
            embedding = np.array(result[0]["embedding"])
            embedding = embedding / np.linalg.norm(embedding)
            return embedding
        return None
    except Exception as e:
        print(f"Erro ao gerar embedding: {e}")
        return None