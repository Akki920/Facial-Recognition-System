"""
MongoDB-backed vector store for face embeddings.

Stores embeddings in a MongoDB collection with metadata (name, face_id, timestamps).
Computes exact nearest neighbors using numpy in Python, serving as a local vector database
for deployments where Atlas Search is not enabled.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from pymongo import MongoClient

import config

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Single search hit."""

    name: str
    distance: float          # cosine distance (1 − similarity)
    similarity: float        # cosine similarity
    face_id: int = -1
    point_id: str = ""


class MongoVectorStore:
    """MongoDB collection for storing face embeddings and querying them using Python-side similarity."""

    def __init__(
        self,
        uri: str = config.MONGO_URI,
        db_name: str = config.MONGO_DB,
        collection_name: str = config.MONGO_COLLECTION,
        embedding_dim: int = config.EMBEDDING_DIM,
        similarity_threshold: float = config.SIMILARITY_THRESHOLD,
    ):
        self.db_name = db_name
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.similarity_threshold = similarity_threshold

        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self.collection = self.db[collection_name]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """Create indexes for fast query filtering (name, face_id)."""
        self.collection.create_index("name")
        self.collection.create_index("face_id")
        logger.info("MongoDB indexes verified for database '%s' collection '%s'.", self.db_name, self.collection_name)

    @property
    def total_faces(self) -> int:
        """Return total number of stored face embeddings."""
        return self.collection.count_documents({})

    def add(self, name: str, embedding: np.ndarray) -> int:
        """Add a face embedding with metadata. Returns assigned face_id."""
        vec = self._normalise(embedding)
        
        # Find the max face_id in the collection to keep it unique
        max_doc = self.collection.find_one(sort=[("face_id", -1)])
        face_id = (max_doc["face_id"] + 1) if max_doc else 0
        
        point_id = str(uuid.uuid4())

        self.collection.insert_one({
            "point_id": point_id,
            "name": name,
            "face_id": face_id,
            "embedding": vec.tolist(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "embedding_model": config.EMBEDDING_MODEL_NAME,
        })

        logger.info(
            "Stored face in MongoDB: id=%d, name='%s', point_id=%s",
            face_id, name, point_id,
        )
        return face_id

    def search(
        self, embedding: np.ndarray, top_k: int = 1
    ) -> list[SearchResult]:
        """Return the *top_k* nearest faces by cosine similarity."""
        total = self.total_faces
        if total == 0:
            return []

        query_vec = self._normalise(embedding)

        # Retrieve all documents to calculate similarity in Python
        cursor = self.collection.find({}, {
            "point_id": 1,
            "name": 1,
            "face_id": 1,
            "embedding": 1
        })

        results: list[SearchResult] = []
        for doc in cursor:
            db_emb = doc.get("embedding")
            if not db_emb:
                continue
            
            db_vec = np.array(db_emb, dtype=np.float32)
            # Since vectors are L2-normalised, cosine similarity is simply the dot product
            similarity = float(np.dot(query_vec, db_vec))
            distance = 1.0 - similarity
            
            results.append(
                SearchResult(
                    name=doc.get("name", "unknown"),
                    similarity=round(similarity, 4),
                    distance=round(distance, 4),
                    face_id=doc.get("face_id", -1),
                    point_id=doc.get("point_id", ""),
                )
            )

        # Sort by similarity in descending order (highest score first)
        results.sort(key=lambda x: x.similarity, reverse=True)
        return results[:top_k]

    def exists(
        self,
        embedding: np.ndarray,
        threshold: Optional[float] = None,
    ) -> tuple[bool, Optional[SearchResult]]:
        """Check whether an embedding already exists in the store.

        A face is considered a duplicate when its cosine *distance*
        to an existing entry is **below** *threshold*.

        Returns ``(is_duplicate, closest_match | None)``.
        """
        if self.total_faces == 0:
            return False, None

        thr = threshold if threshold is not None else self.similarity_threshold
        results = self.search(embedding, top_k=1)
        if not results:
            return False, None

        best = results[0]
        is_duplicate = best.distance < thr
        return is_duplicate, best

    def get_all_faces(self) -> list[dict]:
        """Scroll through all stored faces (for admin/debug)."""
        all_faces: list[dict] = []
        cursor = self.collection.find({}, {
            "point_id": 1,
            "name": 1,
            "face_id": 1,
            "created_at": 1,
            "embedding_model": 1
        })

        for doc in cursor:
            all_faces.append({
                "point_id": doc.get("point_id", ""),
                "name": doc.get("name", "unknown"),
                "face_id": doc.get("face_id", -1),
                "created_at": doc.get("created_at", ""),
                "embedding_model": doc.get("embedding_model", ""),
            })

        return all_faces

    def delete_by_name(self, name: str) -> int:
        """Delete all embeddings for a given person name.

        Returns the number of points that were deleted.
        """
        res = self.collection.delete_many({"name": name})
        deleted = res.deleted_count
        logger.info("Deleted %d point(s) from MongoDB for name='%s'.", deleted, name)
        return deleted

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(embedding: np.ndarray) -> np.ndarray:
        """L2-normalise and flatten to a 1-D float32 array."""
        vec = np.array(embedding, dtype=np.float32).flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
