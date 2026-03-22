"""
3-Layer Duplicate Detector: MD5 + pHash + DINOv3 Cosine Similarity

2026 Best Practices:
- Layer 1: MD5 hash (exact duplicates, O(n), instant, 100% precision)
- Layer 2: pHash perceptual hash (resized/compressed, O(n), fast)
- Layer 3: DINOv3 cosine similarity (semantic duplicates, O(n²), thorough)

Output: CLUSTERS (not pairs) for easier "entire cluster → one split" enforcement

Usage:
    from src.data.calibration import DuplicateDetector, EmbeddingExtractor

    extractor = EmbeddingExtractor()
    embeddings = extractor.extract_all(dataset)

    detector = DuplicateDetector()
    clusters = detector.detect_all(dataset, embeddings)
"""

import json
import hashlib
import logging
from pathlib import Path
from typing import Optional, Dict, List, Set, Tuple, Any
from datetime import datetime
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class DuplicateCluster:
    """Duplicate cluster with metadata"""
    cluster_id: int
    member_ids: List[int]
    cluster_type: str  # "exact", "perceptual", "semantic"
    representative_id: int
    similarity_scores: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "cluster_id": self.cluster_id,
            "member_image_ids": self.member_ids,
            "cluster_type": self.cluster_type,
            "representative_id": self.representative_id,
            "size": len(self.member_ids),
            "similarity_scores": self.similarity_scores
        }


class UnionFind:
    """Union-Find data structure for clustering"""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        px, py = self.find(x), self.find(y)
        if px == py:
            return False
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True

    def get_clusters(self) -> Dict[int, List[int]]:
        clusters = defaultdict(list)
        for i in range(len(self.parent)):
            clusters[self.find(i)].append(i)
        return {k: v for k, v in clusters.items() if len(v) > 1}


class DuplicateDetector:
    """
    3-Layer Duplicate Detector

    Detection Pipeline:
    1. MD5 hash → exact duplicates (bit-identical)
    2. pHash → perceptual duplicates (resized, compressed, watermarked)
    3. DINOv3 cosine → semantic duplicates (different angles, lighting)

    Output: Clusters (not pairs) for split enforcement
    """

    def __init__(
        self,
        output_dir: str = "outputs/calibration/duplicates",
        checkpoint_dir: str = "outputs/calibration/.checkpoints",
        phash_threshold: int = 12,
        deep_threshold: float = 0.87,
        mode: str = "hybrid"
    ):
        """
        Initialize duplicate detector

        Args:
            output_dir: Output directory for results
            checkpoint_dir: Checkpoint directory
            phash_threshold: pHash Hamming distance threshold (default 12)
            deep_threshold: DINOv3 cosine similarity threshold (default 0.87)
            mode: "hybrid" or "advanced"
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.phash_threshold = phash_threshold
        self.deep_threshold = deep_threshold
        self.mode = mode

        # Results storage
        self.exact_clusters: List[DuplicateCluster] = []
        self.near_clusters: List[DuplicateCluster] = []
        self.phash_cache: Dict[int, str] = {}

        logger.info(f"DuplicateDetector initialized")
        logger.info(f"  Mode: {self.mode}")
        logger.info(f"  pHash threshold: {self.phash_threshold}")
        logger.info(f"  Deep threshold: {self.deep_threshold}")

    def compute_md5(self, image: Image.Image) -> str:
        """Compute MD5 hash of image bytes"""
        return hashlib.md5(image.tobytes()).hexdigest()

    def compute_phash(self, image: Image.Image, hash_size: int = 16) -> str:
        """
        Compute perceptual hash (pHash)

        Args:
            image: PIL Image
            hash_size: Hash size (16 = 256 bits)

        Returns:
            Hex string of perceptual hash
        """
        if not HAS_IMAGEHASH:
            raise ImportError("imagehash required. pip install imagehash")

        phash = imagehash.phash(image, hash_size=hash_size)
        return str(phash)

    def phash_distance(self, hash1: str, hash2: str) -> int:
        """Compute Hamming distance between two pHash strings"""
        if not HAS_IMAGEHASH:
            # Manual Hamming distance
            if len(hash1) != len(hash2):
                return 999
            return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))

        h1 = imagehash.hex_to_hash(hash1)
        h2 = imagehash.hex_to_hash(hash2)
        return h1 - h2

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between embeddings"""
        dot = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(dot / (norm1 * norm2))

    def detect_exact_duplicates(
        self,
        dataset,
        checkpoint_every: int = 1000
    ) -> List[DuplicateCluster]:
        """
        Layer 1: Detect exact duplicates via MD5 hash

        Args:
            dataset: Dataset with 'image' key
            checkpoint_every: Checkpoint interval

        Returns:
            List of exact duplicate clusters
        """
        logger.info("Layer 1: Detecting exact duplicates (MD5)...")

        hash_to_ids: Dict[str, List[int]] = defaultdict(list)

        pbar = tqdm(
            enumerate(dataset),
            total=len(dataset),
            desc="Computing MD5 hashes",
            unit="img"
        )

        for idx, sample in pbar:
            image = sample.get('image') if isinstance(sample, dict) else sample
            if image is None:
                continue

            if not isinstance(image, Image.Image):
                try:
                    image = Image.fromarray(np.array(image))
                except:
                    continue

            md5_hash = self.compute_md5(image)
            hash_to_ids[md5_hash].append(idx)

            if checkpoint_every > 0 and (idx + 1) % checkpoint_every == 0:
                self._save_checkpoint("exact_duplicates", idx + 1, len(dataset))

        # Form clusters
        clusters = []
        cluster_id = 0

        for hash_val, ids in hash_to_ids.items():
            if len(ids) > 1:
                cluster = DuplicateCluster(
                    cluster_id=cluster_id,
                    member_ids=ids,
                    cluster_type="exact",
                    representative_id=ids[0],
                    similarity_scores={i: 1.0 for i in ids}
                )
                clusters.append(cluster)
                cluster_id += 1

        self.exact_clusters = clusters

        total_samples_in_clusters = sum(len(c.member_ids) for c in clusters)
        logger.info(f"  Found {len(clusters)} exact duplicate clusters")
        logger.info(f"  Total samples in clusters: {total_samples_in_clusters}")

        return clusters

    def detect_perceptual_duplicates(
        self,
        dataset,
        exclude_ids: Optional[Set[int]] = None,
        checkpoint_every: int = 500
    ) -> Tuple[Dict[int, str], List[Tuple[int, int, int]]]:
        """
        Layer 2: Compute pHash and find candidate pairs

        Args:
            dataset: Dataset with 'image' key
            exclude_ids: IDs to exclude (already in exact clusters)
            checkpoint_every: Checkpoint interval

        Returns:
            Tuple of (phash_cache, candidate_pairs)
        """
        logger.info("Layer 2: Computing perceptual hashes (pHash)...")

        if not HAS_IMAGEHASH:
            logger.warning("imagehash not installed, skipping pHash layer")
            return {}, []

        exclude_ids = exclude_ids or set()
        phashes: Dict[int, str] = {}

        pbar = tqdm(
            enumerate(dataset),
            total=len(dataset),
            desc="Computing pHash",
            unit="img"
        )

        for idx, sample in pbar:
            if idx in exclude_ids:
                continue

            image = sample.get('image') if isinstance(sample, dict) else sample
            if image is None:
                continue

            if not isinstance(image, Image.Image):
                try:
                    image = Image.fromarray(np.array(image))
                except:
                    continue

            try:
                phash = self.compute_phash(image)
                phashes[idx] = phash
            except Exception as e:
                logger.warning(f"pHash failed for {idx}: {e}")

        self.phash_cache = phashes
        logger.info(f"  Computed {len(phashes)} perceptual hashes")

        # Find candidate pairs (pHash distance < threshold)
        logger.info(f"  Finding candidates (threshold={self.phash_threshold})...")

        ids = list(phashes.keys())
        candidates = []

        # Adaptive threshold: start strict, relax if needed
        thresholds_to_try = [self.phash_threshold]
        if self.phash_threshold < 15:
            thresholds_to_try.extend([self.phash_threshold + 3, self.phash_threshold + 6])

        for threshold in thresholds_to_try:
            candidates = []

            for i in tqdm(range(len(ids)), desc=f"pHash pairs (t={threshold})", leave=False):
                for j in range(i + 1, len(ids)):
                    dist = self.phash_distance(phashes[ids[i]], phashes[ids[j]])
                    if dist <= threshold:
                        candidates.append((ids[i], ids[j], dist))

            if len(candidates) >= 100:  # Enough candidates
                break

            logger.info(f"    Threshold {threshold}: {len(candidates)} candidates")

        logger.info(f"  Found {len(candidates)} candidate pairs")
        return phashes, candidates

    def detect_semantic_duplicates(
        self,
        embeddings: Dict[int, np.ndarray],
        candidate_pairs: Optional[List[Tuple[int, int, int]]] = None,
        exclude_ids: Optional[Set[int]] = None
    ) -> List[DuplicateCluster]:
        """
        Layer 3: Detect semantic duplicates via DINOv3 cosine similarity

        Args:
            embeddings: Dict of sample_id → embedding
            candidate_pairs: Pre-filtered pairs from pHash (optional)
            exclude_ids: IDs to exclude

        Returns:
            List of near-duplicate clusters
        """
        logger.info("Layer 3: Detecting semantic duplicates (DINOv3 cosine)...")

        exclude_ids = exclude_ids or set()
        ids = [i for i in embeddings.keys() if i not in exclude_ids]

        if len(ids) == 0:
            logger.warning("No samples to process")
            return []

        # Union-Find for clustering
        id_to_idx = {id_: idx for idx, id_ in enumerate(ids)}
        uf = UnionFind(len(ids))

        duplicate_pairs = []

        if candidate_pairs:
            # Use pre-filtered candidates from pHash
            logger.info(f"  Processing {len(candidate_pairs)} pHash candidates...")

            for id1, id2, phash_dist in tqdm(candidate_pairs, desc="Semantic verification"):
                if id1 not in embeddings or id2 not in embeddings:
                    continue

                sim = self.cosine_similarity(embeddings[id1], embeddings[id2])

                if sim >= self.deep_threshold:
                    duplicate_pairs.append((id1, id2, sim))
                    if id1 in id_to_idx and id2 in id_to_idx:
                        uf.union(id_to_idx[id1], id_to_idx[id2])

        else:
            # Full pairwise comparison (slow but thorough)
            logger.info(f"  Full pairwise comparison ({len(ids)} samples)...")
            total_pairs = len(ids) * (len(ids) - 1) // 2

            pbar = tqdm(total=total_pairs, desc="Cosine similarity")

            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    id1, id2 = ids[i], ids[j]
                    sim = self.cosine_similarity(embeddings[id1], embeddings[id2])

                    if sim >= self.deep_threshold:
                        duplicate_pairs.append((id1, id2, sim))
                        uf.union(i, j)

                    pbar.update(1)

            pbar.close()

        # Form clusters from Union-Find
        raw_clusters = uf.get_clusters()
        clusters = []

        for cluster_idx, (root, members) in enumerate(raw_clusters.items()):
            member_ids = [ids[m] for m in members]

            # Compute similarities within cluster
            sim_scores = {}
            rep_id = member_ids[0]

            for mid in member_ids:
                if mid == rep_id:
                    sim_scores[mid] = 1.0
                else:
                    sim_scores[mid] = self.cosine_similarity(
                        embeddings[rep_id], embeddings[mid]
                    )

            cluster = DuplicateCluster(
                cluster_id=cluster_idx,
                member_ids=member_ids,
                cluster_type="semantic",
                representative_id=rep_id,
                similarity_scores=sim_scores
            )
            clusters.append(cluster)

        self.near_clusters = clusters

        total_in_clusters = sum(len(c.member_ids) for c in clusters)
        logger.info(f"  Found {len(clusters)} semantic duplicate clusters")
        logger.info(f"  Total samples in clusters: {total_in_clusters}")
        logger.info(f"  Duplicate pairs detected: {len(duplicate_pairs)}")

        return clusters

    def detect_all(
        self,
        dataset,
        embeddings: Dict[int, np.ndarray],
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run full 3-layer duplicate detection pipeline

        Args:
            dataset: Dataset with 'image' key
            embeddings: Pre-computed embeddings
            save_results: Save results to JSON

        Returns:
            Dict with detection results
        """
        logger.info("=" * 60)
        logger.info("Starting 3-Layer Duplicate Detection")
        logger.info("=" * 60)

        start_time = datetime.now()

        # Layer 1: Exact duplicates
        exact_clusters = self.detect_exact_duplicates(dataset)
        exact_ids = set()
        for c in exact_clusters:
            exact_ids.update(c.member_ids)

        # Layer 2: pHash candidates
        phashes, candidates = self.detect_perceptual_duplicates(
            dataset, exclude_ids=exact_ids
        )

        # Layer 3: Semantic duplicates
        near_clusters = self.detect_semantic_duplicates(
            embeddings,
            candidate_pairs=candidates,
            exclude_ids=exact_ids
        )

        # Compile results
        all_clustered_ids = set()
        for c in exact_clusters + near_clusters:
            all_clustered_ids.update(c.member_ids)

        results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "mode": self.mode,
                "phash_threshold": self.phash_threshold,
                "deep_threshold": self.deep_threshold,
                "total_samples": len(dataset),
                "processing_time_seconds": (datetime.now() - start_time).total_seconds()
            },
            "statistics": {
                "exact_clusters": len(exact_clusters),
                "near_duplicate_clusters": len(near_clusters),
                "total_clusters": len(exact_clusters) + len(near_clusters),
                "samples_in_exact_clusters": sum(len(c.member_ids) for c in exact_clusters),
                "samples_in_near_clusters": sum(len(c.member_ids) for c in near_clusters),
                "total_samples_clustered": len(all_clustered_ids),
                "pct_images_clustered": round(100 * len(all_clustered_ids) / len(dataset), 2)
            },
            "exact_duplicate_clusters": [c.to_dict() for c in exact_clusters],
            "near_duplicate_clusters": [c.to_dict() for c in near_clusters]
        }

        # Save results
        if save_results:
            # Exact duplicates
            exact_path = self.output_dir / "exact_duplicate_clusters.json"
            with open(exact_path, 'w') as f:
                json.dump({
                    "schema_version": "1.0.0",
                    "clusters": [c.to_dict() for c in exact_clusters],
                    "total_clusters": len(exact_clusters),
                    "total_samples_clustered": sum(len(c.member_ids) for c in exact_clusters)
                }, f, indent=2)

            # Near duplicates
            near_path = self.output_dir / "near_duplicate_clusters.json"
            with open(near_path, 'w') as f:
                json.dump({
                    "schema_version": "1.0.0",
                    "clusters": [c.to_dict() for c in near_clusters],
                    "total_clusters": len(near_clusters),
                    "total_samples_clustered": sum(len(c.member_ids) for c in near_clusters),
                    "pct_images_clustered": results["statistics"]["pct_images_clustered"]
                }, f, indent=2)

            # Full results
            results_path = self.output_dir / "detection_results.json"
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)

            logger.info(f"Results saved to {self.output_dir}")

        logger.info("=" * 60)
        logger.info("Duplicate Detection Complete")
        logger.info(f"  Exact clusters: {len(exact_clusters)}")
        logger.info(f"  Near-duplicate clusters: {len(near_clusters)}")
        logger.info(f"  Total clustered: {len(all_clustered_ids)} ({results['statistics']['pct_images_clustered']}%)")
        logger.info("=" * 60)

        return results

    def _save_checkpoint(self, step: str, processed: int, total: int):
        """Save detection checkpoint"""
        checkpoint = {
            "step": step,
            "processed": processed,
            "total": total,
            "timestamp": datetime.now().isoformat()
        }

        path = self.checkpoint_dir / f"{step}_checkpoint.json"
        with open(path, 'w') as f:
            json.dump(checkpoint, f, indent=2)

    def load_thresholds(self, path: str = "outputs/calibration/thresholds/thresholds_learned.json"):
        """Load learned thresholds from file"""
        if Path(path).exists():
            with open(path, 'r') as f:
                data = json.load(f)
            self.phash_threshold = data.get("phash_threshold", self.phash_threshold)
            self.deep_threshold = data.get("deep_threshold", self.deep_threshold)
            logger.info(f"Loaded thresholds: pHash={self.phash_threshold}, deep={self.deep_threshold}")


if __name__ == "__main__":
    print("=" * 80)
    print("Duplicate Detector Test")
    print("=" * 80)

    detector = DuplicateDetector(mode="hybrid")

    # Test with dummy data
    print("\nTesting with dummy images...")

    class DummyDataset:
        def __init__(self, n=10):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            # Create some "duplicate" images
            if idx % 3 == 0:
                color = 'red'
            elif idx % 3 == 1:
                color = 'blue'
            else:
                color = 'green'
            return {'image': Image.new('RGB', (224, 224), color=color)}

    dummy_dataset = DummyDataset(10)
    dummy_embeddings = {i: np.random.randn(768).astype(np.float32) for i in range(10)}

    # Make some embeddings similar
    dummy_embeddings[0] = dummy_embeddings[3] + np.random.randn(768) * 0.01
    dummy_embeddings[1] = dummy_embeddings[4] + np.random.randn(768) * 0.01

    results = detector.detect_all(dummy_dataset, dummy_embeddings, save_results=False)

    print(f"\nResults: {json.dumps(results['statistics'], indent=2)}")

    print("\n" + "=" * 80)
    print("Duplicate Detector OK!")
    print("=" * 80)
