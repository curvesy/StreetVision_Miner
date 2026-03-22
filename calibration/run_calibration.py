"""
Phase 0.5 Calibration Pipeline Orchestrator (2026 Ultimate Edition)

Orchestrates all Phase 0.5 steps with checkpoints, validation, and progress tracking.

Pipeline Steps:
1. Embedding extraction (DINOv3-H+, 2-3 hrs)
2. Duplicate detection (MD5 + pHash + cosine, 10 min)
3. Interactive labeling (250 labels HYBRID, 45-60 min)
4. Threshold optimization (MCC, 5 min)
5. Cluster formation (Union-Find, 5 min)
6. GPS-blocked splits (19 clusters, 5 min)
7. Pydantic validation (schema checks, 2 min)

Total Time: 2-4 hours (HYBRID) | 8-12 hours (ADVANCED)

Usage:
    # HYBRID mode (recommended)
    python -m src.data.calibration.run_calibration --mode hybrid
    
    # ADVANCED mode (multi-objective)
    python -m src.data.calibration.run_calibration --mode advanced
    
    # Resume from checkpoint
    python -m src.data.calibration.run_calibration --mode hybrid --resume
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

# Import calibration modules
from .embedding_extractor import EmbeddingExtractor
from .duplicate_detector import DuplicateDetector
from .threshold_optimizer import ThresholdOptimizer
from .gps_blocked_splits import GPSBlockedSplitGenerator

# Import schemas for validation
try:
    from ..schemas import validate_splits_fast, validate_clusters_fast
    HAS_SCHEMAS = True
except ImportError:
    HAS_SCHEMAS = False
    def validate_splits_fast(path): pass
    def validate_clusters_fast(path): pass

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class CalibrationPipeline:
    """
    Phase 0.5 Calibration Pipeline Orchestrator
    
    Features:
    - Checkpoint/resume support
    - Progress tracking
    - Pydantic validation
    - HYBRID/ADVANCED mode support
    """
    
    def __init__(
        self,
        mode: str = "hybrid",
        dataset_name: str = "natix-network-org/roadwork",
        output_dir: str = "outputs/calibration",
        checkpoint_dir: str = "outputs/calibration/.checkpoints",
        resume: bool = False
    ):
        """
        Initialize calibration pipeline
        
        Args:
            mode: "hybrid" (2-4 hrs) or "advanced" (8-12 hrs)
            dataset_name: HuggingFace dataset name
            output_dir: Output directory for results
            checkpoint_dir: Checkpoint directory
            resume: Resume from checkpoint if available
        """
        self.mode = mode.lower()
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.resume = resume
        
        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Checkpoint state
        self.checkpoint_path = self.checkpoint_dir / "pipeline_state.json"
        self.state = self._load_checkpoint() if resume else self._init_state()
        
        logger.info(f"CalibrationPipeline initialized")
        logger.info(f"  Mode: {self.mode}")
        logger.info(f"  Dataset: {self.dataset_name}")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Resume: {self.resume}")
    
    def _init_state(self) -> Dict:
        """Initialize pipeline state"""
        return {
            "mode": self.mode,
            "dataset_name": self.dataset_name,
            "started_at": datetime.now().isoformat(),
            "steps": {
                "embeddings_extracted": False,
                "duplicates_detected": False,
                "thresholds_learned": False,
                "clusters_formed": False,
                "splits_created": False,
                "validated": False
            },
            "outputs": {}
        }
    
    def _load_checkpoint(self) -> Dict:
        """Load checkpoint state"""
        if self.checkpoint_path.exists():
            logger.info(f"Loading checkpoint: {self.checkpoint_path}")
            with open(self.checkpoint_path, 'r') as f:
                return json.load(f)
        else:
            logger.info("No checkpoint found, starting fresh")
            return self._init_state()
    
    def _save_checkpoint(self):
        """Save checkpoint state"""
        self.state["updated_at"] = datetime.now().isoformat()
        with open(self.checkpoint_path, 'w') as f:
            json.dump(self.state, f, indent=2)
        logger.info("Checkpoint saved")
    
    def _mark_step_complete(self, step: str, output_path: Optional[str] = None):
        """Mark pipeline step as complete"""
        self.state["steps"][step] = True
        if output_path:
            self.state["outputs"][step] = str(output_path)
        self._save_checkpoint()
    
    def run(self):
        """Run complete calibration pipeline"""
        logger.info("=" * 80)
        logger.info("PHASE 0.5 CALIBRATION PIPELINE")
        logger.info("=" * 80)
        logger.info(f"Mode: {self.mode.upper()}")
        logger.info(f"Dataset: {self.dataset_name}")
        logger.info("=" * 80)
        
        # Step 1: Load dataset
        logger.info("\n[1/7] Loading dataset...")
        dataset = self._load_dataset()
        
        # Step 2: Extract embeddings
        if not self.state["steps"]["embeddings_extracted"]:
            logger.info("\n[2/7] Extracting embeddings...")
            embeddings, phash_dict = self._extract_embeddings(dataset)
            self._mark_step_complete("embeddings_extracted")
        else:
            logger.info("\n[2/7] Embeddings already extracted (loading from cache)...")
            embeddings, phash_dict = self._load_embeddings()
        
        # Step 3: Detect duplicates
        if not self.state["steps"]["duplicates_detected"]:
            logger.info("\n[3/7] Detecting duplicates...")
            detection_results = self._detect_duplicates(dataset, embeddings, phash_dict)
            self._mark_step_complete("duplicates_detected", 
                                     str(self.output_dir / "duplicates" / "detection_results.json"))
        else:
            logger.info("\n[3/7] Duplicates already detected (skipping)...")
            detection_results = self._load_detection_results()
        
        # Step 4: Interactive labeling & threshold learning
        if not self.state["steps"]["thresholds_learned"]:
            logger.info("\n[4/7] Interactive labeling & threshold optimization...")
            thresholds = self._learn_thresholds(dataset, embeddings, phash_dict)
            self._mark_step_complete("thresholds_learned",
                                     str(self.output_dir / "thresholds" / "thresholds_learned.json"))
        else:
            logger.info("\n[4/7] Thresholds already learned (skipping)...")
            thresholds = self._load_thresholds()
        
        # Step 5: Form clusters
        if not self.state["steps"]["clusters_formed"]:
            logger.info("\n[5/7] Forming duplicate clusters...")
            clusters = self._form_clusters(embeddings, phash_dict, thresholds)
            self._mark_step_complete("clusters_formed",
                                     str(self.output_dir / "duplicates" / "near_duplicate_clusters.json"))
        else:
            logger.info("\n[5/7] Clusters already formed (skipping)...")
            clusters = self._load_clusters()
        
        # Step 6: Generate GPS-blocked splits
        if not self.state["steps"]["splits_created"]:
            logger.info("\n[6/7] Generating GPS-blocked splits...")
            splits = self._generate_splits()
            self._mark_step_complete("splits_created",
                                     str(self.output_dir / "splits" / "gps_blocked_splits.json"))
        else:
            logger.info("\n[6/7] GPS-blocked splits already created (skipping)...")
            splits = self._load_splits()
        
        # Step 7: Validate outputs
        if not self.state["steps"]["validated"]:
            logger.info("\n[7/7] Validating outputs...")
            self._validate_outputs()
            self._mark_step_complete("validated")
        else:
            logger.info("\n[7/7] Outputs already validated (skipping)...")
        
        # Print final summary
        self._print_summary()
        
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 0.5 COMPLETE")
        logger.info("=" * 80)
    
    def _load_dataset(self):
        """Load HuggingFace dataset"""
        if not HAS_DATASETS:
            raise ImportError("datasets required. pip install datasets")
        
        dataset = load_dataset(self.dataset_name, split="train")
        logger.info(f"Loaded {len(dataset)} samples")
        return dataset
    
    def _extract_embeddings(self, dataset):
        """Extract DINOv3 embeddings"""
        extractor = EmbeddingExtractor(mode=self.mode)
        
        # Extract embeddings
        embeddings = extractor.extract_all(dataset)
        
        # Compute pHash
        phash_dict = {}
        if HAS_IMAGEHASH:
            import imagehash
            from PIL import Image
            from tqdm import tqdm
            
            logger.info("Computing pHash for all images...")
            for idx in tqdm(range(len(dataset)), desc="pHash"):
                try:
                    image = dataset[idx]["image"]
                    if not isinstance(image, Image.Image):
                        image = Image.fromarray(image)
                    phash = imagehash.phash(image)
                    phash_dict[idx] = str(phash)
                except Exception as e:
                    logger.warning(f"Failed to compute pHash for sample {idx}: {e}")
        
        return embeddings, phash_dict
    
    def _load_embeddings(self):
        """Load embeddings from cache"""
        # Load from .cache/embeddings/
        cache_dir = Path(".cache/embeddings")
        index_path = cache_dir / "index.json"
        
        if not index_path.exists():
            raise FileNotFoundError("Embedding cache not found")
        
        with open(index_path, 'r') as f:
            index = json.load(f)
        
        embeddings = {}
        import numpy as np
        # Index format: {"0_hash_model": "0_hash_model.npy", ...}
        # Extract sample_id from cache key (first part before underscore)
        for cache_key, filename in index.items():
            try:
                sample_id = int(cache_key.split('_')[0])
                cache_file = cache_dir / filename
                if cache_file.exists():
                    embeddings[sample_id] = np.load(cache_file)
            except (ValueError, IndexError):
                continue
        
        logger.info(f"Loaded {len(embeddings)} embeddings from cache")
        
        # Load pHash (if exists)
        phash_path = self.checkpoint_dir / "phash_cache.json"
        if phash_path.exists():
            with open(phash_path, 'r') as f:
                phash_dict = json.load(f)
                phash_dict = {int(k): v for k, v in phash_dict.items()}
        else:
            phash_dict = {}
        
        return embeddings, phash_dict
    
    def _detect_duplicates(self, dataset, embeddings, phash_dict):
        """Detect duplicates (MD5 + pHash + cosine)"""
        detector = DuplicateDetector()
        results = detector.detect_all(dataset, embeddings, phash_dict)
        
        # Save results
        output_path = self.output_dir / "duplicates" / "detection_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Detection results saved: {output_path}")
        return results
    
    def _load_detection_results(self):
        """Load detection results"""
        path = self.output_dir / "duplicates" / "detection_results.json"
        with open(path, 'r') as f:
            return json.load(f)
    
    def _learn_thresholds(self, dataset, embeddings, phash_dict):
        """Interactive labeling & threshold learning"""
        optimizer = ThresholdOptimizer(mode=self.mode)
        
        checkpoint_path = self.checkpoint_dir / "labeling_checkpoint.json"
        thresholds = optimizer.run_interactive_labeling(
            dataset, embeddings, phash_dict, checkpoint_path=str(checkpoint_path)
        )
        
        # Save thresholds
        output_path = self.output_dir / "thresholds" / "thresholds_learned.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(thresholds, f, indent=2)
        
        logger.info(f"Thresholds saved: {output_path}")
        return thresholds
    
    def _load_thresholds(self):
        """Load learned thresholds"""
        path = self.output_dir / "thresholds" / "thresholds_learned.json"
        with open(path, 'r') as f:
            return json.load(f)
    
    def _form_clusters(self, embeddings, phash_dict, thresholds):
        """Form duplicate clusters using learned thresholds"""
        detector = DuplicateDetector(
            phash_threshold=int(thresholds["phash_threshold"]),
            deep_threshold=float(thresholds["deep_threshold"])
        )
        
        # Build candidate pairs from phash_dict based on learned threshold
        candidate_pairs = []
        phash_threshold = int(thresholds["phash_threshold"])
        
        ids = list(phash_dict.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                id1, id2 = ids[i], ids[j]
                dist = detector.phash_distance(phash_dict[id1], phash_dict[id2])
                if dist <= phash_threshold:
                    candidate_pairs.append((id1, id2, dist))
        
        logger.info(f"Found {len(candidate_pairs)} candidate pairs with pHash ≤ {phash_threshold}")
        
        # Detect semantic duplicates using learned thresholds
        clusters = detector.detect_semantic_duplicates(
            embeddings=embeddings,
            candidate_pairs=candidate_pairs
        )
        
        # Convert to dict format for JSON
        clusters_dict = {
            "metadata": {
                "phash_threshold": int(thresholds["phash_threshold"]),
                "cosine_threshold": float(thresholds["deep_threshold"]),
                "total_clusters": len(clusters),
                "total_samples": sum(len(c.member_ids) for c in clusters)
            },
            "clusters": [c.to_dict() for c in clusters]
        }
        
        # Save clusters
        output_path = self.output_dir / "duplicates" / "near_duplicate_clusters.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(clusters_dict, f, indent=2)
        
        logger.info(f"Clusters saved: {output_path}")
        return clusters
    
    def _load_clusters(self):
        """Load duplicate clusters"""
        path = self.output_dir / "duplicates" / "near_duplicate_clusters.json"
        with open(path, 'r') as f:
            return json.load(f)
    
    def _generate_splits(self):
        """Generate GPS-blocked splits"""
        generator = GPSBlockedSplitGenerator()
        splits = generator.generate_splits(
            output_path=str(self.output_dir / "splits" / "gps_blocked_splits.json")
        )
        return splits
    
    def _load_splits(self):
        """Load GPS-blocked splits"""
        path = self.output_dir / "splits" / "gps_blocked_splits.json"
        with open(path, 'r') as f:
            return json.load(f)
    
    def _validate_outputs(self):
        """Validate all outputs with Pydantic schemas"""
        logger.info("Validating outputs with Pydantic schemas...")
        
        # Validate GPS-blocked splits
        splits_path = self.output_dir / "splits" / "gps_blocked_splits.json"
        if splits_path.exists() and HAS_SCHEMAS:
            try:
                validate_splits_fast(str(splits_path))
                logger.info("  ✅ GPS-blocked splits validated")
            except Exception as e:
                logger.error(f"  ❌ GPS-blocked splits validation failed: {e}")
        
        # Validate duplicate clusters
        clusters_path = self.output_dir / "duplicates" / "near_duplicate_clusters.json"
        if clusters_path.exists() and HAS_SCHEMAS:
            try:
                validate_clusters_fast(str(clusters_path))
                logger.info("  ✅ Duplicate clusters validated")
            except Exception as e:
                logger.error(f"  ❌ Duplicate clusters validation failed: {e}")
        
        logger.info("Validation complete")
    
    def _print_summary(self):
        """Print pipeline summary"""
        print("\n" + "=" * 80)
        print("PHASE 0.5 CALIBRATION SUMMARY")
        print("=" * 80)
        
        print(f"\nMode: {self.mode.upper()}")
        print(f"Dataset: {self.dataset_name}")
        
        print("\nOutputs:")
        for step, output_path in self.state["outputs"].items():
            print(f"  ✅ {step}: {output_path}")
        
        print("\nNext Steps:")
        print("  1. Review outputs in outputs/calibration/")
        print("  2. Update training code to use GPS-blocked splits")
        print("  3. Run Phase 1 training:")
        print("     python -m src.train --config configs/auto_generated/")
        
        print("\n" + "=" * 80)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Phase 0.5 Calibration Pipeline")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "advanced"],
        default="hybrid",
        help="Calibration mode (hybrid: 2-4 hrs, advanced: 8-12 hrs)"
    )
    parser.add_argument(
        "--dataset",
        default="natix-network-org/roadwork",
        help="HuggingFace dataset name"
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/calibration",
        help="Output directory"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint"
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = CalibrationPipeline(
        mode=args.mode,
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        resume=args.resume
    )
    
    pipeline.run()


if __name__ == "__main__":
    main()
