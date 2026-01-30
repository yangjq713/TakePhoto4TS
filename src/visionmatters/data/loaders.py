"""
Unified Data Loader with Auto-Download

Supports multiple data sources with automatic download on first access:
- HuggingFace datasets (ETT, Chronos datasets)
- GluonTS/Monash datasets (via Zenodo)
- Local files (CSV, NPY, NPZ)

Usage:
    loader = UnifiedDataLoader(data_root="./data")
    data = loader.load("electricity")  # Auto-downloads if not present
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, field
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DatasetInfo:
    """Information about a dataset."""
    name: str
    source: str  # "huggingface", "gluonts", "zenodo", "local"
    domain: str  # "energy", "traffic", "finance", etc.
    repo_id: Optional[str] = None  # HuggingFace repo
    subset: Optional[str] = None  # HuggingFace subset
    zenodo_record: Optional[str] = None
    zenodo_file: Optional[str] = None
    local_path: Optional[str] = None
    freq: Optional[str] = None  # Time series frequency
    multivariate: bool = True


class DatasetRegistry:
    """Registry of available datasets with download information."""

    # Domain mapping for semantic understanding
    DOMAIN_MAPPING = {
        "electricity": "energy",
        "traffic": "traffic",
        "exchange_rate": "finance",
        "solar_energy": "energy",
        "weather": "weather",
        "ETTh1": "energy",
        "ETTh2": "energy",
        "ETTm1": "energy",
        "ETTm2": "energy",
        "m4_hourly": "general",
        "m4_daily": "general",
        "m4_weekly": "general",
        "m4_monthly": "general",
    }

    # HuggingFace datasets
    HF_DATASETS = {
        "ETTh1": DatasetInfo(
            name="ETTh1",
            source="huggingface",
            domain="energy",
            repo_id="ETTh1",
            freq="H",
        ),
        "ETTh2": DatasetInfo(
            name="ETTh2",
            source="huggingface",
            domain="energy",
            repo_id="ETTh2",
            freq="H",
        ),
        "ETTm1": DatasetInfo(
            name="ETTm1",
            source="huggingface",
            domain="energy",
            repo_id="ETTm1",
            freq="15T",
        ),
        "ETTm2": DatasetInfo(
            name="ETTm2",
            source="huggingface",
            domain="energy",
            repo_id="ETTm2",
            freq="15T",
        ),
    }

    # GluonTS datasets (auto-download from Zenodo)
    GLUONTS_DATASETS = {
        "electricity": DatasetInfo(
            name="electricity",
            source="gluonts",
            domain="energy",
            freq="H",
        ),
        "traffic": DatasetInfo(
            name="traffic",
            source="gluonts",
            domain="traffic",
            freq="H",
        ),
        "exchange_rate": DatasetInfo(
            name="exchange_rate",
            source="gluonts",
            domain="finance",
            freq="D",
        ),
        "solar_energy": DatasetInfo(
            name="solar_energy",
            source="gluonts",
            domain="energy",
            freq="H",
        ),
        "m4_hourly": DatasetInfo(
            name="m4_hourly",
            source="gluonts",
            domain="general",
            freq="H",
            multivariate=False,
        ),
        "m4_daily": DatasetInfo(
            name="m4_daily",
            source="gluonts",
            domain="general",
            freq="D",
            multivariate=False,
        ),
    }

    @classmethod
    def get_all_datasets(cls) -> Dict[str, DatasetInfo]:
        """Get all registered datasets."""
        all_datasets = {}
        all_datasets.update(cls.HF_DATASETS)
        all_datasets.update(cls.GLUONTS_DATASETS)
        return all_datasets

    @classmethod
    def get_dataset_info(cls, name: str) -> Optional[DatasetInfo]:
        """Get info for a specific dataset."""
        all_datasets = cls.get_all_datasets()
        return all_datasets.get(name)

    @classmethod
    def list_datasets(cls) -> List[str]:
        """List all available dataset names."""
        return list(cls.get_all_datasets().keys())

    @classmethod
    def list_by_domain(cls, domain: str) -> List[str]:
        """List datasets by domain."""
        return [
            name for name, info in cls.get_all_datasets().items()
            if info.domain == domain
        ]


class UnifiedDataLoader:
    """
    Unified data loader with automatic download.

    Downloads datasets on first access and caches them locally.
    Supports multiple formats and sources.
    """

    def __init__(
        self,
        data_root: str = "./data",
        cache_dir: Optional[str] = None,
        force_download: bool = False,
    ):
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_root / ".cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.force_download = force_download
        self._loaded_datasets: Dict[str, List[Dict]] = {}

    def load(
        self,
        dataset_name: str,
        split: str = "train",
        max_samples: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Load a dataset, downloading if necessary.

        Args:
            dataset_name: Name of the dataset to load
            split: Data split ("train", "test", "val")
            max_samples: Maximum number of samples to load

        Returns:
            List of dictionaries with keys:
            - "values": np.ndarray of shape (C, T)
            - "domain": str domain label
            - "item_id": str identifier
            - "freq": str frequency (optional)
        """
        cache_key = f"{dataset_name}_{split}"
        if cache_key in self._loaded_datasets and not self.force_download:
            data = self._loaded_datasets[cache_key]
            return data[:max_samples] if max_samples else data

        # Get dataset info
        info = DatasetRegistry.get_dataset_info(dataset_name)
        if info is None:
            # Try loading as local file
            return self._load_local(dataset_name, max_samples)

        # Load based on source
        if info.source == "huggingface":
            data = self._load_huggingface(info, split)
        elif info.source == "gluonts":
            data = self._load_gluonts(info, split)
        elif info.source == "zenodo":
            data = self._load_zenodo(info, split)
        else:
            raise ValueError(f"Unknown source: {info.source}")

        # Cache and return
        self._loaded_datasets[cache_key] = data
        return data[:max_samples] if max_samples else data

    def _load_huggingface(
        self,
        info: DatasetInfo,
        split: str,
    ) -> List[Dict[str, Any]]:
        """Load dataset from HuggingFace."""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Please install datasets: pip install datasets")

        logger.info(f"Loading {info.name} from HuggingFace...")

        # ETT datasets are commonly available
        if info.name.startswith("ETT"):
            return self._load_ett_dataset(info, split)

        # Generic HuggingFace loading
        try:
            ds = load_dataset(
                info.repo_id,
                info.subset,
                split=split,
                cache_dir=str(self.cache_dir),
            )
            return self._convert_hf_dataset(ds, info)
        except Exception as e:
            logger.warning(f"Failed to load from HuggingFace: {e}")
            return self._load_ett_dataset(info, split)

    def _load_ett_dataset(
        self,
        info: DatasetInfo,
        split: str,
    ) -> List[Dict[str, Any]]:
        """Load ETT dataset (commonly used benchmark)."""
        import pandas as pd
        from huggingface_hub import hf_hub_download

        # Download ETT data
        try:
            file_path = hf_hub_download(
                repo_id="thuml/Time-Series-Library",
                filename=f"ETT-small/{info.name}.csv",
                repo_type="dataset",
                cache_dir=str(self.cache_dir),
            )
        except Exception:
            # Fallback: try direct download
            file_path = self._download_ett_fallback(info.name)

        df = pd.read_csv(file_path)

        # Split data
        n = len(df)
        if split == "train":
            df = df.iloc[:int(n * 0.7)]
        elif split == "val":
            df = df.iloc[int(n * 0.7):int(n * 0.85)]
        else:  # test
            df = df.iloc[int(n * 0.85):]

        # Convert to standard format
        if "date" in df.columns:
            df = df.drop(columns=["date"])

        values = df.values.T.astype(np.float32)  # (C, T)

        return [{
            "values": values,
            "domain": info.domain,
            "item_id": info.name,
            "freq": info.freq,
        }]

    def _download_ett_fallback(self, name: str) -> str:
        """Fallback download for ETT datasets."""
        import urllib.request

        url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
        save_path = self.cache_dir / f"{name}.csv"

        if not save_path.exists():
            logger.info(f"Downloading {name} from GitHub...")
            urllib.request.urlretrieve(url, save_path)

        return str(save_path)

    def _load_gluonts(
        self,
        info: DatasetInfo,
        split: str,
    ) -> List[Dict[str, Any]]:
        """Load dataset from GluonTS (auto-downloads from Zenodo)."""
        try:
            from gluonts.dataset.repository import get_dataset
        except ImportError:
            raise ImportError("Please install gluonts: pip install gluonts")

        logger.info(f"Loading {info.name} from GluonTS...")

        # GluonTS handles download automatically
        dataset = get_dataset(info.name, regenerate=False)

        # Select split
        if split == "train":
            data_iter = dataset.train
        else:
            data_iter = dataset.test

        # Convert to standard format
        records = []
        for entry in data_iter:
            target = np.array(entry["target"], dtype=np.float32)
            if target.ndim == 1:
                target = target.reshape(1, -1)

            records.append({
                "values": target,
                "domain": info.domain,
                "item_id": str(entry.get("item_id", len(records))),
                "freq": info.freq or str(dataset.metadata.freq),
            })

        return records

    def _load_zenodo(
        self,
        info: DatasetInfo,
        split: str,
    ) -> List[Dict[str, Any]]:
        """Load dataset from Zenodo."""
        raise NotImplementedError("Zenodo loading not yet implemented")

    def _load_local(
        self,
        path: str,
        max_samples: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Load local file (CSV, NPY, NPZ)."""
        path = Path(path)
        if not path.exists():
            path = self.data_root / path

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        if path.suffix == ".csv":
            return self._load_csv(path)
        elif path.suffix in [".npy", ".npz"]:
            return self._load_numpy(path)
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")

    def _load_csv(self, path: Path) -> List[Dict[str, Any]]:
        """Load CSV file."""
        import pandas as pd

        df = pd.read_csv(path)

        # Remove date column if present
        if "date" in df.columns:
            df = df.drop(columns=["date"])
        elif df.columns[0].lower() in ["date", "time", "timestamp"]:
            df = df.iloc[:, 1:]

        values = df.values.T.astype(np.float32)

        return [{
            "values": values,
            "domain": "unknown",
            "item_id": path.stem,
        }]

    def _load_numpy(self, path: Path) -> List[Dict[str, Any]]:
        """Load NumPy file."""
        if path.suffix == ".npz":
            data = np.load(path)
            values = data["values"] if "values" in data else data[data.files[0]]
        else:
            values = np.load(path)

        if values.ndim == 1:
            values = values.reshape(1, -1)

        return [{
            "values": values.astype(np.float32),
            "domain": "unknown",
            "item_id": path.stem,
        }]

    def _convert_hf_dataset(
        self,
        ds,
        info: DatasetInfo,
    ) -> List[Dict[str, Any]]:
        """Convert HuggingFace dataset to standard format."""
        records = []
        for item in ds:
            if "target" in item:
                target = np.array(item["target"], dtype=np.float32)
            elif "values" in item:
                target = np.array(item["values"], dtype=np.float32)
            else:
                continue

            if target.ndim == 1:
                target = target.reshape(1, -1)

            records.append({
                "values": target,
                "domain": info.domain,
                "item_id": str(item.get("item_id", len(records))),
                "freq": info.freq,
            })

        return records


class MultiDatasetLoader:
    """
    Load and mix multiple datasets with configurable weights.

    Usage:
        loader = MultiDatasetLoader(
            data_root="./data",
            datasets=["electricity", "traffic"],
            weights=[1.0, 0.5],
        )
        all_data = loader.all_data
    """

    def __init__(
        self,
        data_root: str,
        datasets: List[str],
        weights: Optional[List[float]] = None,
        split: str = "train",
    ):
        self.loader = UnifiedDataLoader(data_root)
        self.datasets = datasets
        self.weights = weights or [1.0] * len(datasets)
        self.split = split

        # Load all datasets
        self.all_data: List[Dict[str, Any]] = []
        self.dataset_indices: List[int] = []

        for i, ds_name in enumerate(datasets):
            try:
                data = self.loader.load(ds_name, split=split)
                self.all_data.extend(data)
                self.dataset_indices.extend([i] * len(data))
                logger.info(f"Loaded {len(data)} samples from {ds_name}")
            except Exception as e:
                logger.warning(f"Failed to load {ds_name}: {e}")

        logger.info(
            f"Total: {len(self.all_data)} samples from {len(datasets)} datasets"
        )

    def get_sample_weights(self) -> np.ndarray:
        """Get sampling weights for each sample."""
        sample_weights = np.zeros(len(self.all_data))
        for i, ds_idx in enumerate(self.dataset_indices):
            sample_weights[i] = self.weights[ds_idx]
        return sample_weights / sample_weights.sum()
