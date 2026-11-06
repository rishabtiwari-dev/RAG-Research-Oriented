"""Deterministic ID generation and centralized seeding utilities for Sprint 3.

Guarantees experimental reproducibility:
- Deterministic candidate chunk identifiers based on document identity and position.
- Centralized random seed management across Python and NumPy runtimes.
- Cryptographic content-hashing replacing process-randomized built-in hash().
"""

import hashlib
import os
import random
from typing import Optional


def seed_everything(seed: int) -> None:
    """Seeds all active pseudo-random number generators in the process.

    Args:
        seed (int): The integer seed to initialize random state.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stable_content_hash(text: str, length: int = 16) -> str:
    """Computes a deterministic hex digest from string content.

    Replaces process-randomized Python hash() to ensure cross-run determinism.

    Args:
        text (str): Input text string.
        length (int): Prefix length of the SHA-256 hex string to return.

    Returns:
        str: Deterministic truncated hex digest.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return digest[:length]


def generate_candidate_id(doc_id: str, chunk_index: int) -> str:
    """Generates a stable, reproducible candidate identifier.

    Args:
        doc_id (str): Source canonical document ID (e.g. 'doc_Albert_Einstein').
        chunk_index (int): 0-based chunk sequence index within the document.

    Returns:
        str: Formatted identifier, e.g. 'doc_Albert_Einstein_c002'.
    """
    clean_doc = doc_id.strip() if doc_id else "unknown_doc"
    return f"{clean_doc}_c{chunk_index:03d}"


def generate_pool_id(
    query_id: str,
    retriever_name: str,
    k: int,
    origin: str = "observational",
    seed: Optional[int] = None
) -> str:
    """Generates a unique, reproducible pool identifier.

    Args:
        query_id (str): Unique identifier of the question/query.
        retriever_name (str): Retrieval strategy name (e.g. 'Dense', 'BM25', 'Hybrid').
        k (int): Candidate depth K.
        origin (str): Pool origin ('observational' or 'interventional').
        seed (Optional[int]): Experimental seed if randomized sampling was used.

    Returns:
        str: Canonical pool identifier string.
    """
    clean_q = query_id.strip()
    clean_ret = retriever_name.lower().replace("retriever", "").strip()
    seed_suffix = f"_s{seed}" if seed is not None else ""
    return f"pool_{clean_q}_{clean_ret}_k{k}_{origin}{seed_suffix}"
