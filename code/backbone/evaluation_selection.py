"""Representation-independent, deterministic validation selection."""
import hashlib


def select_rows(rows, split="test", limit=None):
    if split not in ("test", "validation"):
        raise ValueError("Only test and validation are evaluation splits")
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Evaluation split must be nonempty with unique IDs")
    if limit is None:
        return rows
    if not 0 < limit <= len(rows):
        raise ValueError("Subset limit must be within split size")
    if split == "test" and limit != 1000:
        raise ValueError("Only the user-approved 1000-molecule test subset is supported")
    # Hash ranking depends only on molecule ID, not representation or file order.
    return sorted(rows, key=lambda row: (
        hashlib.sha256(f"qm9-{split}-42:{row['id']}".encode()).hexdigest(),
        str(row["id"])))[:limit]
