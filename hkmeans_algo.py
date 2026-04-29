"""
K-means and hierarchical K-means: KMeansResult, HierarchicalKMeansResult,
k_means, k_means_hierarchical.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

import numpy as np


def euclidean_sq(dim: int, x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x[:dim], dtype=np.float32) - np.asarray(y[:dim], dtype=np.float32)
    return float(np.dot(diff, diff))


def centroid(dim: int, x: List[float]) -> List[float]:
    x_arr = np.array(x, dtype=np.float32)
    n = len(x) // dim
    x_arr = x_arr.reshape(n, dim)
    return np.mean(x_arr, axis=0).tolist()


INF = float("inf")  # Sentinel for "no centroid assigned yet" in Lloyd search
INIT_RNG_SEED = 563187298  # Reproducible k-means++-style picks


@dataclass
class KMeansResult:
    num_clusters: int = 0
    centroids_flat: List[float] = field(default_factory=list)
    assignments_flat: List[int] = field(default_factory=list)
    iterations_run: int = 0
    converged: bool = False


def _pick_initial_centroids(
    dim: int,
    dataset: np.ndarray,
    k: int,
    samples_per_cluster: int,
) -> np.ndarray:
    """Random distinct points as initial centroids."""
    n = dataset.shape[0]
    if k * dim >= dataset.size:  # More clusters than points
        return dataset.copy()
    n_candidates = min(n, samples_per_cluster * k)  # Pool of candidate rows
    rng = np.random.default_rng(INIT_RNG_SEED)
    indices = np.arange(n, dtype=np.intp)
    rng.shuffle(indices)
    indices = indices[:n_candidates]
    centroids = []
    seen = []  # Avoid duplicate points as separate centroids
    for idx in indices:
        point = dataset[idx]
        if len(centroids) >= k:
            break
        skip = False
        for c in seen:
            if euclidean_sq(dim, point, c) == 0.0:
                skip = True
                break
        if skip:
            continue
        seen.append(point.copy())
        centroids.append(point)
    if not centroids:
        return dataset[:k].copy()
    return np.array(centroids, dtype=np.float32).reshape(-1, dim)


def _step_lloyd(
    dim: int,
    dataset: np.ndarray,
    centroids: np.ndarray,
    assignments: np.ndarray,
    nd: Optional[int] = None,
    neighbourhoods: Optional[List[List[int]]] = None,
) -> bool:
    """One Lloyd step. Returns True if assignments changed."""
    if nd is None:
        nd = dataset.shape[0]
    n, k = dataset.shape[0], centroids.shape[0]
    next_centroids = np.zeros_like(centroids)
    counts = np.zeros(k, dtype=np.int64)
    changed = False
    for i in range(min(nd, n)):
        if neighbourhoods is not None:  # Local search: only neighbour centroids
            curr_j = assignments[i]
            best_j = curr_j
            min_dsq = euclidean_sq(dim, dataset[i], centroids[curr_j])
            for j in neighbourhoods[curr_j]:
                dsq = euclidean_sq(dim, dataset[i], centroids[j])
                if dsq < min_dsq:
                    min_dsq = dsq
                    best_j = j
        else:
            best_j = 0
            min_dsq = INF
            for j in range(k):
                dsq = euclidean_sq(dim, dataset[i], centroids[j])
                if dsq < min_dsq:
                    min_dsq = dsq
                    best_j = j
        if assignments[i] != best_j:
            changed = True
        assignments[i] = best_j
        counts[best_j] += 1
        next_centroids[best_j] += dataset[i]
    for j in range(k):
        if counts[j] > 0:
            centroids[j] = next_centroids[j] / counts[j]  # Mean of assigned points
    return changed


def _compute_neighbourhoods(
    dim: int,
    centroids: np.ndarray,
    clusters_per_neighbourhood: int,
) -> List[List[int]]:
    """For each cluster, list of nearest cluster indices (including self)."""
    k = centroids.shape[0]
    # max-heap of (distance, j) for each i - we want smallest distances
    from heapq import heappush, heappop
    neighbourhoods = [[] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            dsq = euclidean_sq(dim, centroids[i], centroids[j])
            if len(neighbourhoods[i]) < clusters_per_neighbourhood:
                heappush(neighbourhoods[i], (-dsq, j))  # Negate for max-heap via min-heap
            elif -neighbourhoods[i][0][0] > dsq:
                heappop(neighbourhoods[i])
                heappush(neighbourhoods[i], (-dsq, j))
    result = []
    for i in range(k):
        result.append(sorted([j for _, j in neighbourhoods[i]]))
    return result


def k_means(
    dim: int,
    dataset: Union[List[float], np.ndarray],
    k: Optional[int] = None,
    initial_centroids: Optional[Union[List[float], np.ndarray]] = None,
    max_iterations: int = 16,
    samples_per_cluster: int = 256,
) -> KMeansResult:
    """
    K-means. Call as k_means(dim, dataset, k) or
    k_means(dim, dataset, initial_centroids=centroids, max_iterations=..., samples_per_cluster=...).
    """
    if isinstance(dataset, list):
        data = np.array(dataset, dtype=np.float32).reshape(-1, dim)
    else:
        data = np.asarray(dataset, dtype=np.float32).reshape(-1, dim)
    n = data.shape[0]

    if initial_centroids is not None:
        if isinstance(initial_centroids, list):
            cents = np.array(initial_centroids, dtype=np.float32).reshape(-1, dim)
        else:
            cents = np.asarray(initial_centroids, dtype=np.float32).reshape(-1, dim)
        k = cents.shape[0]
    else:
        if k is None:
            raise ValueError("k or initial_centroids required")
        if k * dim >= data.size:  # Trivial: one point per cluster
            return KMeansResult(
                num_clusters=n,
                centroids_flat=data.ravel().tolist(),
                assignments_flat=list(range(n)),
                iterations_run=0,
                converged=True,
            )
        cents = _pick_initial_centroids(dim, data, k, samples_per_cluster)
        k = cents.shape[0]

    if k == 1:
        c = centroid(dim, data.ravel().tolist())
        return KMeansResult(
            num_clusters=1,
            centroids_flat=c,
            assignments_flat=[0] * n,
            iterations_run=0,
            converged=True,
        )
    if k >= n:
        return KMeansResult(
            num_clusters=n,
            centroids_flat=data.ravel().tolist(),
            assignments_flat=list(range(n)),
            iterations_run=0,
            converged=True,
        )

    nd = min(n, samples_per_cluster * k)  # Subsample rows for most Lloyd iterations (speed)
    assignments = np.zeros(n, dtype=np.intp)
    converged = False
    it = 0
    for it in range(max_iterations - 1):
        if not _step_lloyd(dim, data, cents, assignments, nd):
            converged = True
            break
    _step_lloyd(dim, data, cents, assignments, n)  # Final pass on all points
    return KMeansResult(
        num_clusters=k,
        centroids_flat=cents.ravel().tolist(),
        assignments_flat=assignments.tolist(),
        iterations_run=it + 1,
        converged=converged,
    )


@dataclass
class HierarchicalKMeansResult:
    """Per-cluster assignments and flat views."""

    _centroids: List[List[float]] = field(default_factory=list)  # per-cluster list of dim floats
    _assignments: List[List[int]] = field(default_factory=list)  # per-cluster list of point indices

    @classmethod
    def from_kmeans_result(cls, result: KMeansResult, dim: int) -> "HierarchicalKMeansResult":
        k = result.num_clusters
        flat_a = result.assignments_flat
        flat_c = result.centroids_flat
        assignments = [[] for _ in range(k)]
        for i, c in enumerate(flat_a):
            assignments[c].append(i)
        for a in assignments:
            a.sort()
        centroids = []
        for i in range(k):
            centroids.append(flat_c[i * dim : (i + 1) * dim])
        return cls(_centroids=centroids, _assignments=assignments)

    def num_clusters(self) -> int:
        return len(self._centroids)

    def effective_k(self) -> int:
        return sum(1 for a in self._assignments if a)

    def cluster_sizes(self) -> List[int]:
        return [len(a) for a in self._assignments]

    def centroids_flat(self) -> List[float]:
        if not self._centroids:
            return []
        dim = len(self._centroids[0])
        out = []
        for c in self._centroids:
            out.extend(c)
        return out

    def assignments_flat(self) -> List[int]:
        if not self._assignments:
            return []
        n = sum(len(a) for a in self._assignments)
        out = [0] * n
        for i, a in enumerate(self._assignments):
            for j in a:
                out[j] = i
        return out

    def assignments(self) -> List[List[int]]:
        return self._assignments

    def copy_cluster_points(self, dim: int, cluster: int, dataset: Union[List[float], np.ndarray]) -> np.ndarray:
        """Return array of points in cluster (n_points, dim)."""
        if isinstance(dataset, list):
            data = np.array(dataset, dtype=np.float32).reshape(-1, dim)
        else:
            data = np.asarray(dataset, dtype=np.float32).reshape(-1, dim)
        indices = self._assignments[cluster]
        return data[indices].copy()

    def update_assignments_with_recursive_split(
        self,
        dim: int,
        cluster: int,
        split_result: "HierarchicalKMeansResult",
    ) -> None:
        """Replace one cluster by sub-clusters from split_result."""
        cluster_indices = self._assignments[cluster]
        n_new = split_result.num_clusters()
        # new centroids: replace cluster with split_result's centroids
        self._centroids[cluster] = split_result._centroids[0]
        for i in range(1, n_new):
            self._centroids.append(split_result._centroids[i])
        # new assignments: map split_result point indices (local to cluster) to global
        new_assignments = [[] for _ in range(n_new)]
        for local_idx, c in enumerate(split_result.assignments_flat()):
            global_idx = cluster_indices[local_idx]
            new_assignments[c].append(global_idx)
        for a in new_assignments:
            a.sort()
        self._assignments[cluster] = new_assignments[0]
        for i in range(1, n_new):
            self._assignments.append(new_assignments[i])


def k_means_local(
    dim: int,
    dataset: np.ndarray,
    centroids: np.ndarray,
    assignments: np.ndarray,
    max_k: int,
    max_iterations: int,
    samples_per_cluster: int,
) -> KMeansResult:
    """Lloyd with neighbourhood search."""
    k = centroids.shape[0]
    n = dataset.shape[0]
    if k == 1 or k >= n:
        return KMeansResult(
            num_clusters=k,
            centroids_flat=centroids.ravel().tolist(),
            assignments_flat=assignments.tolist(),
            iterations_run=0,
            converged=True,
        )
    neighbourhoods = _compute_neighbourhoods(dim, centroids, max_k)
    cents = centroids.copy()
    a = assignments.copy()
    nd = min(n, samples_per_cluster * k)
    converged = False
    for it in range(max_iterations - 1):
        if not _step_lloyd(dim, dataset, cents, a, nd, neighbourhoods):
            converged = True
            break
    _step_lloyd(dim, dataset, cents, a, n, neighbourhoods)
    return KMeansResult(
        num_clusters=k,
        centroids_flat=cents.ravel().tolist(),
        assignments_flat=a.tolist(),
        iterations_run=it + 1,
        converged=converged,
    )


def k_means_hierarchical(
    dim: int,
    dataset: Union[List[float], np.ndarray],
    target_size: int = 384,
    max_k: int = 128,
    max_fixup_iterations: int = 6,
    samples_per_cluster: int = 256,
    depth: int = 0,
) -> HierarchicalKMeansResult:
    """Hierarchical k-means: split until cluster size <= target_size."""
    if isinstance(dataset, list):
        data = np.array(dataset, dtype=np.float32).reshape(-1, dim)
    else:
        data = np.asarray(dataset, dtype=np.float32).reshape(-1, dim)
    n = data.shape[0]

    if n <= target_size:
        return HierarchicalKMeansResult()

    k = max(2, min(max_k, (n + target_size // 2) // target_size))  # Number of top-level clusters
    initial = _pick_initial_centroids(dim, data, k, samples_per_cluster)
    result = k_means(
        dim, data, initial_centroids=initial,
        max_iterations=2 * max_fixup_iterations,
        samples_per_cluster=samples_per_cluster,
    )
    hierarchical = HierarchicalKMeansResult.from_kmeans_result(result, dim)
    if hierarchical.effective_k() == 1:
        return hierarchical

    counts = hierarchical.cluster_sizes()
    for c in range(len(counts)):
        if 100 * counts[c] > 134 * target_size:  # Split oversized clusters (~4/3 * target)
            cluster_data = hierarchical.copy_cluster_points(dim, c, data)
            split = k_means_hierarchical(
                dim, cluster_data,
                target_size=target_size, max_k=max_k,
                max_fixup_iterations=max_fixup_iterations,
                samples_per_cluster=samples_per_cluster,
                depth=depth + 1,
            )
            if split.num_clusters() > 0:
                hierarchical.update_assignments_with_recursive_split(dim, c, split)

    if depth == 0:
        flat_centroids = np.array(hierarchical.centroids_flat(), dtype=np.float32).reshape(-1, dim)
        flat_assignments = np.array(hierarchical.assignments_flat(), dtype=np.intp)
        local_result = k_means_local(
            dim, data, flat_centroids, flat_assignments,
            max_k, max_fixup_iterations, samples_per_cluster,
        )
        hierarchical = HierarchicalKMeansResult.from_kmeans_result(local_result, dim)

    return hierarchical
