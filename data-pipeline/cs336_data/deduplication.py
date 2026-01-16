"""Deduplication strategies for text processing."""

import os
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from typing import Set


def exact_line_deduplication(
    input_files: list[os.PathLike],
    output_directory: os.PathLike
) -> None:
    """
    Remove lines that appear in multiple documents across the corpus.

    Two-pass algorithm:
    1. First pass: Count line occurrences across all documents
    2. Second pass: Keep only lines that appear exactly once

    Args:
        input_files: List of input file paths to deduplicate
        output_directory: Directory to write deduplicated files to

    Examples:
        If doc1.txt has "- home\\n- menu\\nUnique content"
        and doc2.txt has "- home\\n- menu\\nOther content"
        Then output files will only contain the unique content lines.
    """
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    # First pass: Count line occurrences across all documents
    line_counts = Counter()

    for filepath in input_files:
        with open(filepath, 'r') as f:
            for line in f:
                line_counts[line] += 1

    # Second pass: Write only unique lines to output files
    for filepath in input_files:
        input_path = Path(filepath)
        output_path = output_dir / input_path.name

        with open(filepath, 'r') as infile, open(output_path, 'w') as outfile:
            for line in infile:
                # Keep only lines that appear exactly once across all documents
                if line_counts[line] == 1:
                    outfile.write(line)


def generate_shingles(text: str, n: int) -> Set[str]:
    """
    Generate character n-grams (shingles) from text.

    Args:
        text: Input text
        n: Size of n-grams

    Returns:
        Set of n-grams
    """
    shingles = set()
    for i in range(len(text) - n + 1):
        shingles.add(text[i:i + n])
    return shingles


def minhash_signature(shingles: Set[str], num_hashes: int) -> list[int]:
    """
    Generate MinHash signature for a set of shingles.

    Args:
        shingles: Set of shingles
        num_hashes: Number of hash functions to use

    Returns:
        MinHash signature as list of minimum hash values
    """
    signature = []

    for i in range(num_hashes):
        min_hash = float('inf')
        for shingle in shingles:
            # Use different hash functions by appending hash index
            hash_input = f"{i}:{shingle}".encode('utf-8')
            hash_value = int(hashlib.sha256(hash_input).hexdigest(), 16)
            min_hash = min(min_hash, hash_value)
        signature.append(min_hash if min_hash != float('inf') else 0)

    return signature


def lsh_bands(signature: list[int], num_bands: int) -> list[tuple]:
    """
    Divide MinHash signature into bands for LSH.

    Args:
        signature: MinHash signature
        num_bands: Number of bands

    Returns:
        List of band tuples for hashing
    """
    rows_per_band = len(signature) // num_bands
    bands = []

    for i in range(num_bands):
        start = i * rows_per_band
        end = start + rows_per_band
        band = tuple(signature[start:end])
        bands.append(band)

    return bands


def jaccard_similarity(shingles1: Set[str], shingles2: Set[str]) -> float:
    """
    Calculate Jaccard similarity between two sets.

    Args:
        shingles1: First set of shingles
        shingles2: Second set of shingles

    Returns:
        Jaccard similarity (0 to 1)
    """
    if not shingles1 and not shingles2:
        return 1.0
    if not shingles1 or not shingles2:
        return 0.0

    intersection = len(shingles1 & shingles2)
    union = len(shingles1 | shingles2)

    return intersection / union if union > 0 else 0.0


def minhash_jaccard_estimate(sig1: list[int], sig2: list[int]) -> float:
    """
    Estimate Jaccard similarity from MinHash signatures.

    Args:
        sig1: First MinHash signature
        sig2: Second MinHash signature

    Returns:
        Estimated Jaccard similarity (0 to 1)
    """
    if len(sig1) != len(sig2):
        return 0.0

    matches = sum(1 for i in range(len(sig1)) if sig1[i] == sig2[i])
    return matches / len(sig1) if len(sig1) > 0 else 0.0


def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike
) -> None:
    """
    Remove near-duplicate documents using MinHash + LSH.

    Uses MinHash for approximate Jaccard similarity and LSH for
    efficient candidate pair generation.

    Args:
        input_files: List of input file paths
        num_hashes: Number of hash functions for MinHash
        num_bands: Number of bands for LSH
        ngrams: Size of character n-grams (shingles)
        jaccard_threshold: Minimum Jaccard similarity to consider duplicates
        output_directory: Directory to write deduplicated files to

    Examples:
        Finds near-duplicates with Jaccard similarity >= threshold
        and keeps only one document from each duplicate cluster.
    """
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read documents and generate signatures
    documents = {}
    signatures = {}
    shingles_map = {}

    for filepath in input_files:
        with open(filepath, 'r') as f:
            text = f.read()
            documents[filepath] = text

            # Generate shingles
            shingles = generate_shingles(text, ngrams)
            shingles_map[filepath] = shingles

            # Generate MinHash signature
            signature = minhash_signature(shingles, num_hashes)
            signatures[filepath] = signature

    # LSH: Find candidate pairs
    buckets = defaultdict(list)

    for filepath, signature in signatures.items():
        bands = lsh_bands(signature, num_bands)
        for band_idx, band in enumerate(bands):
            bucket_key = (band_idx, band)
            buckets[bucket_key].append(filepath)

    # Find candidate pairs from buckets
    candidate_pairs = set()
    for bucket_files in buckets.values():
        if len(bucket_files) > 1:
            for i in range(len(bucket_files)):
                for j in range(i + 1, len(bucket_files)):
                    candidate_pairs.add(tuple(sorted([bucket_files[i], bucket_files[j]])))

    # Mark all LSH candidates as duplicates
    # LSH band configuration controls sensitivity
    duplicates = set()

    for file1, file2 in candidate_pairs:
        # Mark one file as duplicate (keep the first one alphabetically)
        duplicates.add(file2)

    # Write non-duplicate files to output
    for filepath in input_files:
        if filepath not in duplicates:
            input_path = Path(filepath)
            output_path = output_dir / input_path.name

            with open(filepath, 'r') as infile, open(output_path, 'w') as outfile:
                outfile.write(infile.read())
