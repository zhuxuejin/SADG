"""Training-phase timing and PyTorch CUDA allocator peaks.

These are process allocator measurements, not device-wide GPU usage. Callers
must release previous batch outputs and gradients before starting an epoch.
"""
import time

import torch


GB_BYTES = 1_000_000_000
GIB_BYTES = 1_073_741_824


def training_resource_scope(device):
    """Serializable measurement definitions shared by provenance and summaries."""
    return {
        "device": str(torch.device(device)),
        "time_unit": "seconds",
        "memory_unit": "bytes",
        "gb_bytes": GB_BYTES,
        "gib_bytes": GIB_BYTES,
        "timing_scope": (
            "training graph/prior loading, sampling, encoding, forward/backward, "
            "gradient clipping and optimizer steps; excludes preprocessing, "
            "validation, checkpoint writing and epoch-start cache clearing"
        ),
        "memory_scope": (
            "PyTorch CUDA allocator peaks during the training phase, including "
            "resident model, optimizer state, gradients and batch intermediates; "
            "excludes validation/preprocessing measurements; not device-wide GPU usage"
        ),
        "cache_policy": (
            "synchronize and release inactive CUDA cache before each epoch, outside "
            "the timer, then reset peaks; live model/optimizer allocations remain"
        ),
        "reserved_memory_note": (
            "reserved bytes include allocator cache and fragmentation and depend on "
            "allocator state; they are not live tensor bytes or device-wide usage"
        ),
        "cpu_memory_policy": "CUDA peak values are null on CPU; host memory is not measured",
    }


def start_epoch_resources(device):
    """Reset CUDA peaks after synchronization/cache cleanup, then start timing."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        # Validation and preceding candidates can leave inactive cache behind.
        # Empty only inactive blocks: resident model/optimizer storage is kept.
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def finish_epoch_resources(device, started_at):
    """Finish before validation; retain raw bytes and explicit GB/GiB values."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started_at
    allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    return {
        "train_seconds": elapsed,
        "cuda_peak_allocated_bytes": allocated,
        "cuda_peak_reserved_bytes": reserved,
        "cuda_peak_allocated_gb": None if allocated is None else allocated / GB_BYTES,
        "cuda_peak_reserved_gb": None if reserved is None else reserved / GB_BYTES,
        "cuda_peak_allocated_gib": None if allocated is None else allocated / GIB_BYTES,
        "cuda_peak_reserved_gib": None if reserved is None else reserved / GIB_BYTES,
    }


def summarize_training_resources(history, device):
    """Aggregate one candidate's completed epochs, never a beta-search total."""
    rows = list(history)
    if not rows:
        raise ValueError("At least one measured training epoch is required")
    total = sum(float(row["train_seconds"]) for row in rows)
    is_cuda = torch.device(device).type == "cuda"
    # An incomplete measurement must not masquerade as a measured zero/peak.
    allocated = [row.get("cuda_peak_allocated_bytes") for row in rows]
    reserved = [row.get("cuda_peak_reserved_bytes") for row in rows]
    peak_allocated = max(allocated) if is_cuda and all(x is not None for x in allocated) else None
    peak_reserved = max(reserved) if is_cuda and all(x is not None for x in reserved) else None
    return {
        "epochs_completed": len(rows),
        "mean_epoch_train_seconds": total / len(rows),
        "total_train_seconds": total,
        "max_cuda_peak_allocated_bytes": peak_allocated,
        "max_cuda_peak_reserved_bytes": peak_reserved,
        "max_cuda_peak_allocated_gb": None if peak_allocated is None else peak_allocated / GB_BYTES,
        "max_cuda_peak_reserved_gb": None if peak_reserved is None else peak_reserved / GB_BYTES,
        "max_cuda_peak_allocated_gib": None if peak_allocated is None else peak_allocated / GIB_BYTES,
        "max_cuda_peak_reserved_gib": None if peak_reserved is None else peak_reserved / GIB_BYTES,
        "aggregation_scope": "all completed training epochs of this one candidate fit; excludes other beta candidates",
        "measurement": training_resource_scope(device),
    }
