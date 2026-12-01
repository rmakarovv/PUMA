"""GPU accounting reused from the verified two-GPU LoRA launcher."""
import json
import os
import subprocess
import time
import torch
import torch.distributed as dist
from puma_adapter import gathered
from benchmark_mdlm_batch import gpu_process_snapshot

def append_json(path, value):
    with open(path, "a", buffering=1) as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


class GPUMonitor:
    def __init__(self, out, device):
        self.rank, self.device = dist.get_rank(), device
        self.out = out
        # PyTorch returns the bare UUID here; nvidia-smi -i requires GPU- prefix.
        self.uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
        self.job_pids = set(gathered(os.getpid()))
        self.started = time.monotonic()
        self.max_external_bytes = 0
        self.sharing_detected = False
        self.telemetry_complete = True

    def sample(self, phase, step, physical=False, **extra):
        free, total = torch.cuda.mem_get_info(self.device)
        self.max_external_bytes = max(self.max_external_bytes, total - free - torch.cuda.memory_reserved(self.device))
        result = dict(rank=self.rank, pid=os.getpid(), gpu_uuid=self.uuid,
                      device=str(self.device), phase=phase, step=step,
                      elapsed_seconds=time.monotonic() - self.started,
                      allocated_gib=torch.cuda.memory_allocated(self.device) / 1024**3,
                      reserved_gib=torch.cuda.memory_reserved(self.device) / 1024**3,
                      peak_allocated_gib=torch.cuda.max_memory_allocated(self.device) / 1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved(self.device) / 1024**3,
                      device_used_gib=(total - free) / 1024**3,
                      free_gib=free / 1024**3, total_gib=total / 1024**3, **extra)
        if physical:
            try:
                snapshot_info = gpu_process_snapshot(self.uuid)
                # HF saves RNG states for all visible allocated devices, which
                # can create a small context for the peer worker on this GPU.
                # That peer is part of this job, not external GPU contention.
                snapshot_info["job_worker_pids"] = sorted(self.job_pids)
                snapshot_info["foreign_pids"] = [p["pid"] for p in snapshot_info["processes"]
                                                   if p["pid"] not in self.job_pids]
                result["process_snapshot"] = snapshot_info
                self.sharing_detected |= bool(snapshot_info["foreign_pids"])
                snapshot = subprocess.run(
                    ["nvidia-smi", "-i", self.uuid,
                     "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True, timeout=10)
                result["nvidia_smi_fields"] = ["memory_used_mib", "memory_total_mib", "gpu_util_percent", "memory_util_percent"]
                result["nvidia_smi_values"] = [v.strip() for v in snapshot.stdout.strip().split(",")]
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.telemetry_complete = False
                result["telemetry_error"] = str(exc)
        append_json(self.out / f"vram_rank_{self.rank}.jsonl", result)
        if physical:
            print("VRAM", json.dumps(result), flush=True)
        return result

