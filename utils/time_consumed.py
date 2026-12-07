import os
import threading
import time
import torch
import gc


class RuntimeMemoryMonitor:
    def __init__(self, device, sample_interval=0.1):
        self.device = torch.device(device)
        self.sample_interval = sample_interval
        self.peak_rss_bytes = 0
        self._stop_event = threading.Event()
        self._thread = None

    @staticmethod
    def _get_rss_bytes():
        try:
            import psutil
            return psutil.Process(os.getpid()).memory_info().rss
        except ImportError:
            import resource
            # Linux 上 ru_maxrss 的单位为 KiB。
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    def _sample_memory(self):
        while not self._stop_event.is_set():
            self.peak_rss_bytes = max(self.peak_rss_bytes, self._get_rss_bytes())
            self._stop_event.wait(self.sample_interval)

    def start(self):
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak_rss_bytes = self._get_rss_bytes()
        self.start_time = time.perf_counter()
        self._thread = threading.Thread(target=self._sample_memory, daemon=True)
        self._thread.start()

    def stop(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed_seconds = time.perf_counter() - self.start_time
        self._stop_event.set()
        self._thread.join()
        self.peak_rss_bytes = max(self.peak_rss_bytes, self._get_rss_bytes())
        if self.device.type == 'cuda':
            peak_gpu_allocated = torch.cuda.max_memory_allocated(self.device)
            peak_gpu_reserved = torch.cuda.max_memory_reserved(self.device)
        else:
            peak_gpu_allocated = 0
            peak_gpu_reserved = 0
        return {
            'elapsed_seconds': elapsed_seconds,
            'peak_ram_gb': self.peak_rss_bytes / 1024 ** 3,
            'peak_gpu_allocated_gb': peak_gpu_allocated / 1024 ** 3,
            'peak_gpu_reserved_gb': peak_gpu_reserved / 1024 ** 3,
        }
