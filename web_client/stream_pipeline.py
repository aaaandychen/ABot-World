"""
web_client/stream_pipeline.py — 块级后处理流水线。

把原来串行焊接在 ``_inference_worker`` 里的「VAE 解码 → D2H → CPU 后处理」
拆成独立的后台阶段，使不同 block 的四个阶段相互重叠：

    DiT(worker 线程) ∥ VAE(vae 线程) ∥ D2H(copy stream) ∥ CPU 后处理(cpu 线程)

稳态吞吐由 max(T_dit, T_vae, T_d2h, T_cpu) 决定，而非四者之和。

语义不变性约束（修改本文件时勿破坏）：
1. VAE 解码严格按 block 序号在单线程内串行
   （StreamingTAEHV 的 MemBlock / Wan2.2 cached_decode 都带有时序状态）。
2. 归一化/量化（*0.5+0.5 → clamp → *255 → clamp → uint8）与
   ``pipeline.decode_block_and_write`` 完全一致（同 dtype float32、同运算
   顺序、同 clamp 范围），仅执行位置从 CPU 挪到 GPU，D2H 只拷 uint8 成品。
3. 帧严格按 block 序号 FIFO 推入 frame_queue（各级队列均为 FIFO）。
4. DiT 侧（worker 线程）的 generate_next_block 调用顺序与 RNG 顺序不变；
   本模块只消费其产出的 latent，不回写任何 DiT 状态。
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import torch

from web_client.state import state

_SENTINEL = None  # 结束信号（与 inference.py 中的 _SENTINEL 语义一致）
_SUBMIT_TIMEOUT = 0.1  # submit/finish 的队列 put 轮询超时（秒）
_JOIN_TIMEOUT = 30.0   # finish 时等待各级线程排空的超时（秒）


class _PinnedPool:
    """固定数量的 pinned host buffer，用于异步（non_blocking）D2H 拷贝。"""

    def __init__(self, shape, dtype, size: int = 2):
        self._free: queue.Queue = queue.Queue(maxsize=size)
        for _ in range(size):
            self._free.put(torch.empty(shape, dtype=dtype, pin_memory=True))

    def acquire(self) -> torch.Tensor:
        return self._free.get()

    def release(self, buf: torch.Tensor) -> None:
        self._free.put(buf)


class BlockPostPipeline:
    """VAE → D2H → CPU 三级后台流水线（DiT 由调用方 worker 线程驱动）。

    使用方式：
        post = BlockPostPipeline(pipeline, device, frame_queue)
        post.start()
        # 每个 block 生成后：
        lat_block.record_stream(post.vae_stream)   # 跨流内存安全
        gen_event.record()                          # 在 DiT（默认）流上
        post.submit((idx, lat_block, gen_event, {"prompt": ..., "gen_elapsed": ...}))
        # 结束时：
        post.finish()  # 传播 sentinel、join 线程；frame_queue 的 sentinel 由 CPU 线程放入
    """

    def __init__(self, pipeline, device, frame_queue, pinned_buffers: int = 2):
        self.pipeline = pipeline
        self.device = device
        self.frame_queue = frame_queue
        self.error: Optional[str] = None

        self.vae_stream = torch.cuda.Stream(device=device)
        self.copy_stream = torch.cuda.Stream(device=device)

        self.q_dit_vae: queue.Queue = queue.Queue(maxsize=2)
        self.q_copy_cpu: queue.Queue = queue.Queue(maxsize=2)

        self._pinned_buffers = pinned_buffers
        self._pinned_pool: Optional[_PinnedPool] = None

        self._vae_thread = threading.Thread(
            target=self._vae_loop, daemon=True, name="block-vae",
        )
        self._cpu_thread = threading.Thread(
            target=self._cpu_loop, daemon=True, name="block-cpu",
        )
        self._started = False

    # ── 生命周期 ─────────────────────────────────────────────────────────

    def start(self) -> None:
        self._vae_thread.start()
        self._cpu_thread.start()
        self._started = True

    def submit(self, item) -> bool:
        """向 VAE 阶段提交一个 block。下游出错时返回 False（避免死锁）。"""
        while True:
            if self.error is not None:
                return False
            try:
                self.q_dit_vae.put(item, timeout=_SUBMIT_TIMEOUT)
                return True
            except queue.Full:
                continue

    def finish(self) -> None:
        """传播结束信号并等待各级线程排空。幂等，可在异常路径调用。"""
        if not self._started:
            return
        while True:
            try:
                self.q_dit_vae.put(_SENTINEL, timeout=_SUBMIT_TIMEOUT)
                break
            except queue.Full:
                if self.error is not None:
                    break  # 下游已死，放弃排空，直接 join
        self._vae_thread.join(timeout=_JOIN_TIMEOUT)
        self._cpu_thread.join(timeout=_JOIN_TIMEOUT)
        self._started = False

    # ── VAE 阶段（GPU，单线程保序；D2H 也在此发起，但走独立 copy stream）──

    def _vae_loop(self) -> None:
        try:
            while True:
                item = self.q_dit_vae.get()
                if item is _SENTINEL:
                    self.q_copy_cpu.put(_SENTINEL)
                    return
                idx, lat_block, gen_event, meta = item

                # VAE 解码：在独立 stream 上等待 DiT 产出完成
                with torch.cuda.stream(self.vae_stream):
                    self.vae_stream.wait_event(gen_event)
                    t0 = time.perf_counter()
                    vid = self.pipeline.vae.decode_to_pixel(
                        lat_block, use_cache=True, return_in_cpu=False,
                    )
                    # 归一化 + 量化在 GPU 上完成：与 decode_block_and_write 完全
                    # 相同的 float32 逐元素运算序列（同 dtype、同顺序、同 clamp
                    # 范围），仅执行位置从 CPU 挪到 GPU，输出逐字节一致；
                    # D2H 只拷 uint8 成品，拷贝量降为 1/4（129MB → 32MB/块）。
                    vid = (vid * 0.5 + 0.5).clamp(0, 1)
                    frames_gpu = (
                        (vid[0].permute(0, 2, 3, 1) * 255.0)
                        .clamp(0, 255)
                        .to(torch.uint8)
                        .contiguous()  # 使拷出的内存布局即 numpy 所需的 [F,H,W,C]
                    )
                    decode_done = torch.cuda.Event()
                    decode_done.record(self.vae_stream)
                decode_done.synchronize()
                self.pipeline._stream_block_decode_times.append(time.perf_counter() - t0)

                # 异步 D2H：pinned buffer + copy stream，不阻塞本线程
                if self._pinned_pool is None:
                    self._pinned_pool = _PinnedPool(
                        tuple(frames_gpu.shape), frames_gpu.dtype,
                        size=self._pinned_buffers,
                    )
                pinned = self._pinned_pool.acquire()
                frames_gpu.record_stream(self.copy_stream)  # 防分配器在拷贝完成前复用显存
                copy_done = torch.cuda.Event()
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(decode_done)
                    pinned.copy_(frames_gpu, non_blocking=True)
                    copy_done.record(self.copy_stream)

                self.q_copy_cpu.put((idx, pinned, copy_done, meta))
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.q_copy_cpu.put(_SENTINEL)

    # ── CPU 阶段（转换已在 GPU 完成，此处仅取数）───────────────────────────

    def _cpu_loop(self) -> None:
        prev_ready: Optional[float] = None
        try:
            while True:
                item = self.q_copy_cpu.get()
                if item is _SENTINEL:
                    self.frame_queue.put(_SENTINEL)
                    return
                idx, pinned, copy_done, meta = item

                copy_done.synchronize()
                # pinned 里是 GPU 侧已完成归一化+量化的 uint8 帧 [F,H,W,C]。
                # .copy() 将数据搬出 pinned buffer（numpy() 与 pinned 共享内存，
                # 不 copy 则无法回收 pinned 供后续 block 复用）
                frames = pinned.numpy().copy()
                self._pinned_pool.release(pinned)
                frame_list = [f for f in frames]

                block_end = time.monotonic()
                state.frame_count += len(frame_list)
                # block_elapsed：稳态下表示相邻 block 的就绪间隔（≈ DiT 周期），
                # 供消费端估计下一 block 就绪时刻；首个 block 用 DiT 生成耗时兜底。
                if prev_ready is None:
                    block_elapsed = float(meta.get("gen_elapsed", 0.0))
                else:
                    block_elapsed = block_end - prev_ready
                prev_ready = block_end

                self.frame_queue.put((frame_list, block_elapsed, meta["prompt"], block_end))
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.frame_queue.put(_SENTINEL)
