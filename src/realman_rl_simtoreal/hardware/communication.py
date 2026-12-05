"""同连接上的闭环节拍、SDK 接收窗口和缺测重同步。时间统一用主机单调时钟。"""

from collections import deque
from time import monotonic, sleep

from . import HardwareTimeout


class MissedFeedback(HardwareTimeout):
    """此控制槽没有可发布的反馈，可按配置有限补采。"""


class FeedbackCycle:
    """按同步调用调度臂爪回读。超时后只重读失败端点，运动指令由调用方止停。"""

    def __init__(self, set_receive_timeout, timeout_ms, *, period_s, tolerance_s, max_skipped_cycles, record,
                 monitor=None):
        self.period_s = period_s
        self.tolerance_s = tolerance_s
        self.max_skipped_cycles = max_skipped_cycles
        self.default_timeout_ms = timeout_ms
        self.timeout_ms = min(timeout_ms, round(period_s * 1000))
        self._set_receive_timeout = set_receive_timeout
        self._receive_timeout_ms = timeout_ms
        self._pending_read = None
        self._latencies = deque(maxlen=12)
        self._record = record
        self._monitor = monitor
        self.cycle = 0
        self.skipped_cycles = 0

    @property
    def scheduled_s(self):
        return self._epoch_s + self.cycle * self.period_s

    @property
    def needs_resync(self):
        return self._pending_read is not None

    def set_timeout(self, timeout_ms):
        if self._receive_timeout_ms != timeout_ms:
            self._set_receive_timeout(timeout_ms)
            self._receive_timeout_ms = timeout_ms

    def read(self, endpoint, query):
        self.set_timeout(self.timeout_ms)
        try:
            return query()
        except HardwareTimeout as exc:
            self._pending_read = endpoint, query
            raise MissedFeedback(f'{endpoint} 缺测（等待 {self.timeout_ms} ms） · {exc}') from exc

    def _recover(self):
        if self._pending_read is not None:
            endpoint, query = self._pending_read
            # 丢弃可能迟到的同端点首包，确认下一包后再采整组状态。
            self.read(endpoint, query)
            self.read(endpoint, query)
            self._pending_read = None
            self._record('feedback_resynchronized', endpoint=endpoint)

    def read_initial(self, read_sample):
        if self._monitor is not None:
            self._monitor.new_epoch()
        for attempt in range(self.max_skipped_cycles + 2):
            try:
                self._recover()
                return read_sample(ik_fraction=1., cycle=0)
            except MissedFeedback as exc:
                self._record('feedback_missed', cycle=0, error=str(exc))
                if attempt > self.max_skipped_cycles:
                    raise HardwareTimeout(f'起始臂爪反馈连续缺测 · {exc}') from exc

    def start(self, stamp):
        self._epoch_s, self.cycle = stamp, 0
        if self._monitor is not None:
            self._monitor.start_slot(0, stamp, None)

    def send_window(self, arm_request_start_s):
        # 保留最近一次最慢的整组查询时间及 5 ms 余量，先保证有新反馈。
        read_lead_s = min(self.period_s * .75, max(self._latencies) + .005)
        send_until = min(self.scheduled_s + self.period_s - read_lead_s, arm_request_start_s + self.period_s)
        if self._monitor is not None:
            self._monitor.send_deadline(send_until)
        return read_lead_s, send_until

    def publish(self, *, started_s, ready_s, release_s, request_start_s):
        wait_started = None
        if release_s is not None and ready_s < release_s:
            if self._monitor is not None:
                wait_started = monotonic()
            sleep(release_s - ready_s)
        stamp = monotonic()
        if wait_started is not None:
            self._monitor.span('wait_release', wait_started, stamp)
        if release_s is not None and stamp - release_s > self.tolerance_s:
            if self._monitor is not None:
                self._monitor.deadline_exceeded()
            raise MissedFeedback(f'本体样本晚到 {(stamp - release_s) * 1000:.1f} ms')
        if stamp - request_start_s > self.period_s:
            raise MissedFeedback(f'本体样本发布时年龄 {(stamp - request_start_s) * 1000:.1f} ms')
        self._latencies.append(ready_s - started_s)
        return stamp

    def read_next(self, read_sample, read_lead_s, fraction):
        last_slot = self.cycle + 1 + self.max_skipped_cycles
        for slot in range(self.cycle + 1, last_slot + 1):
            skipped = slot - self.cycle - 1
            release = self._epoch_s + slot * self.period_s
            if self._monitor is not None:
                self._monitor.start_slot(slot, release, release + self.tolerance_s)
            try:
                self._recover()
                now = monotonic()
                if now >= release + self.tolerance_s:
                    if self._monitor is not None:
                        self._monitor.deadline_exceeded()
                    raise MissedFeedback('回读开始前已错过发布窗口')
                if now < release - read_lead_s:
                    if self._monitor is None:
                        sleep(release - read_lead_s - now)
                    else:
                        self._monitor.measure('wait_read', sleep, release - read_lead_s - now)
                sample, _ = read_sample(ik_fraction=0. if skipped else fraction, release_s=release, cycle=slot)
            except MissedFeedback as exc:
                self._record('feedback_missed', cycle=slot, scheduled_s=release, error=str(exc))
                if slot == last_slot:
                    raise HardwareTimeout(f'第 {slot} 周期反馈连续缺测 · {exc}') from exc
                continue
            self.cycle = slot
            self.skipped_cycles += skipped
            return sample
        raise HardwareTimeout('未收到可用的本体反馈')
