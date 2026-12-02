"""在共享工作区保留真机运行阶段、反馈、异常与止停结果。"""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from ..paths import OUTPUTS
from ..utils.artifacts import write_json
from .ppo_telemetry import _latency_distribution


DEFAULT_PPO_RUN_DIR = OUTPUTS / 'validation/realman_ppo_deployment/runs'


class PPORunLog:
    def __init__(self, root):
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        self.directory = Path(mkdtemp(prefix=now.strftime('%Y%m%dT%H%M%SZ-'), dir=root))
        self.summary_path = self.directory / 'summary.json'
        self.summary = dict(schema=1, started_at_utc=now.isoformat(), status='running', stages=[])
        self._events = []

    def stage(self, name, **values):
        self.summary['stage'] = name
        self.summary['stages'].append(dict(stage=name, monotonic_s=monotonic(), **values))
        self._write_summary()

    def record(self, event, **values):
        # 实时循环只保留内存记录，止停后统一落盘。
        self._events.append(dict(event=event, stage=self.summary['stage'], monotonic_s=monotonic(), **values))

    def finish(self, status, **values):
        trace = self.directory / 'trace.jsonl'
        with trace.open('w', encoding='utf-8') as stream:
            for row in self._events:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        counts = Counter(row['event'] for row in self._events)
        delays = dict(pair_latency=_latency_distribution([row['pair_latency_s'] for row in self._events
                                                        if row['event'] == 'feedback']))
        for key in ('arm', 'jaw'):
            delays[f'{key}_ack_latency'] = _latency_distribution(
                [row['latency_s'] for row in self._events if row['event'] == f'{key}_ack'])
        self.summary.update(status=status, finished_at_utc=datetime.now(timezone.utc).isoformat(),
                            events=dict(counts), **delays, **values)
        self._write_summary()

    def _write_summary(self):
        temporary = self.directory / 'summary.tmp'
        write_json(temporary, self.summary, ensure_ascii=False)
        temporary.replace(self.summary_path)
