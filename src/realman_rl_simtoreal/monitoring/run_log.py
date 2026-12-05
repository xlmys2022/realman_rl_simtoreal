"""在共享工作区保留真机运行阶段、反馈、异常与止停结果。"""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from ..paths import OUTPUTS
from ..utils.artifacts import write_json
from .communication import latency_distribution


DEFAULT_PPO_RUN_DIR = OUTPUTS / 'validation/realman_ppo_deployment/runs'


class RunLog:
    def __init__(self, root, *, monitor=None):
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        self.directory = Path(mkdtemp(prefix=now.strftime('%Y%m%dT%H%M%SZ-'), dir=root))
        self.summary_path = self.directory / 'summary.json'
        self.summary = dict(schema=1, started_at_utc=now.isoformat(), status='running', stages=[])
        self._events = []
        self._monitor = monitor

    def stage(self, name, **values):
        self.summary['stage'] = name
        self.summary['stages'].append(dict(stage=name, monotonic_s=monotonic(), **values))
        self._write_summary()
        if self._monitor is not None:
            self._monitor.stage(name, self.summary['stages'][-1]['monotonic_s'])

    def record(self, event, **values):
        # 实时循环只保留内存记录，止停后统一落盘。
        self._events.append(dict(event=event, stage=self.summary['stage'], monotonic_s=monotonic(), **values))
        if self._monitor is not None:
            self._monitor.record(self._events[-1])

    def finish(self, status, **values):
        trace = self.directory / 'trace.jsonl'
        with trace.open('w', encoding='utf-8') as stream:
            for row in self._events:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        counts = Counter(row['event'] for row in self._events)
        delays = dict(pair_latency=latency_distribution([row['pair_latency_s'] for row in self._events
                                                        if row['event'] == 'feedback']))
        for key in ('arm', 'jaw'):
            delays[f'{key}_ack_latency'] = latency_distribution(
                [row['latency_s'] for row in self._events if row['event'] == f'{key}_ack'])
        self.summary.update(status=status, finished_at_utc=datetime.now(timezone.utc).isoformat(),
                            events=dict(counts), **delays, **values)
        self._write_summary()
        if self._monitor is not None:
            self._monitor.note('run_finished', status=status, physical_success=values.get('physical_success'),
                               error_type=values.get('error_type'), error=values.get('error'))

    def _write_summary(self):
        temporary = self.directory / 'summary.tmp'
        write_json(temporary, self.summary, ensure_ascii=False)
        temporary.replace(self.summary_path)
