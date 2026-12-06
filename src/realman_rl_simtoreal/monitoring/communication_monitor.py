"""Passive, same-host RealMan SDK and control timing monitor."""

import argparse
from collections import OrderedDict, deque
from itertools import count, islice
import json
from math import isfinite
import os
import socket
import stat
from statistics import fmean, quantiles
import sys
from threading import Event, Lock, Thread
from time import monotonic, sleep
from uuid import uuid4


_PACKET_BYTES = 4096
_PUBLISH_QUEUE = 128
_HISTORY_EVENTS = 4096
_HISTORY_CALLS = 512
_WINDOW_S = 10.0
_DEFAULT_FONT_SIZE = 14
_UNKNOWN = '未获取'
_CONTROL_FIELDS = {
    'policy_request': (
        'raw_action', 'action', 'tcp_delta_base_m', 'tcp_candidate_base_m', 'jaw_target_m',
        'pregrasp_floor_limited', 'sim_workspace_limited', 'reason', 'scheduled_s',
    ),
    'feedback': (
        'timing_error_s', 'midpoint_skew_s', 'tcp_base_m', 'tcp_reference_base_m', 'joint_deg',
        'tcp_delta_base_m', 'joint_delta_deg', 'gripper_delta_m', 'gripper_width_m', 'jaw_reference_m',
        'jaw_opening_raw', 'jaw_mode', 'jaw_force_g', 'jaw_error', 'arm_error_codes', 'trajectory',
    ),
    'feedback_missed': ('scheduled_s', 'error'),
    'feedback_resynchronized': ('endpoint',),
    'arm_request_limited': ('reason', 'ik_fraction'),
    'jaw_request_limited': ('reason', 'candidate_width_m'),
    'jaw_command': ('target_raw', 'applied_width_m', 'direction'),
    'command_deferred': ('device', 'reason'),
    'force_pick': ('reason', 'continuous', 'force_raw', 'speed_raw'),
    'grip_verified': ('opening_raw', 'force_g'),
    'grip_force_recovery_wait': ('opening_raw', 'force_g'),
    'grip_force_recovered': ('opening_raw', 'force_g', 'recovery_s'),
    'traditional_segment_arrived': ('segment', 'tcp_base_m', 'joint_deg'),
    'control_rejected': ('error_type', 'reason'),
    'stop_requested': ('reason', 'arm_motion_requested', 'jaw_motion_requested'),
    'stop_confirmed': (),
    'stop_unconfirmed': ('errors',),
    'confirmation_requested': ('action',),
    'confirmation_answered': ('action', 'accepted'),
}
_ARRIVAL_LABELS = {
    'arm_arrived': '臂段已到位',
    'jaw_arrived': '夹爪位置已确认',
    'jaw_force_stopped': '夹爪力控停止',
    'grip_verified': '力控夹持已确认',
    'traditional_segment_arrived': '关节段已到位',
    'traditional_stage_completed': '传统阶段已完成',
    'move_completed': '直线目标已满足',
    'open_confirmed': '张开已确认',
    'stop_confirmed': '止停已确认',
    'stop_unconfirmed': '止停未确认',
}
_STATUS = {
    'pending': '等待返回', 'unobserved': '返回未观测', 'ok': 'SDK 已确认',
    'returned': '已返回', 'timeout': '接收失败或超时', 'failure': 'SDK 返回失败',
    'exception': '调用异常', 'unknown': '结果未识别',
}
_SDK_TYPES = {'read': '查询', 'command': '下发', 'connect': '连接', 'disconnect': '断开', 'local': '本地设置'}
_STAGE_NAMES = {
    'ppo': 'PPO', 'move': '直线', 'open': '张爪', 'grasp': '传统抓取', 'survey': '现场只读',
    'configuration': '配置', 'site_validated': '工位已校验', 'connect_controller': '连接控制器',
    'release_at_table': '台面张爪', 'traditional_route_preflight': '传统路径预检',
    'observation_route_planned': '观察位路径已规划', 'traditional_to_observation': '运动至观察位',
    'observation_pose': '观察位', 'observation_preflight': '视觉与状态预检',
    'awaiting_ppo_confirmation': '等待 PPO 确认', 'ppo_reach': 'PPO Reach', 'pregrasp': '预夹取交接',
    'ppo_lift': 'PPO Lift', 'stopped_lift_audit': '停稳后测量', 'physical_confirmation': '等待实物确认',
}
_METRICS = {
    'arm': '机械臂状态查询', 'jaw': '夹爪状态查询', 'command': '动作下发',
    'period': '实际发布周期', 'skew': '臂爪反馈中点差',
}
_ANOMALIES = {
    'sdk': 'SDK 失败', 'feedback': '反馈缺测', 'deadline': '周期超时', 'gap': '遥测断档',
}


def _socket_path(path):
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    if '\x00' in path or len(os.fsencode(path)) > 107:
        raise ValueError('Unix Socket 路径须少于 108 字节')
    return path


def _limited(value, depth=4):
    """Bound serialization before touching any SDK objects or user-defined repr."""
    kind = type(value)
    if value is None or kind is bool:
        return value
    if kind is int:
        return value if value.bit_length() <= 64 else None
    if kind is float:
        return value if isfinite(value) else None
    if kind is str:
        return value if len(value) <= 180 else value[:180] + '…'
    if depth and kind in (tuple, list):
        return [_limited(item, depth - 1) for item in value[:16]]
    if depth and kind is dict:
        return {key[:80]: _limited(item, depth - 1) for key, item in islice(value.items(), 24)
                if type(key) is str}
    return None


def _sdk_type(name):
    if name in ('rm_create_robot_arm', 'rm_delete_robot_arm', 'rm_set_timeout'):
        return {'rm_create_robot_arm': 'connect', 'rm_delete_robot_arm': 'disconnect',
                'rm_set_timeout': 'local'}[name]
    return 'read' if name.startswith('rm_get_') else 'command'


def _sdk_result(name, kind, arguments, result):
    if kind == 'connect':
        handle_id = getattr(result, 'id', None)
        outcome = 'unknown' if type(handle_id) is not int else ('ok' if handle_id > 0 else 'failure')
        return None, {'handle_id': handle_id}, outcome
    if kind == 'local':
        return None, result, 'returned'
    if name == 'rm_get_robot_info':
        code = result
        info = getattr(arguments[1], '_obj', None)
        data = {key: getattr(info, key, None) for key in ('arm_model', 'force_type', 'arm_dof',
                                                         'robot_controller_version')} if code == 0 else None
    elif name == 'rm_get_arm_current_trajectory' and isinstance(result, dict):
        code, data = result.get('return_code'), {'trajectory_type': result.get('trajectory_type')}
    elif kind == 'read' and type(result) in (list, tuple) and len(result) == 2:
        code, data = result
    else:
        code, data = result, None
    if type(code) is not int:
        return None, data, 'unknown'
    return code, data, {0: 'ok', -2: 'timeout'}.get(code, 'failure')


class CommunicationPublisher:
    """Snapshot events on the control thread and send them from a bounded worker."""

    def __init__(self, path, *, ip, stage, period_s=None):
        self._path = _socket_path(path)
        self._ip, self._stage, self._period = ip, stage, period_s
        self._session = uuid4().hex
        self._started_s = monotonic()
        self._connection = 'disconnected'
        self._seq = self._dropped = self._epoch = 0
        self._ids = count(1)
        self._cycle = self._release = self._deadline = self._last_feedback = None
        self._late = False
        self._queue = deque(maxlen=_PUBLISH_QUEUE)
        self._closing = False
        self._encode = json.JSONEncoder(ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK)
        self._writer = Thread(name='communication-monitor-publisher', target=self._write, daemon=True)
        try:
            self._writer.start()
        except BaseException:
            self._socket.close()
            raise
        self._emit('stage')

    @property
    def dropped(self):
        return self._dropped

    def _emit(self, kind, stamp=None, **values):
        self._seq += 1
        try:
            timestamp = monotonic() if stamp is None else stamp
            for field in ('arguments', 'result', 'values'):
                if field in values:
                    values[field] = _limited(values[field])
            event = (self._seq, timestamp, kind, self._stage, self._connection, self._epoch,
                     self._cycle, self._release, self._deadline, values)
            if not self._closing:
                self._queue.append(event)
        except Exception:
            pass

    def _write(self):
        last_seq = 0
        try:
            while True:
                try:
                    event = self._queue.popleft()
                except IndexError:
                    if self._closing and not self._queue:
                        return
                    sleep(.004)
                    continue
                seq, stamp, kind, stage, connection, epoch, cycle, release, deadline, values = event
                self._dropped += seq - last_seq - 1
                last_seq = seq
                try:
                    recorded = values.pop('recorded', None)
                    if recorded is not None:
                        fields = _CONTROL_FIELDS[values['name']]
                        data = {key: recorded[key] for key in fields if key in recorded}
                        for key in ('actual_period_s', 'deadline_exceeded'):
                            item = values.pop(key, None)
                            if item is not None:
                                data[key] = item
                        values['values'] = _limited(data)
                    row = dict(v=1, kind=kind, session=self._session, seq=seq, t=stamp, drops=self.dropped,
                               session_started_s=self._started_s, ip=self._ip, stage=stage,
                               connection=connection, period_s=self._period,
                               epoch=epoch if cycle is not None else None, cycle=cycle,
                               release_s=release, deadline_s=deadline, **values)
                    packet = self._encode(row).encode()
                    if len(packet) <= _PACKET_BYTES:
                        self._socket.sendto(packet, self._path)
                        continue
                except Exception:
                    pass
                self._dropped += 1
        finally:
            try:
                self._socket.close()
            except OSError:
                pass

    def sdk_begin(self, operation, arguments):
        call_id = next(self._ids)
        sdk_type = _sdk_type(operation)
        if sdk_type == 'connect':
            self._connection = 'connecting'
        elif sdk_type == 'disconnect':
            self._connection = 'closing'
        self._emit('sdk_begin', operation=operation, call_id=call_id, sdk_type=sdk_type,
                   arguments=None if operation == 'rm_get_robot_info' else arguments)
        return call_id

    def sdk_end(self, call_id, operation, arguments, started_s, ended_s, result, error):
        sdk_type = _sdk_type(operation)
        exception = None
        try:
            if error is None:
                code, data, state = _sdk_result(operation, sdk_type, arguments, result)
            else:
                message = error.args[0] if error.args and type(error.args[0]) is str else ''
                exception = f'{type(error).__name__}: {message[:160]}' if message else type(error).__name__
                code, data, state = None, None, 'exception'
        except Exception:
            code, data, state = None, None, 'unknown'
        if sdk_type == 'connect':
            self._connection = 'connected' if state == 'ok' else 'connect_unconfirmed'
        elif sdk_type == 'disconnect':
            self._connection = 'disconnected' if state == 'ok' else 'close_unconfirmed'
        self._emit('sdk_end', ended_s, operation=operation, call_id=call_id, sdk_type=sdk_type,
                   arguments=None if operation == 'rm_get_robot_info' else arguments,
                   started_s=started_s, code=code, result=data, outcome=state, error=exception)

    def stage(self, name, stamp=None):
        self._stage = name
        if name not in ('ppo_reach', 'ppo_lift'):
            self._cycle = self._release = self._deadline = None
        self._emit('stage', stamp)

    def new_epoch(self):
        self._epoch += 1
        self._cycle = 0
        self._release = self._deadline = self._last_feedback = None
        self._late = False

    def start_slot(self, cycle, release_s, deadline_s):
        self._cycle, self._release, self._deadline = cycle, release_s, deadline_s
        self._late = False
        self._emit('slot')

    def send_deadline(self, deadline):
        self._emit('budget', send_until_s=deadline)

    def deadline_exceeded(self):
        self._late = True

    def span(self, name, started_s, ended_s, *, failed=False):
        self._emit('span', ended_s, name=name, started_s=started_s, failed=failed)

    def measure(self, name, function, *args):
        started = monotonic()
        failed = False
        try:
            return function(*args)
        except BaseException:
            failed = True
            raise
        finally:
            self.span(name, started, monotonic(), failed=failed)

    def record(self, row):
        name = row['event']
        if name not in _CONTROL_FIELDS:
            return
        # RunLog keeps this row as an append-only snapshot. Project it on the writer.
        stamp = row['monotonic_s']
        if name == 'feedback':
            stamp = row.get('sample_timestamp_s', stamp)
            previous, self._last_feedback = self._last_feedback, stamp
            period = stamp - previous if previous is not None else None
            self._emit('control', stamp, name=name, recorded=row, actual_period_s=period)
        elif name == 'feedback_missed':
            self._emit('control', stamp, name=name, recorded=row, deadline_exceeded=self._late)
        else:
            self._emit('control', stamp, name=name, recorded=row)
        if name == 'stop_requested':
            self._cycle = self._release = self._deadline = None

    def note(self, name, **values):
        self._emit('control', name=name, values=values)

    def close(self):
        if not self._closing:
            self._emit('source_finished')
            self._closing = True
            # Runs after control and SDK cleanup. There is no wait on the receiver.
            self._writer.join(.05)


def _number(value):
    return (type(value) is float and isfinite(value)) or (type(value) is int and value.bit_length() <= 64)


def _valid_event(row):
    if (type(row) is not dict or row.get('v') != 1 or type(row.get('session')) is not str
            or type(row.get('seq')) is not int or row['seq'] < 1
            or type(row.get('drops')) is not int or row['drops'] < 0
            or not _number(row.get('t')) or not _number(row.get('session_started_s'))
            or type(row.get('stage')) is not str
            or type(row.get('connection')) is not str
            or row.get('kind') not in ('stage', 'slot', 'budget', 'sdk_begin', 'sdk_end', 'span', 'control',
                                       'source_finished')):
        return False
    kind = row['kind']
    if kind in ('sdk_begin', 'sdk_end'):
        return (type(row.get('call_id')) is int and type(row.get('operation')) is str
                and row.get('sdk_type') in _SDK_TYPES
                and (kind == 'sdk_begin' or (_number(row.get('started_s')) and row['started_s'] <= row['t']
                                             and row.get('outcome') in _STATUS)))
    if kind == 'span':
        return (row.get('name') in ('wait_read', 'wait_release', 'inference')
                and _number(row.get('started_s')) and row['started_s'] <= row['t'])
    return kind != 'control' or (type(row.get('name')) is str and type(row.get('values')) is dict)


class _Receiver:
    """The viewer owns the socket and drains it independently of Tk."""

    def __init__(self, path, *, capacity=_HISTORY_EVENTS):
        import fcntl

        self.path = _socket_path(path)
        directory = os.stat(os.path.dirname(self.path))
        if directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
            raise ValueError('请将监听地址放在当前用户拥有的 0700 运行目录')
        self._inbox = deque(maxlen=capacity)
        self._guard = Lock()
        self._done = Event()
        self._thread = None
        self._socket_id = None
        self._lock_fd = None
        self.evicted = self.invalid = 0
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self._lock_fd = os.open(self.path + '.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OSError('该地址已有 Communication Monitor 在监听') from exc
            self._remove_stale_socket()
            self._socket.bind(self.path)
            self._socket_id = os.lstat(self.path).st_ino
            self._socket.settimeout(.10)
        except BaseException:
            self.close()
            raise

    def _remove_stale_socket(self):
        try:
            info = os.lstat(self.path)
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise OSError('监听路径已被其他文件占用')
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as probe:
            try:
                probe.connect(self.path)
            except ConnectionRefusedError:
                os.unlink(self.path)
            else:
                raise OSError('该地址已有进程在监听')

    def start(self):
        self._thread = Thread(name='communication-monitor-receiver', target=self._receive, daemon=True)
        self._thread.start()

    def _receive(self):
        while not self._done.is_set():
            try:
                packet = self._socket.recv(_PACKET_BYTES + 1)
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                row = json.loads(packet) if len(packet) <= _PACKET_BYTES else None
                valid = _valid_event(row)
            except (ValueError, TypeError, OverflowError, RecursionError):
                valid = False
            with self._guard:
                if valid:
                    self.evicted += len(self._inbox) == self._inbox.maxlen
                    self._inbox.append(row)
                else:
                    self.invalid += 1

    def drain(self):
        with self._guard:
            rows = list(self._inbox)
            self._inbox.clear()
            return rows

    def close(self):
        self._done.set()
        self._socket.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(.25)
        try:
            if self._socket_id is not None and os.lstat(self.path).st_ino == self._socket_id:
                os.unlink(self.path)
        except FileNotFoundError:
            pass
        finally:
            if self._lock_fd is not None:
                os.close(self._lock_fd)
                self._lock_fd = None


def _slot_key(row):
    epoch, cycle = row.get('epoch'), row.get('cycle')
    return (epoch, cycle) if type(epoch) is int and type(cycle) is int else None


def _slot_name(row):
    key = _slot_key(row)
    return f'E{key[0]} / #{key[1]}' if key is not None else _UNKNOWN


def _sdk_failed(event):
    return event['sdk_type'] != 'local' and event['outcome'] in ('timeout', 'failure', 'exception')


class _History:
    def __init__(self):
        self.latest = self.pending = None
        self.events = deque(maxlen=_HISTORY_EVENTS)
        self.calls = OrderedDict()
        self.sequence_gaps = 0
        self.first_s = None

    def ingest(self, rows):
        for row in rows:
            previous = self.latest
            if previous is not None and row['session'] != previous['session']:
                if row['session_started_s'] <= previous['session_started_s']:
                    continue
                self.__init__()
                previous = None
            previous_seq = previous['seq'] if previous is not None else 0
            if row['seq'] <= previous_seq:
                continue
            row['gap'] = row['seq'] - previous_seq - 1
            self.sequence_gaps += row['gap']
            self.first_s = row['t'] if self.first_s is None else self.first_s
            self.latest = row
            self.events.append(row)
            if row['kind'] in ('sdk_begin', 'sdk_end'):
                self._record_call(row)
            elif row['kind'] == 'source_finished':
                self._expire_pending()

    def _expire_pending(self):
        if self.pending is not None:
            self.calls[self.pending]['outcome'] = 'unobserved'
            self.pending = None

    def _record_call(self, row):
        call_id = row['call_id']
        if self.pending is not None and call_id != self.pending:
            # A new SDK call on the one serialized connection proves the prior call returned.
            self._expire_pending()
        if row['kind'] == 'sdk_begin':
            self.pending = call_id
            self.calls[call_id] = dict(row, started_s=row['t'], outcome='pending')
        else:
            original = self.calls.get(call_id)
            self.calls[call_id] = dict(row)
            if original is not None:
                self.calls[call_id]['arguments'] = original.get('arguments')
            self.pending = None
        if len(self.calls) > _HISTORY_CALLS:
            self.calls.popitem(last=False)

    def recent(self, now):
        return [row for row in self.events if now - _WINDOW_S <= row['t'] <= now]

    @staticmethod
    def series(rows):
        values = {name: [] for name in _METRICS}
        anomalies = {name: [] for name in _ANOMALIES}
        for row in rows:
            stamp, kind = row['t'], row['kind']
            if row['gap']:
                anomalies['gap'].append((stamp, row['gap']))
            if kind == 'sdk_end':
                operation = row['operation']
                metric = {'rm_get_current_arm_state': 'arm', 'rm_get_gripper_state': 'jaw'}.get(operation)
                if row['sdk_type'] == 'command':
                    metric = 'command'
                if metric is not None:
                    values[metric].append((stamp, 1000 * (stamp - row['started_s'])))
                if _sdk_failed(row):
                    anomalies['sdk'].append((stamp, 1))
            elif kind == 'control' and row['name'] == 'feedback_missed':
                anomalies['feedback'].append((stamp, 1))
                if row['values'].get('deadline_exceeded'):
                    anomalies['deadline'].append((stamp, 1))
            elif kind == 'control' and row['name'] == 'feedback':
                for metric, field in (('period', 'actual_period_s'), ('skew', 'midpoint_skew_s')):
                    value = row['values'].get(field)
                    if _number(value) and value >= 0:
                        values[metric].append((stamp, 1000 * value))
        return values, anomalies


def _statistics(points):
    if not points:
        return None
    values = [value for _, value in points]
    last = values[-1]
    if len(values) == 1:
        return (last,) * 5
    percentiles = quantiles(values, n=100, method='inclusive')
    return last, fmean(values), percentiles[94], percentiles[98], max(values)


def _display(value, limit=None):
    if value is None:
        return _UNKNOWN
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(', ', ': '))
    return text if limit is None or len(text) <= limit else text[:limit - 1] + '…'


def _pose(values):
    if not isinstance(values, (list, tuple)) or not all(_number(value) for value in values):
        return _UNKNOWN
    return '   '.join(f'{value:.5g}' for value in values)


class _MonitorWindow:
    _INK = '#162534'
    _MUTED = '#526479'
    _GRID = '#dbe4ec'
    _BLUE = '#205a99'
    _RED = '#b33344'
    _LANES = {
        'arm': ('机械臂查询', '#205a99'),
        'jaw': ('夹爪查询', '#068376'),
        'inference': ('策略前向', '#6a4ab2'),
        'command': ('动作下发', '#b95b20'),
        'wait': ('反馈等待', '#546a80'),
        'other': ('轨迹 / 其他 SDK', '#476070'),
    }

    def __init__(self, root, receiver, refresh_hz, *, font_size=_DEFAULT_FONT_SIZE):
        import tkinter as tk
        from tkinter import font, ttk

        self.root, self.receiver = root, receiver
        self.history = _History()
        self._interval_ms = round(1000 / refresh_hz)
        self._displayed_calls = {}
        self._timeline_items = {}
        self._timeline_selection = ''
        self._plot_choice = tk.StringVar(value=next(iter(_METRICS.values())))
        self._cycle_count = tk.StringVar(value='6')
        self._chain_choice = tk.StringVar(value='最近含后续读回')
        self._paused = tk.BooleanVar()
        self._errors_only = tk.BooleanVar()
        self._status = {}
        self._compare_rows = {}
        self._last_drawn_detail = None
        self._last_chain = None
        root.title('RealMan Communication Monitor')
        width = min(1440, root.winfo_screenwidth() - 48)
        height = min(900, root.winfo_screenheight() - 88)
        root.geometry(f'{width}x{height}')
        min_height = 680 + max(0, font_size - _DEFAULT_FONT_SIZE) * 34
        root.minsize(min(1000, width), min(min_height, height))
        root.configure(background='#edf2f7')
        self._body_font = font.nametofont('TkDefaultFont', root=root)
        self._body_font.configure(size=font_size)
        self._heading_font = font.nametofont('TkHeadingFont', root=root)
        self._heading_font.configure(size=font_size, weight='bold')
        self._title_font = self._heading_font.copy()
        self._title_font.configure(size=font_size + 8)
        self._chart_font = self._body_font.copy()
        self._chart_font.configure(size=font_size - 1)
        self._chart_line = self._chart_font.metrics('linespace')
        self._row_height = self._body_font.metrics('linespace') + 12
        self._timeline_left = max(self._chart_font.measure(label) for label in (
            '窗口相对时间 (ms)', *(label for label, _ in self._LANES.values()),
        )) + 24
        self._column_scale = font_size / 11
        root.option_add('*TCombobox*Listbox.font', str(self._body_font))
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=self._body_font)
        style.configure('Monitor.Treeview', rowheight=self._row_height)
        style.configure('Monitor.Treeview.Heading', font=self._heading_font)
        style.configure('TNotebook.Tab', padding=(15, 8))

        shell = ttk.Frame(root, padding=(14, 10), style='TFrame')
        shell.pack(fill='both', expand=True)
        header = ttk.Frame(shell)
        header.pack(fill='x', pady=(0, 8))
        ttk.Label(header, text='RealMan 通信监控', font=self._title_font).pack(side='left')
        ttk.Label(header, text='SDK 应用层  /  本机只读', foreground=self._MUTED).pack(side='right')
        status = ttk.Frame(shell)
        status.pack(fill='x', pady=(0, 10))
        names = (
            ('arm', '机械臂连接'), ('rx', '监控接收'), ('ip', '控制器 IP'), ('stage', '当前控制阶段'),
            ('rate', '目标 / 实际控制 Hz'), ('sdk', 'SDK 调用 /s'),
            ('failures', '通信失败率'), ('feedback', '反馈缺测 / 周期超时率'),
            ('loss', '遥测断档 / 发送丢弃'), ('updated', '数据更新时间'),
        )
        status_labels = []
        for index, (key, label) in enumerate(names):
            row, column = divmod(index, 5)
            status.columnconfigure(column, weight=1, uniform='status')
            cell = ttk.Frame(status, padding=(8, 5), relief='groove', borderwidth=1)
            cell.grid(row=row, column=column, sticky='nsew', padx=2, pady=2)
            heading = ttk.Label(cell, text=label, foreground=self._MUTED)
            heading.pack(fill='x')
            output = ttk.Label(cell, text=_UNKNOWN, font=self._heading_font)
            output.pack(fill='x')
            status_labels.extend((heading, output))
            self._status[key] = output
        status.bind('<Configure>', lambda event: self._wrap_labels(status_labels, event.width // 5 - 24))

        self.notebook = ttk.Notebook(shell)
        self.notebook.pack(fill='both', expand=True)
        self._build_timeline(tk, ttk)
        self._build_curves(tk, ttk)
        self._build_calls(tk, ttk)
        self._build_comparison(tk, ttk)
        self._tick()

    @staticmethod
    def _wrap_labels(labels, available):
        width = max(1, available)
        for label in labels:
            if int(label.cget('wraplength') or 0) != width:
                label.configure(wraplength=width)

    def _build_timeline(self, tk, ttk):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text='控制周期时序')
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        bar = ttk.Frame(frame)
        bar.grid(row=0, column=0, sticky='ew', pady=(0, 5))
        ttk.Label(bar, text='主机单调时间 · 实测区间', font=self._heading_font).pack(side='left')
        ttk.Label(bar, text='可见周期').pack(side='right', padx=6)
        ttk.Combobox(bar, textvariable=self._cycle_count, values=('4', '6', '10', '16'),
                     state='readonly', width=3).pack(side='right')
        chart = ttk.Frame(frame)
        chart.grid(row=1, column=0, sticky='nsew')
        chart.columnconfigure(0, weight=1)
        chart.rowconfigure(0, weight=1)
        self.timeline = tk.Canvas(chart, height=295, background='white', highlightthickness=0)
        self.timeline.grid(row=0, column=0, sticky='nsew')
        self._timeline_scroll = ttk.Scrollbar(chart, orient='vertical', command=self.timeline.yview)
        self._timeline_scroll.grid(row=0, column=1, sticky='ns')
        self._timeline_scroll.grid_remove()
        self.timeline.configure(yscrollcommand=self._timeline_scroll.set)
        self.timeline.bind('<Button-1>', self._select_span)
        legend = ttk.Label(frame, text='虚线＝计划发布　红线＝发布截止　橙线＝下发截止　'
                           '圆点＝实际发布　×＝缺测　虚框＝尚未观测到返回　空白＝未观测',
                           foreground=self._MUTED)
        legend.grid(row=2, column=0, sticky='ew', pady=(6, 2))
        self.timing_status = ttk.Label(frame, justify='left')
        self.timing_status.grid(row=3, column=0, sticky='ew')
        self.timing_detail = ttk.Label(frame, justify='left', foreground=self._MUTED)
        self.timing_detail.grid(row=4, column=0, sticky='ew')
        frame.bind('<Configure>', lambda event: self._wrap_labels(
            (legend, self.timing_status, self.timing_detail), event.width - 20))

    def _build_curves(self, tk, ttk):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text='实时通信曲线')
        bar = ttk.Frame(frame)
        bar.pack(fill='x', pady=(0, 6))
        ttk.Label(bar, text='近 10 秒 · 主机观测').pack(side='left', padx=(0, 10))
        ttk.Combobox(bar, textvariable=self._plot_choice,
                     values=(*_METRICS.values(), '异常分布'), state='readonly', width=18).pack(side='left')
        note = ttk.Label(frame, text='SDK 耗时含主机与控制器处理，纯网络延迟未获取', foreground=self._MUTED)
        note.pack(anchor='w', pady=(0, 4))
        self.plot = tk.Canvas(frame, height=260, background='white', highlightthickness=0)
        stats_frame = ttk.Frame(frame)
        stats_frame.pack(side='bottom', fill='x', pady=(6, 0))
        self.statistics = ttk.Treeview(stats_frame, columns=('metric', 'last', 'mean', 'p95', 'p99', 'max'),
                                       show='headings', height=len(_METRICS), style='Monitor.Treeview')
        for column, title in zip(self.statistics['columns'], ('指标 (ms)', '当前', '平均', 'P95', 'P99', '最大值')):
            self.statistics.heading(column, text=title)
            width = 135 if column == 'metric' else 75
            self.statistics.column(column, width=round(width * self._column_scale), anchor='center')
        for metric, label in _METRICS.items():
            self.statistics.insert('', 'end', iid=metric, values=(label, *([_UNKNOWN] * 5)))
        scroll = ttk.Scrollbar(stats_frame, orient='vertical', command=self.statistics.yview)
        self.statistics.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.statistics.pack(side='left', fill='x', expand=True)
        self.plot.pack(fill='both', expand=True)
        self.statistics.bind('<<TreeviewSelect>>', self._select_curve)

        def fit_table(event):
            available = event.height - bar.winfo_reqheight() - note.winfo_reqheight() - self._chart_line * 7
            rows = min(len(_METRICS), max(1, (available - self._row_height - 36) // self._row_height))
            if int(self.statistics.cget('height')) != rows:
                self.statistics.configure(height=rows)

        frame.bind('<Configure>', fit_table)

    def _select_curve(self, _event):
        selection = self.statistics.selection()
        if selection and selection[0] in _METRICS:
            self._plot_choice.set(_METRICS[selection[0]])

    def _build_calls(self, tk, ttk):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text='SDK 实时调用')
        bar = ttk.Frame(frame)
        bar.pack(fill='x', pady=(0, 5))
        ttk.Checkbutton(bar, text='暂停滚动', variable=self._paused).pack(side='left', padx=(0, 10))
        ttk.Checkbutton(bar, text='仅异常与未返回', variable=self._errors_only).pack(side='left')
        ttk.Label(bar, text=f'最近 {_HISTORY_CALLS} 条 · 选中查看参数和回包',
                  foreground=self._MUTED).pack(side='right')
        table_frame = ttk.Frame(frame)
        table_frame.pack(fill='both', expand=True)
        ids = ('time', 'operation', 'type', 'args', 'code', 'result', 'elapsed', 'outcome')
        self.calls = ttk.Treeview(table_frame, columns=ids, show='headings', style='Monitor.Treeview')
        columns = (
            ('相对时间 (s)', 104), ('SDK 函数', 234), ('类型', 67), ('参数', 135),
            ('返回码', 64), ('返回结果', 145), ('耗时 (ms)', 86), ('状态', 128),
        )
        for column, (title, width) in zip(ids, columns):
            self.calls.heading(column, text=title)
            self.calls.column(column, width=round(width * self._column_scale),
                              minwidth=self._heading_font.measure(title) + 16,
                              anchor='w' if column in ('operation', 'args', 'result') else 'center')
        scroll_y = ttk.Scrollbar(table_frame, orient='vertical', command=self.calls.yview)
        scroll_x = ttk.Scrollbar(table_frame, orient='horizontal', command=self.calls.xview)
        self.calls.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        scroll_y.pack(side='right', fill='y')
        scroll_x.pack(side='bottom', fill='x')
        self.calls.pack(fill='both', expand=True)
        self.calls.tag_configure('bad', foreground=self._RED)
        self.calls.tag_configure('pending', foreground='#866014')
        self.calls.bind('<<TreeviewSelect>>', self._call_detail)
        details = ttk.Frame(frame)
        details.pack(fill='x', pady=(8, 0))
        self.call_details = tk.Text(details, height=7, wrap='word', state='disabled', padx=8, pady=6,
                                    font=self._body_font, background='#f7f9fc', foreground=self._INK, relief='flat')
        scroll = ttk.Scrollbar(details, orient='vertical', command=self.call_details.yview)
        self.call_details.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.call_details.pack(side='left', fill='x', expand=True)

    def _build_comparison(self, tk, ttk):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text='指令与反馈')
        self.comparison_status = ttk.Label(frame, foreground=self._MUTED)
        self.comparison_status.pack(anchor='w', pady=(0, 5))
        columns = ('signal', 'command', 'feedback')
        table = ttk.Frame(frame)
        table.pack(fill='x')
        self.comparison = ttk.Treeview(table, columns=columns, show='headings', height=5, style='Monitor.Treeview')
        for column, title, width in zip(columns, ('信号 / 单位', '指令或参考', '实测反馈'), (200, 386, 386)):
            self.comparison.heading(column, text=title)
            width = round(width * self._column_scale)
            self.comparison.column(column, width=width, minwidth=width)
        for key, label in (
            ('joint', '关节角 (deg)'), ('pose', 'SDK 活动工具位姿 (m / rad)'),
            ('tcp', 'Base TCP 位置 (m)'), ('jaw', '夹爪开口 (SDK 原始量)'), ('gap', '标定夹距 (m)'),
        ):
            self._compare_rows[key] = label
            self.comparison.insert('', 'end', iid=key, values=(label, _UNKNOWN, _UNKNOWN))
        scroll_x = ttk.Scrollbar(table, orient='horizontal', command=self.comparison.xview)
        self.comparison.configure(xscrollcommand=scroll_x.set)
        scroll_x.pack(side='bottom', fill='x')
        self.comparison.pack(fill='x')
        bar = ttk.Frame(frame)
        bar.pack(fill='x', pady=(10, 4))
        ttk.Label(bar, text='PPO 策略、限幅、实际调用和读回',
                  font=self._heading_font).pack(side='left')
        ttk.Combobox(bar, textvariable=self._chain_choice, values=('最近含后续读回', '最新策略请求'),
                     state='readonly', width=16).pack(side='right')
        self.chain = tk.Text(frame, wrap='word', state='disabled', padx=10, pady=8, font=self._body_font, background='#f7f9fc',
                             foreground=self._INK, relief='flat', height=14)
        scroll = ttk.Scrollbar(frame, orient='vertical', command=self.chain.yview)
        self.chain.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.chain.pack(fill='both', expand=True)

    def _tick(self):
        self.history.ingest(self.receiver.drain())
        now = monotonic()
        rows = self.history.recent(now)
        self._render_status(rows, now)
        tab = self.notebook.index(self.notebook.select())
        if tab == 0:
            self._render_timeline(now)
        elif tab == 1:
            self._render_curves(rows, now)
        elif tab == 2:
            self._render_calls(now)
        else:
            self._render_comparison()
        self.root.after(self._interval_ms, self._tick)

    def _render_status(self, rows, now):
        from time import localtime, strftime, time

        latest = self.history.latest
        if latest is None:
            self._status['rx'].configure(text='等待数据', foreground=self._MUTED)
            return
        age = max(0., now - latest['t'])
        reception = '接收中' if age <= 1.0 else '已停更'
        if latest['kind'] == 'source_finished':
            reception = '发布端已结束'
        arm = {
            'disconnected': 'SDK 未连接', 'connected': 'SDK 已连接', 'connecting': '正在建立会话',
            'closing': '正在关闭会话', 'connect_unconfirmed': '连接未确认',
            'close_unconfirmed': '关闭回执未确认',
        }.get(latest['connection'], _UNKNOWN)
        if age > 1.0 and latest['kind'] != 'source_finished':
            arm += ' · 上次观测'
        period = latest.get('period_s')
        epoch = _slot_key(latest)
        samples, missed, deadline, started, failures, resolved = [], 0, 0, 0, 0, 0
        slots = set()
        for row in rows:
            kind = row['kind']
            if kind == 'sdk_begin':
                started += 1
            elif kind == 'sdk_end' and row['sdk_type'] != 'local' and row['outcome'] in ('ok', 'timeout', 'failure', 'exception'):
                resolved += 1
                failures += _sdk_failed(row)
            elif kind == 'control' and row['name'] in ('feedback', 'feedback_missed'):
                key = _slot_key(row)
                if row['name'] == 'feedback_missed':
                    missed += 1
                    deadline += bool(row['values'].get('deadline_exceeded'))
                elif epoch is not None and key is not None and key[0] == epoch[0]:
                    interval = row['values'].get('actual_period_s')
                    if _number(interval) and interval > 0:
                        samples.append(interval)
                if key is not None and _number(row.get('deadline_s')):
                    slots.add(key)
        window = min(_WINDOW_S, max(.25, now - self.history.first_s))
        target_hz = f'{1 / period:.1f}' if _number(period) and period > 0 else _UNKNOWN
        actual_hz = f'{1 / fmean(samples):.1f}' if samples and age <= 1.0 else _UNKNOWN
        failed = f'{failures / resolved:.1%} ({failures}/{resolved})' if resolved else _UNKNOWN
        overruns = f'{deadline / len(slots):.1%}' if slots else _UNKNOWN
        values = {
            'arm': arm, 'rx': reception, 'ip': latest.get('ip') or _UNKNOWN,
            'stage': _STAGE_NAMES.get(latest['stage'], latest['stage']),
            'rate': f'{target_hz} / {actual_hz}', 'sdk': f'{started / window:.1f}',
            'failures': failed, 'feedback': f'{missed} 次 / {overruns}',
            'loss': f"{self.history.sequence_gaps} / {latest['drops']} "
                    f"(淘汰 {self.receiver.evicted} · 无效 {self.receiver.invalid})",
            'updated': f"{strftime('%H:%M:%S', localtime(time() - age))} · {age:.1f}s 前",
        }
        for key, value in values.items():
            color = self._MUTED if key == 'rx' and reception != '接收中' else self._INK
            self._status[key].configure(text=value, foreground=color)

    def _render_timeline(self, now):
        canvas = self.timeline
        canvas.delete('all')
        self._timeline_items.clear()
        latest = self.history.latest
        font = self._chart_font
        if latest is None:
            self._timeline_scroll.grid_remove()
            canvas.create_text(16, 18, anchor='nw', text='等待发布端。闭环周期、阶段和截止时间未获取。',
                               font=font, fill=self._MUTED)
            return
        period = latest.get('period_s')
        view_s = int(self._cycle_count.get()) * period if _number(period) and period > 0 else 2.0
        right = min(now, latest['t'] + view_s * .65)
        deadline = latest.get('deadline_s')
        if _number(deadline) and now < deadline < now + view_s / 2:
            right = deadline + view_s * .05
        left = right - view_s
        x0 = self._timeline_left
        x1 = max(x0 + 40, canvas.winfo_width() - font.measure(f'{view_s * 1000:.0f}') // 2 - 12)
        chart_height = max(canvas.winfo_height(), self._chart_line * 9 + 30)
        canvas.configure(scrollregion=(0, 0, canvas.winfo_width(), chart_height))
        if chart_height > canvas.winfo_height():
            self._timeline_scroll.grid()
        else:
            self._timeline_scroll.grid_remove()
        top = self._chart_line + 12
        bottom = chart_height - self._chart_line * 2 - 12
        lane_height = (bottom - top) / len(self._LANES)

        def x(stamp):
            return x0 + (stamp - left) / view_s * (x1 - x0)

        lanes = {}
        for index, (key, (label, _)) in enumerate(self._LANES.items()):
            y = top + index * lane_height
            lanes[key] = y + lane_height / 2
            if index % 2 == 0:
                canvas.create_rectangle(x0, y, x1, y + lane_height, fill='#f4f7fa', width=0)
            canvas.create_line(x0, y + lane_height, x1, y + lane_height, fill=self._GRID)
            canvas.create_text(12, lanes[key], anchor='w', text=label, font=font, fill=self._INK)
        for tick in range(7):
            stamp = left + view_s * tick / 6
            canvas.create_line(x(stamp), top, x(stamp), bottom, fill=self._GRID)
            canvas.create_text(x(stamp), bottom + 5, anchor='n', text=f'{(stamp - left) * 1000:.0f}',
                               font=font, fill=self._MUTED)
        canvas.create_text(12, bottom + 5, anchor='nw', text='窗口相对时间 (ms)', font=font, fill=self._MUTED)
        if left < now < right:
            canvas.create_line(x(now), top, x(now), bottom, fill=self._MUTED)
            canvas.create_text(x(now) - 3, bottom + self._chart_line + 8, anchor='ne', text='当前',
                               font=font, fill=self._MUTED)

        slots, outcomes, budgets = {}, {}, {}
        for row in self.history.events:
            slot = _slot_key(row)
            if slot is None:
                continue
            if _number(row.get('release_s')):
                slots[slot] = row
            if row['kind'] == 'control' and row['name'] in ('feedback', 'feedback_missed'):
                outcomes[slot] = row
            if row['kind'] == 'budget' and _number(row.get('send_until_s')):
                budgets[slot] = row
        next_label_x = x0
        for slot, row in sorted(slots.items(), key=lambda item: item[1]['release_s']):
            release, deadline = row.get('release_s'), row.get('deadline_s')
            if left <= release <= right:
                release_x = x(release)
                canvas.create_line(release_x, top, release_x, bottom, fill=self._BLUE, dash=(3, 4))
                label = f'E{slot[0]}/#{slot[1]}'
                label_width = font.measure(label)
                if next_label_x <= release_x <= x1 - label_width:
                    canvas.create_text(release_x + 3, 5, anchor='nw', text=label, font=font, fill=self._BLUE)
                    next_label_x = release_x + label_width + 10
            if _number(deadline) and left <= deadline <= right:
                canvas.create_line(x(deadline), top, x(deadline), bottom, fill=self._RED, dash=(5, 3))
            outcome = outcomes.get(slot)
            if outcome is not None and left <= outcome['t'] <= right:
                at = x(outcome['t'])
                if outcome['name'] == 'feedback_missed':
                    detail = f'反馈缺测 · {_display(outcome["values"].get("error"))}'
                    first = canvas.create_line(at - 4, top - 4, at + 4, top + 4, fill=self._RED, width=2)
                    item = canvas.create_line(at - 4, top + 4, at + 4, top - 4, fill=self._RED, width=2)
                    self._timeline_items[first] = f'{_slot_name(outcome)}  ·  {detail}'
                else:
                    item = canvas.create_oval(at - 3, top - 3, at + 3, top + 3, fill=self._BLUE, width=0)
                    detail = f'实际发布 · 相对计划 {(outcome["t"] - release) * 1000:+.2f} ms'
                self._timeline_items[item] = f'{_slot_name(outcome)}  ·  {detail}'
        for row in budgets.values():
            until = row['send_until_s']
            if left <= until <= right:
                canvas.create_line(x(until), top, x(until), bottom, fill='#a75423', dash=(2, 4))

        def draw_interval(row, lane, label, *, end=None, pending=False, unknown=False, failed=False):
            start = row['started_s']
            if start > right or (end is not None and end < left) or (end is None and start < left):
                return
            y = lanes[lane]
            color = self._RED if failed else self._LANES[lane][1]
            start_x = x(max(start, left))
            end_x = x(min(end, right)) if end is not None else start_x
            end_x = min(x1, max(start_x + 2, end_x))
            if unknown:
                item = canvas.create_line(start_x, y - 8, start_x, y + 8, fill=color, width=3)
            else:
                item = canvas.create_rectangle(start_x, y - 8, end_x, y + 8, outline=color,
                                               fill='' if pending else color, dash=(4, 2) if pending else ())
            if pending:
                duration = f'已等待 ≥ {(now - start) * 1000:.1f} ms，回执尚未观测'
            elif unknown:
                duration = '结束时间未获取'
            else:
                duration = f'实测 {(end - start) * 1000:.2f} ms'
            deadline = row.get('deadline_s')
            remaining = f' · 发布预算余量 {(deadline - end) * 1000:+.1f} ms' if (
                not pending and end is not None and _number(deadline)) else ''
            self._timeline_items[item] = f'{_slot_name(row)}  ·  {label}  ·  {duration}{remaining}'

        for row in self.history.calls.values():
            operation = row['operation']
            lane = {'rm_get_current_arm_state': 'arm', 'rm_get_gripper_state': 'jaw'}.get(operation, 'other')
            if row['sdk_type'] == 'command':
                lane = 'command'
            state = row['outcome']
            pending = state == 'pending'
            unknown = state == 'unobserved'
            end = now if pending else None if unknown else row['t']
            draw_interval(row, lane, f'{operation} · {_STATUS[state]}', end=end,
                          pending=pending, unknown=unknown, failed=state in ('failure', 'timeout', 'exception'))
        span_names = {'inference': '策略前向', 'wait_read': '等待进入回读窗口', 'wait_release': '等待发布时刻'}
        for row in self.history.events:
            if row['kind'] == 'span' and row['t'] >= left:
                lane = 'inference' if row['name'] == 'inference' else 'wait'
                draw_interval(row, lane, span_names[row['name']], end=row['t'], failed=row.get('failed', False))

        key = _slot_key(latest)
        done = outcomes.get(key)
        status = f'最近周期 {_slot_name(latest)}'
        if _number(latest.get('deadline_s')):
            measured_until = done['t'] if done is not None else now
            state = '已发布' if done and done['name'] == 'feedback' else '缺测' if done else '待发布'
            status += f'  ·  {state}  ·  发布截止余量 {(latest["deadline_s"] - measured_until) * 1000:+.1f} ms'
            timing_error = done['values'].get('timing_error_s') if done is not None else None
            if _number(timing_error):
                status += f'  ·  发布偏差 {timing_error * 1000:+.2f} ms'
        else:
            status += '  ·  发布截止未获取'
        if budgets:
            budget_key, budget = next(reversed(budgets.items()))
            ends = [row['t'] for row in self.history.calls.values()
                    if _slot_key(row) == budget_key and row['sdk_type'] == 'command' and row['kind'] == 'sdk_end']
            measured_until = max(ends) if ends else budget['t']
            subject = '最后调用返回' if ends else '预算计算时'
            status += f'  ·  #{budget_key[1]} {subject}下发余量 {(budget["send_until_s"] - measured_until) * 1000:+.1f} ms'
        self.timing_status.configure(text=status)
        self.timing_detail.configure(text=self._timeline_selection or '选中时序区间以查看周期、耗时和截止余量。')

    def _select_span(self, _event):
        current = self.timeline.find_withtag('current')
        if current and current[0] in self._timeline_items:
            self._timeline_selection = self._timeline_items[current[0]]
            self.timing_detail.configure(text=self._timeline_selection)

    def _render_curves(self, rows, now):
        canvas = self.plot
        canvas.delete('all')
        series, anomalies = self.history.series(rows)
        for metric, label in _METRICS.items():
            result = _statistics(series[metric])
            cells = [f'{value:.2f}' for value in result] if result else [_UNKNOWN] * 5
            self.statistics.item(metric, values=(label, *cells))
        selected = self._plot_choice.get()
        metric = next((key for key, label in _METRICS.items() if label == selected), None)
        reference = None
        if metric is not None:
            plotted = [(selected, self._BLUE, series[metric])]
            latest = self.history.latest or {}
            period = latest.get('period_s')
            reference = period * 1000 if _number(period) and period > 0 else None
            unit = 'ms'
        else:
            plotted = []
            covered_bins = {min(9, max(0, int(row['t'] - now + _WINDOW_S))) for row in rows}
            for label, color, samples in zip(_ANOMALIES.values(), (self._RED, '#a75423', '#6a4ab2', '#476070'),
                                             anomalies.values()):
                buckets = [0] * 10
                for stamp, amount in samples:
                    index = min(9, max(0, int(stamp - now + _WINDOW_S)))
                    buckets[index] += amount
                plotted.append((label, color, [(now - 9.5 + i, total) for i, total in enumerate(buckets)
                                               if i in covered_bins]))
            unit = '次 / 秒'
        maximum = max([1., reference or 0., *(value for _, _, points in plotted for _, value in points)]) * 1.12
        font = self._chart_font
        x0 = max(font.measure(unit), font.measure(f'{maximum:.1f}')) + 20
        x1 = max(x0 + 40, canvas.winfo_width() - 20)
        y0 = self._chart_line + 12
        y1 = max(y0 + 1, canvas.winfo_height() - self._chart_line * 2 - 10)

        def x(stamp):
            return x1 + (stamp - now) / _WINDOW_S * (x1 - x0)

        def y(value):
            return y1 - value / maximum * (y1 - y0)

        canvas.create_text(8, 5, anchor='nw', text=unit, font=font, fill=self._MUTED)
        tick_intervals = max(1, min(4, (y1 - y0) // (self._chart_line + 3)))
        for tick in range(tick_intervals + 1):
            value = maximum * tick / tick_intervals
            canvas.create_line(x0, y(value), x1, y(value), fill=self._GRID)
            canvas.create_text(x0 - 7, y(value), anchor='e', text=f'{value:.1f}', font=font, fill=self._MUTED)
        for tick in range(6):
            offset = -_WINDOW_S + tick * 2
            canvas.create_text(x(now + offset), y1 + 4, anchor='n', text=f'{offset:g}', font=font, fill=self._MUTED)
        canvas.create_text(8, y1 + self._chart_line + 6, anchor='nw', text='距当前 (s)', font=font, fill=self._MUTED)
        if reference is not None:
            canvas.create_line(x0, y(reference), x1, y(reference), fill='#a75423', dash=(5, 3))
            canvas.create_text(x1 - 4, y(reference) - 3, anchor='se',
                               text=f'目标周期 {reference:g} ms', font=font, fill='#a75423')
        legend_x = x0
        for label, color, points in plotted:
            canvas.create_text(legend_x, 5, anchor='nw', text=label, font=font, fill=color)
            legend_x += font.measure(label) + 24
            for (previous_s, previous), (stamp, value) in zip(points, points[1:]):
                if stamp - previous_s <= 1.1:
                    canvas.create_line(x(previous_s), y(previous), x(stamp), y(value), fill=color, width=2)
            if points:
                stamp, value = points[-1]
                canvas.create_oval(x(stamp) - 2, y(value) - 2, x(stamp) + 2, y(value) + 2, fill=color, width=0)
        if not any(points for _, _, points in plotted):
            canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=_UNKNOWN, font=font, fill=self._MUTED)

    def _render_calls(self, now):
        if self._paused.get():
            return
        visible = {}
        for call_id, row in reversed(self.history.calls.items()):
            outcome = row['outcome']
            if self._errors_only.get() and outcome in ('ok', 'returned'):
                continue
            visible[str(call_id)] = row
        current = set(self.calls.get_children())
        for key in current - visible.keys():
            self.calls.delete(key)
        for index, (key, row) in enumerate(visible.items()):
            outcome = row['outcome']
            elapsed = (_UNKNOWN if outcome == 'unobserved' else
                       f'{(now - row["started_s"]) * 1000:.1f}+' if outcome == 'pending' else
                       f'{(row["t"] - row["started_s"]) * 1000:.2f}')
            status = ('bad',) if outcome in ('failure', 'timeout', 'exception', 'unknown', 'unobserved') else ()
            if outcome == 'pending':
                status = ('pending',)
            cells = (f'{row["started_s"] - self.history.first_s:.3f}', row['operation'],
                     _SDK_TYPES[row['sdk_type']], _display(row.get('arguments'), 38), _display(row.get('code')),
                     _display(row.get('result'), 42), elapsed, _STATUS[outcome])
            if key in current:
                if tuple(str(value) for value in self.calls.item(key, 'values')) != cells:
                    self.calls.item(key, values=cells, tags=status)
                if self.calls.index(key) != index:
                    self.calls.move(key, '', index)
            else:
                self.calls.insert('', index, iid=key, values=cells, tags=status)
        self._displayed_calls = visible
        self._call_detail()

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state='normal')
        widget.delete('1.0', 'end')
        widget.insert('1.0', text)
        widget.configure(state='disabled')

    def _call_detail(self, _event=None):
        selection = self.calls.selection()
        row = self._displayed_calls.get(selection[0]) if selection else None
        if row is None:
            detail = '选择一条调用查看参数、返回结果和会话关联。'
        else:
            important = {key: row.get(key) for key in ('arguments', 'code', 'result', 'error')
                         if row.get(key) is not None}
            ended = f'{row["t"]:.6f}' if row['kind'] == 'sdk_end' else _UNKNOWN
            detail = (f'{row["operation"]}   {_STATUS[row["outcome"]]}   {_slot_name(row)}\n'
                      f'会话 {row["session"]}   调用 {row["call_id"]}   事件 {row["seq"]}\n'
                      f'主机单调时钟 (s)   开始 {row["started_s"]:.6f}   返回 {ended}\n'
                      + json.dumps(important, ensure_ascii=False, indent=2))
        if detail != self._last_drawn_detail:
            self._set_text(self.call_details, detail)
            self._last_drawn_detail = detail

    def _render_comparison(self):
        calls = list(reversed(self.history.calls.values()))
        controls = [row for row in self.history.events if row['kind'] == 'control']
        request = next((row for row in reversed(controls) if row['name'] == 'policy_request'), None)
        feedback = next((row for row in reversed(controls) if row['name'] == 'feedback'), None)
        request_key = _slot_key(request) if request else None
        feedback_key = _slot_key(feedback) if feedback else None
        if (self._chain_choice.get() == '最近含后续读回' and feedback_key is not None
                and request_key is not None and feedback_key[0] == request_key[0]):
            request = next((row for row in reversed(controls) if row['name'] == 'policy_request'
                            and _slot_key(row) is not None and row['epoch'] == feedback_key[0]
                            and row['cycle'] < feedback_key[1]), request)
            request_key = _slot_key(request)
        context_commands = [row for row in calls if request_key is None or _slot_key(row) == request_key]
        following = None
        if request_key is not None:
            feedbacks = [row for row in controls if row['name'] == 'feedback' and _slot_key(row) is not None
                         and row['epoch'] == request_key[0]]
            following = next((row for row in feedbacks if row['cycle'] > request_key[1]), None)
            feedback = following or next((row for row in feedbacks if row['cycle'] == request_key[1]), None)
            read_scope = [row for row in calls if feedback is not None and _slot_key(row) == _slot_key(feedback)
                          and row['t'] <= feedback['t']]
            comparison_label = f'策略请求 {_slot_name(request)}   ·   读回 {_slot_name(feedback) if feedback else _UNKNOWN}'
        else:
            read_scope = calls
            comparison_label = '最近 SDK 指令与各设备最近读回'
        self.comparison_status.configure(text=comparison_label)

        def sdk_value(operation, field, *, read=False):
            scope = read_scope if read else context_commands
            for row in scope:
                if row['operation'] == operation and (not read or row['outcome'] == 'ok'):
                    value = row.get('result' if read else 'arguments')
                    if read and isinstance(value, dict):
                        return value.get(field)
                    if not read and isinstance(value, list) and value:
                        return value[0]
            return None

        actual = feedback['values'] if feedback else {}
        decision = request['values'] if request else {}
        jaw_command = next((row['values'] for row in reversed(controls)
                            if row['name'] == 'jaw_command' and _slot_key(row) == request_key), {})
        arrival = next((row for row in reversed(controls) if row['name'] in _ARRIVAL_LABELS), None)
        traditional = arrival['values'] if arrival and arrival['name'] in (
            'move_completed', 'traditional_stage_completed', 'traditional_segment_arrived') else {}
        pose = sdk_value('rm_movel', None)
        target_tcp = (pose[:3] if request_key is not None and isinstance(pose, list)
                      else traditional.get('target_tcp_base_m', traditional.get('target_tcp_m')))
        measured_tcp = actual.get('tcp_base_m', traditional.get('tcp_base_m', traditional.get('tcp_m')))
        joint = sdk_value('rm_get_current_arm_state', 'joint', read=True)
        opening = sdk_value('rm_get_gripper_state', 'actpos', read=True)
        tcp_reference = _pose(target_tcp)
        if target_tcp is None and actual.get('tcp_reference_base_m') is not None:
            tcp_reference = _pose(actual['tcp_reference_base_m']) + '（已接受参考）'
        cells = {
            'joint': (_pose(sdk_value('rm_movej', None)), _pose(actual.get('joint_deg') if joint is None else joint)),
            'pose': (_pose(pose), _pose(sdk_value('rm_get_current_arm_state', 'pose', read=True))),
            'tcp': (tcp_reference, _pose(measured_tcp)),
            'jaw': (_display(sdk_value('rm_set_gripper_position', None)),
                    _display(actual.get('jaw_opening_raw') if opening is None else opening)),
            'gap': (_display(jaw_command.get('applied_width_m')), _display(actual.get('gripper_width_m'))),
        }
        for key, (target, measured) in cells.items():
            self.comparison.item(key, values=(self._compare_rows[key], target, measured))

        if request is None:
            lines = ['PPO 请求未获取。上方显示可用的 SDK 指令与实际反馈。']
        else:
            limits = [row['values'].get('reason') for row in controls if _slot_key(row) == request_key
                      and row['name'] in ('arm_request_limited', 'jaw_request_limited', 'command_deferred', 'force_pick')]
            commands = [row for row in reversed(context_commands) if row['sdk_type'] == 'command']
            lines = [
                f'{_STAGE_NAMES.get(request["stage"], request["stage"])}  ·  {_slot_name(request)}',
                f'策略原始输出   {_display(decision.get("raw_action"))}',
                f'转换后动作     {_display(decision.get("action"))}',
                f'TCP 增量 (m)   {_pose(decision.get("tcp_delta_base_m"))}',
                f'候选 TCP (m)   {_pose(decision.get("tcp_candidate_base_m"))}   '
                f'候选夹距 (m) {_display(decision.get("jaw_target_m"))}',
                f'限幅或延后     {_display([item for item in limits if item] or decision.get("reason"))}   '
                f'候选空间限幅 {_display(decision.get("sim_workspace_limited", decision.get("pregrasp_floor_limited")))}',
                '实际调用       ' + ('\n               '.join(
                    f'{row["operation"]} #{row["call_id"]} {_display(row.get("arguments"))} · {_STATUS[row["outcome"]]}'
                    for row in commands) or _UNKNOWN),
            ]
            if following is not None:
                measured = following['values']
                lines.append(f'后续读回 {_slot_name(following)}   TCP {_pose(measured.get("tcp_base_m"))} m   '
                             f'夹距 {_display(measured.get("gripper_width_m"))} m   '
                             f'夹爪模式 {_display(measured.get("jaw_mode"))}   力 {_display(measured.get("jaw_force_g"))} g')
                lines.append(f'已观测位移     TCP {_pose(measured.get("tcp_delta_base_m"))} m   '
                             f'关节 {_pose(measured.get("joint_delta_deg"))} deg')
            else:
                lines.append(f'后续读回       {_UNKNOWN}')
        if arrival:
            lines.append(f'最近控制判定（可跨周期）   {_ARRIVAL_LABELS[arrival["name"]]} · {_slot_name(arrival)}')
        else:
            lines.append(f'运动到位判定   {_UNKNOWN}')
        finish = next((row['values'] for row in reversed(controls) if row['name'] == 'run_finished'), None)
        if finish is not None:
            lines.append(f'回合状态       {_display(finish.get("status"))}   '
                         f'实物验收 {_display(finish.get("physical_success"))}')
        text = '\n'.join(lines)
        if text != self._last_chain:
            self._set_text(self.chain, text)
            self._last_chain = text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', required=True, type=str, help='控制端使用的同机 Unix Socket 路径')
    parser.add_argument('--refresh-hz', type=int, choices=range(5, 11), default=8, help='GUI 刷新 Hz（默认 8）')
    parser.add_argument('--font-size', type=int, choices=range(11, 19), metavar='11–18', default=_DEFAULT_FONT_SIZE,
                        help=f'界面字号（默认 {_DEFAULT_FONT_SIZE} 磅）')
    args = parser.parse_args(argv)
    receiver = None
    root = None
    try:
        import tkinter as tk

        receiver = _Receiver(args.socket)
        root = tk.Tk()
        receiver.start()
        _MonitorWindow(root, receiver, args.refresh_hz, font_size=args.font_size)
        root.mainloop()
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f'通信监控启动或运行失败 · {exc}', file=sys.stderr)
        return 1
    finally:
        if receiver is not None:
            receiver.close()
        if root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
