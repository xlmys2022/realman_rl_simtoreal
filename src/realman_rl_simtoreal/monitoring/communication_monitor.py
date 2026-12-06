"""RealMan SDK 应用层通信查看器。发布器和查看器通过本机 Unix 数据报通信。"""

import argparse
from collections import deque
from contextlib import contextmanager
import errno
from itertools import islice
import json
from math import isfinite
import os
from pathlib import Path
import socket
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4


_PACKET_BYTES = 4096
_HISTORY = 200
_UNKNOWN = '未获取'
_OPEN, _CLOSE = 'rm_create_robot_arm', 'rm_delete_robot_arm'
_INFO, _TRAJECTORY = 'rm_get_robot_info', 'rm_get_arm_current_trajectory'


def _socket_path():
    runtime = os.getenv('XDG_RUNTIME_DIR') or f'/tmp/realman-monitor-{os.geteuid()}'
    path = os.getenv('REALMAN_MONITOR_SOCKET') or Path(runtime) / 'realman-communication.sock'
    return Path(path).expanduser().absolute()


def _snapshot(value, depth=3):
    """只复制有限的普通 Python 值，回包可以继续由原调用方处理。"""
    kind = type(value)
    if value is None or kind is bool:
        return value
    if kind is int:
        return value if value.bit_length() <= 64 else None
    if kind is float:
        return value if isfinite(value) else None
    if kind is str:
        return value if len(value) <= 128 else value[:128] + '…'
    if depth > 0 and kind in (list, tuple):
        return [_snapshot(item, depth - 1) for item in value[:16]]
    if depth > 0 and kind is dict:
        return {key[:64]: _snapshot(item, depth - 1) for key, item in islice(value.items(), 16)
                if type(key) is str}
    return None


class _Publisher:
    def __init__(self, path, ip, port):
        self.path = str(path)
        self.source = dict(session=uuid4().hex, origin=monotonic(), ip=ip, port=port)
        self.connection = 'SDK 未连接'
        self.events = deque(maxlen=128)
        self.seq = 0
        self.closed = False
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK)
        self.worker = Thread(target=self._send, name='realman-communication', daemon=True)
        try:
            self.worker.start()
        except BaseException:
            self.socket.close()
            raise

    def _publish(self, kind, stamp, **fields):
        self.seq += 1
        # 单生产者追加、单消费者取出。满队列自动淘汰旧事件。
        self.events.append(dict(self.source, seq=self.seq, kind=kind, t=stamp, connection=self.connection, **fields))

    def begin(self, operation, arguments):
        call_id = self.seq + 1
        if operation == _OPEN:
            self.connection = '正在连接'
        elif operation == _CLOSE:
            self.connection = '正在断开'
        payload = None if operation == _INFO else _snapshot(arguments)
        self._publish('begin', monotonic(), call=call_id, operation=operation, arguments=payload, state='等待返回')
        info = getattr(arguments[1], '_obj', None) if operation == _INFO else None
        return call_id, operation, info

    def end(self, call, started, ended, result, error):
        call_id, operation, info = call
        code, data = result, None
        if operation == _OPEN:
            handle = getattr(result, 'id', None)
            connected = type(handle) is int and handle > 0
            self.connection = 'SDK 已连接' if connected else '连接未确认'
            code, data = None, {'handle_id': handle}
        elif operation == _CLOSE:
            self.connection = 'SDK 已断开' if result == 0 else '断开未确认'
        elif operation == _INFO and result == 0:
            fields = ('arm_model', 'force_type', 'arm_dof', 'robot_controller_version')
            data = {field: getattr(info, field, None) for field in fields}
        elif operation == _TRAJECTORY and type(result) is dict:
            code, data = result.get('return_code'), result
        elif type(result) in (list, tuple) and len(result) == 2:
            code, data = result

        if error is not None:
            message = error.args[0] if error.args and type(error.args[0]) is str else ''
            state, code, data = '调用异常', None, f'{type(error).__name__} {message}'.strip()[:180]
        elif operation == _OPEN:
            state = 'SDK 已确认' if connected else '连接未确认'
        elif type(code) is int:
            state = {0: 'SDK 已确认', -2: '接收失败或超时'}.get(code, 'SDK 返回失败')
        else:
            state = '结果未获取'
            code, data = None, result if data is None else data
        self._publish('end', ended, call=call_id, operation=operation, started=started,
                      code=_snapshot(code), result=_snapshot(data), state=state)

    def _send(self):
        encode = json.JSONEncoder(ensure_ascii=False, separators=(',', ':')).encode
        with self.socket:
            while True:
                try:
                    row = self.events.popleft()
                except IndexError:
                    if self.closed and not self.events:
                        return
                    sleep(.004)
                    continue
                try:
                    packet = encode(row).encode()
                    if len(packet) <= _PACKET_BYTES:
                        self.socket.sendto(packet, self.path)
                except (OSError, TypeError, ValueError):
                    # 查看器缺席或接收队列已满时继续处理后续事件。
                    pass

    def close(self):
        self.closed = True
        self.worker.join(.04)


def create_publisher(ip, port):
    """由 SDK 连接显式加载的观测工厂。"""
    return _Publisher(_socket_path(), ip, port)


@contextmanager
def _listen(path):
    import fcntl

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = path.parent.stat()
    if parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
        raise ValueError('监听地址须位于当前用户的私有目录（0700）')
    with path.with_name(path.name + '.lock').open('a') as lock, socket.socket(
            socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as listener:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            listener.bind(str(path))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or not path.is_socket():
                raise
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as probe:
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    path.unlink()
                else:
                    raise exc
            listener.bind(str(path))
        try:
            yield listener
        finally:
            path.unlink(missing_ok=True)


def _preview(value):
    text = _UNKNOWN if value is None else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 32 else text[:31] + '…'


class _Viewer:
    def __init__(self, root, listener):
        import tkinter as tk
        from tkinter import font, ttk

        self.root, self.listener = root, listener
        self.inbox, self.latencies = deque(maxlen=2 * _HISTORY), deque(maxlen=1500)
        self.calls = {}
        self.latest = self.pending = None
        self.gaps = 0
        self.detail_text = ''
        root.title('RealMan 通信监控')
        root.geometry(f'{min(1320, root.winfo_screenwidth() - 40)}x{min(810, root.winfo_screenheight() - 80)}')
        body = font.nametofont('TkDefaultFont', root=root)
        body.configure(size=14)
        self.body = body
        ttk.Style(root).configure('Treeview', rowheight=body.metrics('linespace') + 10)
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill='both', expand=True)
        self.status = ttk.Label(frame, text='等待数据 · SDK 会话未获取')
        self.status.pack(anchor='w', pady=(0, 8))
        self.chart = tk.Canvas(frame, height=165, background='white', highlightthickness=0)
        self.chart.pack(fill='x', pady=(0, 8))
        table = ttk.Frame(frame)
        table.pack(fill='both', expand=True)
        columns = ('time', 'operation', 'arguments', 'code', 'result', 'ms', 'state')
        self.tree = ttk.Treeview(table, columns=columns, show='headings')
        for key, title, width in zip(columns, ('开始 (s)', 'SDK 函数', '参数', '返回码', '回包', '耗时 (ms)', '状态'),
                                     (95, 280, 155, 70, 165, 100, 160)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, minwidth=width)
        for orient, view in (('vertical', self.tree.yview), ('horizontal', self.tree.xview)):
            bar = ttk.Scrollbar(table, orient=orient, command=view)
            bar.pack(side='right' if orient == 'vertical' else 'bottom', fill='y' if orient == 'vertical' else 'x')
            self.tree.configure(**{('y' if orient == 'vertical' else 'x') + 'scrollcommand': bar.set})
        self.tree.pack(fill='both', expand=True)
        self.details = tk.Text(frame, height=4, wrap='word', font=body, state='disabled')
        self.details.pack(fill='x', pady=(8, 0))
        self.tree.bind('<<TreeviewSelect>>', self._detail)
        root.createfilehandler(listener, tk.READABLE, self._receive)
        self._refresh()

    def _receive(self, _fd, _mask):
        for _ in range(64):
            try:
                packet = self.listener.recv(_PACKET_BYTES + 1)
            except BlockingIOError:
                break
            try:
                row = json.loads(packet) if len(packet) <= _PACKET_BYTES else None
                if isinstance(row, dict) and row.get('kind') in ('begin', 'end'):
                    self.inbox.append(row)
            except ValueError:
                pass

    def _accept(self, row):
        if self.latest and row['session'] != self.latest['session']:
            if row['origin'] < self.latest['origin']:
                return
            self.tree.delete(*self.tree.get_children())
            self.calls.clear()
            self.latencies.clear()
            self.latest = self.pending = None
            self.gaps = 0
        last = self.latest['seq'] if self.latest else 0
        if row['seq'] <= last:
            return
        self.gaps += row['seq'] - last - 1
        self.latest = row
        call = str(row['call'])
        if self.pending and self.pending != call:
            self.calls[self.pending]['state'] = '返回未获取'
            self.tree.set(self.pending, 'state', '返回未获取')
        self.pending = call if row['kind'] == 'begin' else None
        entry = self.calls.setdefault(call, {})
        entry.update(row)
        started = entry.get('started', entry['t'])
        elapsed = (entry['t'] - started) * 1000 if row['kind'] == 'end' else None
        cells = (f"{started - entry['origin']:.3f}", entry['operation'], _preview(entry.get('arguments')),
                 _preview(entry.get('code')), _preview(entry.get('result')),
                 f'{elapsed:.2f}' if elapsed is not None else '—', entry['state'])
        if self.tree.exists(call):
            self.tree.item(call, values=cells)
        else:
            self.tree.insert('', 0, iid=call, values=cells)
            if len(self.calls) > _HISTORY:
                oldest = next(iter(self.calls))
                self.calls.pop(oldest)
                self.tree.delete(oldest)
        if elapsed is not None:
            self.latencies.append((entry['t'], elapsed))

    def _detail(self, _event=None):
        selection = self.tree.selection()
        row = self.calls.get(selection[0]) if selection else None
        text = '选中一条调用查看参数和回包。'
        if row:
            details = dict(参数=row.get('arguments', _UNKNOWN), 返回码=row.get('code', _UNKNOWN),
                           回包=row.get('result', _UNKNOWN))
            text = f"{row['operation']} · 调用 #{row['call']} · {row['state']}\n" + json.dumps(
                details, ensure_ascii=False, indent=2)
        if text == self.detail_text:
            return
        self.detail_text = text
        self.details.configure(state='normal')
        self.details.delete('1.0', 'end')
        self.details.insert('1.0', text)
        self.details.configure(state='disabled')

    def _draw(self, now):
        canvas = self.chart
        canvas.delete('all')
        canvas.create_text(10, 6, anchor='nw', text='SDK 调用耗时 (ms) · 最近 10 秒')
        visible = [(stamp, ms) for stamp, ms in self.latencies if 0 <= now - stamp <= 10]
        peak = max((ms for _, ms in visible), default=0.)
        ceiling = max(1., peak * 1.15)
        x0 = max(55, self.body.measure(f'{ceiling:.1f}') + 18)
        x1, y0, y1 = max(x0 + 35, canvas.winfo_width() - 24), 42, 132
        for fraction in (0., .5, 1.):
            y = y1 - fraction * (y1 - y0)
            canvas.create_line(x0, y, x1, y, fill='#dbe3eb')
            canvas.create_text(x0 - 8, y, anchor='e', text=f'{ceiling * fraction:.1f}')
        for offset in (-10, -5, 0):
            x = x1 + offset * (x1 - x0) / 10
            canvas.create_text(x, y1 + 6, anchor='n', text=f'{offset} s')
        points = [(x1 - (now - stamp) * (x1 - x0) / 10, y1 - ms * (y1 - y0) / ceiling)
                  for stamp, ms in visible]
        if len(points) > 1:
            canvas.create_line([coord for point in points for coord in point], fill='#205d98', width=2)
        if points:
            x, y = points[-1]
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill='#205d98', width=0)

    def _refresh(self):
        received = bool(self.inbox)
        while self.inbox:
            try:
                self._accept(self.inbox.popleft())
            except (KeyError, TypeError, ValueError):
                continue
        if received:
            self._detail()
        now = monotonic()
        if self.latest:
            row = self.latest
            age = max(0., now - row['t'])
            reception = '接收中' if age <= 1. else '数据已停更 · SDK 为最后观测状态'
            self.status.configure(text=f"{row['ip']}:{row['port']}    {row['connection']}    "
                                       f"{reception}    事件断档 {self.gaps}    更新 {age:.1f} s 前")
        self._draw(now)
        self.root.after(125, self._refresh)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, default=_socket_path(), help='监听地址（默认同 REALMAN_MONITOR_SOCKET）')
    args = parser.parse_args(argv)
    import tkinter as tk

    try:
        with _listen(args.socket.expanduser().absolute()) as listener:
            root = tk.Tk()
            _Viewer(root, listener)
            root.mainloop()
    except (OSError, ValueError, tk.TclError) as exc:
        parser.exit(1, f'通信查看器启动失败 · {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
