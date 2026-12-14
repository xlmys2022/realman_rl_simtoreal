"""RealMan SDK 单句柄连接。超时为进程级设置，收发在同一把锁下串行。"""

from ctypes import byref
from functools import lru_cache
from importlib import import_module
from ipaddress import IPv4Address
from os import getenv
from threading import Lock, RLock
from time import monotonic

from . import HardwareError, HardwareTimeout


def _check_status(operation, status):
    if status == -2:
        raise HardwareTimeout(f"{operation} 接收失败或超时（SDK {status}）")
    if status != 0:
        raise HardwareError(f"{operation} 失败（SDK {status}）")


@lru_cache(maxsize=1)
def _load_sdk():
    try:
        sdk = import_module("Robotic_Arm.rm_robot_interface")
    except (ImportError, OSError) as exc:
        raise HardwareError(f"无法加载 RealMan SDK，请安装 requirements-vendor.txt · {exc}") from exc
    # 单线程模式逐条等待回执，由适配器管理采样与运动超时。
    _check_status("初始化 RealMan SDK", sdk.rm_init(sdk.rm_thread_mode_e.RM_SINGLE_MODE_E))
    return sdk


def _load_observer(ip, port):
    spec = getenv("REALMAN_SDK_OBSERVER")
    if spec:
        try:
            module, name = spec.split(":", 1)
            # 兼容现场启动脚本中已设置的观察器路径，仍按需加载插件。
            if module == "realman_rl_simtoreal.monitoring.communication_monitor":
                module = "realman_rl_simtoreal.common.monitoring.communication_monitor"
            return getattr(import_module(module), name)(ip, port)
        except Exception:
            return None
    return None


class RealManConnection:
    """管理 SDK 生命周期、超时与回包格式，设备驱动解释具体字段。"""

    _session_lock = Lock()

    def __init__(self, ip, port, timeout_ms):
        self.ip = str(IPv4Address(ip))
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("控制器端口必须为 1–65535")
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 60_000:
            raise ValueError("控制器通信超时必须为 1–60000 ms")
        self.port = port
        self.timeout_ms = timeout_ms
        self.lock = RLock()
        self._owns_session = False
        self._client = None
        self._sdk = None
        self._observer = None
        self.connected = False

    def _invoke(self, operation, function, *args):
        observer = self._observer
        if observer is None:
            return function(*args)
        try:
            call = observer.begin(operation, args)
        except Exception:
            return function(*args)

        started = monotonic()
        result = error = None
        try:
            result = function(*args)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                observer.end(call, started, monotonic(), result, error)
            except Exception:
                pass

    def open(self):
        with self.lock:
            if not self._session_lock.acquire(blocking=False):
                raise HardwareError("本进程已有 RealMan 连接")
            self._owns_session = True
            try:
                self._observer = _load_observer(self.ip, self.port)
                self._sdk = _load_sdk()
                self._client = self._sdk.RoboticArm()
                self._client.rm_set_timeout(self.timeout_ms)
                try:
                    handle = self._invoke("rm_create_robot_arm", self._client.rm_create_robot_arm, self.ip, self.port)
                except (ValueError, OSError) as exc:
                    raise HardwareError(f"连接 RealMan {self.ip}:{self.port} 失败 · {exc}") from exc
                if handle.id <= 0:
                    raise HardwareError(f"连接 RealMan {self.ip}:{self.port} 失败（句柄 {handle.id}）")
                self.connected = True
            except BaseException as exc:
                try:
                    self.close()
                except Exception as close_error:
                    exc.add_note(str(close_error))
                raise

    def close(self):
        with self.lock:
            if not self._owns_session:
                return
            try:
                if self._client is not None and getattr(self._client, "handle", None):
                    _check_status("断开 RealMan", self._invoke("rm_delete_robot_arm", self._client.rm_delete_robot_arm))
            finally:
                self.connected = False
                self._client = self._sdk = None
                self._owns_session = False
                self._session_lock.release()
                observer, self._observer = self._observer, None
                if observer is not None:
                    try:
                        observer.close()
                    except Exception:
                        pass

    def _require_connection(self):
        if not self.connected:
            raise HardwareError("RealMan 未连接")

    def read_identity(self):
        with self.lock:
            self._require_connection()
            sdk = self._sdk
            info = sdk.rm_robot_info_t()
            _check_status("rm_get_robot_info", self._invoke("rm_get_robot_info", sdk.rm_get_robot_info,
                                                         self._client.handle, byref(info)))
            return {
                "arm_model_value": info.arm_model,
                "force_type_value": info.force_type,
                "arm_dof": info.arm_dof,
                "controller_generation": info.robot_controller_version,
            }, int(sdk.rm_force_type_e.RM_MODEL_RM_ISF_E)

    def set_receive_timeout(self, timeout_ms):
        """在已独占的连接上调整当前 SDK 接收超时，单位 ms。"""
        with self.lock:
            self._require_connection()
            self._client.rm_set_timeout(timeout_ms)

    def read(self, operation):
        with self.lock:
            self._require_connection()
            status, data = self._invoke(operation, getattr(self._client, operation))
            _check_status(operation, status)
            return data

    def command(self, operation, *args):
        with self.lock:
            self._require_connection()
            _check_status(operation, self._invoke(operation, getattr(self._client, operation), *args))

    def read_trajectory(self):
        with self.lock:
            self._require_connection()
            operation = "rm_get_arm_current_trajectory"
            data = self._invoke(operation, self._client.rm_get_arm_current_trajectory)
            _check_status(operation, data["return_code"])
            return data["trajectory_type"]
