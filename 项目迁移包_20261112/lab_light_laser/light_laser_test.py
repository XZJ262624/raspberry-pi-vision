#!/usr/bin/env python3
"""KY-010 slot sensor controls a laser; simulated unless --hardware is given.

BCM22/header15: sensor S; sensor middle pin: 3.3V; sensor '-': GND.
BCM17/header11: existing active-high laser control.
Only clear-to-blocked transitions increment the count. Initial state is not a pass.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime
import signal
from threading import Event
from time import monotonic

from gpiozero import DigitalInputDevice, OutputDevice


class BarrierState:
    """Accept only levels observed continuously for the settling interval."""

    def __init__(self, blocked_level=1, settle=0.03):
        self.blocked_level = blocked_level
        self.settle = settle
        self.candidate = None
        self.since = 0.0
        self.blocked = None
        self.count = 0

    def update(self, raw, now):
        if raw != self.candidate:
            self.candidate = raw
            self.since = now
        if now - self.since < self.settle:
            return None
        blocked = raw == self.blocked_level
        if blocked == self.blocked:
            return None
        initial = self.blocked is None
        if self.blocked is False and blocked:
            self.count += 1
        self.blocked = blocked
        return initial, blocked, self.count


def run(sensor, laser, stop, blocked_level=1, simulate=False):
    state = BarrierState(blocked_level)
    started = monotonic()
    try:
        while not stop.is_set():
            now = monotonic()
            if simulate:
                # clear -> blocked (held) -> clear -> blocked -> clear
                elapsed = now - started
                if elapsed >= 5:
                    break
                blocked = 1 <= elapsed < 2 or 3 <= elapsed < 4
                raw = blocked_level if blocked else 1 - blocked_level
                (sensor.pin.drive_high if raw else sensor.pin.drive_low)()
            raw = int(sensor.pin.state)
            change = state.update(raw, now)
            if change is not None:
                initial, blocked, count = change
                if laser is not None:
                    laser.on() if blocked else laser.off()
                label = "初始状态" if initial else "检测到遮挡" if blocked else "遮挡解除"
                slot = "遮挡" if blocked else "无遮挡"
                output = "未连接输出（仅检测）" if laser is None else "ON" if blocked else "OFF"
                stamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{stamp}] {label} | 槽口={slot} | S={raw} | 激光={output} | 计数={count}", flush=True)
            stop.wait(0.005)
    finally:
        if laser is not None:
            laser.off()
    return state.count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-pin", type=int, default=22)
    parser.add_argument("--laser-pin", type=int, default=17)
    parser.add_argument("--blocked-level", type=int, choices=(0, 1), default=1,
                        help="raw GPIO level while blocked (default: 1)")
    parser.add_argument("--hardware", action="store_true",
                        help="use real GPIO; default is a five-second simulation")
    parser.add_argument("--sensor-only", action="store_true",
                        help="read sensor without opening the laser GPIO")
    args = parser.parse_args()
    pins = (args.sensor_pin,) if args.sensor_only else (args.sensor_pin, args.laser_pin)
    if len(set(pins)) != len(pins) or any(p < 2 or p > 27 for p in pins):
        parser.error("use distinct BCM GPIO pins between 2 and 27")

    stop = Event()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda *_: stop.set())
    with ExitStack() as stack:
        if args.hardware:
            from gpiozero.pins.lgpio import LGPIOFactory
            factory = LGPIOFactory(chip=0)
        else:
            from gpiozero.pins.mock import MockFactory
            factory = MockFactory()
        stack.callback(factory.close)
        sensor = stack.enter_context(DigitalInputDevice(
            args.sensor_pin, pull_up=True, pin_factory=factory))
        laser = None
        if not args.sensor_only:
            laser = stack.enter_context(OutputDevice(
                args.laser_pin, active_high=True, initial_value=False, pin_factory=factory))
            stack.callback(laser.off)
        mode = "实物模式" if args.hardware else "模拟模式（不访问真实 GPIO）"
        print(f"{mode}；传感器 BCM{args.sensor_pin}；遮挡电平={args.blocked_level}；稳定时间=30ms", flush=True)
        print("请先保持槽口无遮挡，再插入不透明卡片。持续遮挡不重复计数；Ctrl+C 退出。", flush=True)
        count = run(sensor, laser, stop, args.blocked_level, simulate=not args.hardware)
        print(f"实验结束，累计遮挡次数={count}；正在释放 GPIO。", flush=True)


if __name__ == "__main__":
    main()
