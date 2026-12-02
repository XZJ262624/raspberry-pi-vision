#!/usr/bin/env python3
"""Read a KY-040 encoder: direction, signed count, and press-to-reset.

BCM wiring: CLK=23 (header 16), DT=24 (header 18), SW=25 (header 22).
Power the module from 3.3 V (header 1), GND from header 6.
Counts complete quadrature cycles, not individual contact edges.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime
from queue import Empty, Queue
import signal
from threading import Event

from gpiozero import Button, RotaryEncoder


def open_inputs(stack, factory, args, events):
    # The quadrature state machine rejects incomplete/backtracking sequences.
    # Do not debounce CLK and DT independently: that can lose valid phase edges.
    encoder = stack.enter_context(RotaryEncoder(
        args.clk, args.dt, max_steps=0, bounce_time=None, pin_factory=factory))
    button = stack.enter_context(Button(
        args.sw, pull_up=True, bounce_time=0.05, pin_factory=factory))
    encoder.when_rotated_clockwise = lambda: events.put(1)
    encoder.when_rotated_counter_clockwise = lambda: events.put(-1)
    button.when_pressed = lambda: events.put(0)
    return encoder, button


def report_events(events, stop, reverse=False):
    count = 0
    print("初始计数 = 0；旋转显示方向，按下旋钮清零，Ctrl+C 退出。", flush=True)
    while not stop.is_set():
        try:
            delta = events.get(timeout=0.2)
        except Empty:
            continue
        if delta == 0:
            count = 0
            label = "按键清零 (RESET)"
        else:
            delta = -delta if reverse else delta
            count += delta
            label = "顺时针 (CW)  +1" if delta > 0 else "逆时针 (CCW) -1"
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {label} | 计数 = {count}", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clk", type=int, default=23, help="CLK BCM pin (default: 23)")
    parser.add_argument("--dt", type=int, default=24, help="DT BCM pin (default: 24)")
    parser.add_argument("--sw", type=int, default=25, help="SW BCM pin (default: 25)")
    parser.add_argument("--reverse", action="store_true", help="reverse direction and count sign")
    args = parser.parse_args()
    pins = (args.clk, args.dt, args.sw)
    if len(set(pins)) != 3 or any(pin < 2 or pin > 27 for pin in pins):
        parser.error("CLK, DT and SW must use three distinct BCM pins from 2 to 27")

    from gpiozero.pins.lgpio import LGPIOFactory
    stop = Event()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda *_: stop.set())
    events = Queue()
    factory = LGPIOFactory(chip=0)
    try:
        with ExitStack() as stack:
            open_inputs(stack, factory, args, events)
            print(f"编码器就绪：CLK=BCM{args.clk}, DT=BCM{args.dt}, SW=BCM{args.sw}", flush=True)
            report_events(events, stop, args.reverse)
    finally:
        factory.close()
        print("实验结束，GPIO 输入资源已释放。", flush=True)


if __name__ == "__main__":
    main()
