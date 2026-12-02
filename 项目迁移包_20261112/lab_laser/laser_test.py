#!/usr/bin/env python3
"""Laser driver test: simulated by default; BCM numbering, active-high control.

Use --hardware only after verifying the module and its driver circuit.
The GPIO is a control signal, not an unchecked laser power supply.
"""

import argparse
import math
import signal
import threading


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("interval must be finite and positive")
    return seconds


def blink(output, cycles, interval, stop):
    """Always request OFF before releasing the output."""
    try:
        for cycle in range(1, cycles + 1):
            if stop.is_set():
                break
            output.on()
            print(f"{cycle}/{cycles}: ON", flush=True)
            if stop.wait(interval):
                break
            output.off()
            print(f"{cycle}/{cycles}: OFF", flush=True)
            if stop.wait(interval):
                break
    finally:
        try:
            output.off()
        finally:
            output.close()
        print("Stopped; OFF requested and GPIO released.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", type=int, required=True,
                        choices=range(2, 28), help="BCM GPIO number (not header pin)")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--interval", type=positive_seconds, default=1.0,
                        help="seconds per ON or OFF phase (default: 1)")
    parser.add_argument("--hardware", action="store_true",
                        help="use real GPIO; default is simulation")
    args = parser.parse_args()
    if args.cycles <= 0:
        parser.error("--cycles must be positive")

    from gpiozero import OutputDevice
    if args.hardware:
        from gpiozero.pins.lgpio import LGPIOFactory
        factory = LGPIOFactory(chip=0)
    else:
        from gpiozero.pins.mock import MockFactory
        factory = MockFactory()

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGHUP, lambda *_: stop.set())
    mode = "HARDWARE" if args.hardware else "SIMULATION (no physical GPIO access)"
    print(f"{mode}; BCM {args.pin}; active HIGH", flush=True)
    try:
        output = OutputDevice(args.pin, active_high=True,
                              initial_value=False, pin_factory=factory)
        blink(output, args.cycles, args.interval, stop)
    finally:
        factory.close()


if __name__ == "__main__":
    main()
