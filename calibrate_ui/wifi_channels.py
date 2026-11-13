#!/usr/bin/env python3
# Copyright 2026 boat1470
# Licensed under the Apache License, Version 2.0

"""Which 5 GHz channel the router should be on: the least crowded one.

    python3 calibrate_ui/wifi_channels.py                     the router's choices
    python3 calibrate_ui/wifi_channels.py --own bb_wifi_5G    leave our own network out
    python3 calibrate_ui/wifi_channels.py --channels 36 40 44 48 149

Scans with nmcli (NetworkManager - on the laptop, and on the Pi if it has it)
and scores each candidate channel by the signal of every other network on it,
0-100 as nmcli reports it, so a strong neighbour counts for more than a far one.

Two scores, because the router is set to 20/40 MHz:

    20 MHz   networks whose primary channel is this one
    40 MHz   networks anywhere in this channel's 40 MHz pair (36+40, 44+48,
             149+153, ...) - what a 40 MHz link on it actually shares

nmcli reports only a neighbour's primary channel, so one running 80 MHz wide
covers more than is counted here. Run it where the robot will be, at the
venue, and more than once - phones' hotspots come and go.
"""

import argparse
import subprocess


def pair(ch):
    """The 40 MHz pair a 5 GHz channel belongs to, as its lower channel."""
    if 36 <= ch <= 144:
        return ch - (ch - 36) % 8
    if 149 <= ch <= 177:
        return ch - (ch - 149) % 8
    return ch


def scan():
    out = subprocess.run(
        ['nmcli', '-t', '-f', 'SSID,CHAN,SIGNAL', 'dev', 'wifi', 'list', '--rescan', 'yes'],
        capture_output=True, text=True, check=True).stdout
    nets = []
    for line in out.splitlines():
        # Terse output escapes ':' inside the SSID, so split from the right.
        ssid, chan, signal = line.rsplit(':', 2)
        nets.append((ssid.replace('\\:', ':') or '(hidden)', int(chan), int(signal)))
    return nets


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--channels', type=int, nargs='+', default=[36, 40, 44, 48, 149],
                    help='the channels the router offers')
    ap.add_argument('--own', default='bb_wifi_5G', help='our SSID, left out of the count')
    args = ap.parse_args()

    nets = [n for n in scan() if n[1] >= 36 and n[0] != args.own]
    rows = []
    for ch in args.channels:
        same = [n for n in nets if n[1] == ch]
        near = [n for n in nets if pair(n[1]) == pair(ch)]
        rows.append((sum(n[2] for n in near), sum(n[2] for n in same), ch, near))

    print(f'{"ch":>4} {"40MHz":>6} {"20MHz":>6}  networks in its 40 MHz pair (signal)')
    for score40, score20, ch, near in sorted(rows):
        who = ', '.join(f'{s} ch{c} ({sig})' for s, c, sig in
                        sorted(near, key=lambda n: -n[2])) or '-'
        print(f'{ch:>4} {score40:>6} {score20:>6}  {who}')
    best = min(rows)
    print(f'\nleast crowded at 20/40 MHz: channel {best[2]}')


if __name__ == '__main__':
    main()
