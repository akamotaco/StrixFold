#!/usr/bin/env python3
"""strixfold_thermald.py — Hardware-gated dynamic TDP & IT8613E fan daemon for Beelink GTR9 Pro.

CRITICAL SAFETY POLICY:
  This daemon ONLY runs on verified Beelink GTR9 Pro (AZW / GTR Pro, AMD Strix Halo
  Fam26/Mod112, PCI Root 1022:1507, ITE IT8613E Super I/O). On ANY other hardware it
  refuses to start with a hard error (exit 1) and performs zero writes.

Modes (read safely via O_NOFOLLOW from /var/lib/strixfold-thermal/mode):
  off          : Stock quiet BIOS 120W Balanced + BIOS SmartGuardian auto fan (default)
  boost-140w   : Quiet 120W idle <-> dynamic 140W prefill boost + balanced active fan
  summer-120w  : Quiet 120W idle <-> 120W cool + aggressive summer active fan
  summer-140w  : Quiet 120W idle <-> dynamic 140W boost + aggressive summer active fan
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

VALID_MODES = ("off", "boost-140w", "summer-120w", "summer-140w")

DEFAULT_MODE_FILE = "/var/lib/strixfold-thermal/mode"
DEFAULT_STATUS_FILE = "/run/strixfold-thermal/status.json"
DEFAULT_RYZENADJ = "/usr/local/bin/ryzenadj"
FALLBACK_RYZENADJ = "/home/ubuntu/ai/thermal/RyzenAdj/build/ryzenadj"

# Piecewise linear (temp_c, pwm_0_255) fan curves
CURVE_BOOST = [
    (45.0, 130),
    (55.0, 145),
    (65.0, 175),
    (75.0, 205),
    (82.0, 235),
    (86.0, 250),
]

CURVE_SUMMER = [
    (40.0, 145),
    (50.0, 165),
    (60.0, 195),
    (68.0, 225),
    (75.0, 248),
    (80.0, 255),
]


def _read_text(path: str, default: str = "") -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return default


def _write_text(path: str, value: str, dry_run: bool) -> bool:
    if dry_run:
        return True
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(value)
        return True
    except OSError as exc:
        print(f"[THERMALD] WARN write failed {path}={value}: {exc}", file=sys.stderr, flush=True)
        return False


def verify_gtr9_pro_hw(
    dmi_dir: str = "/sys/class/dmi/id",
    cpuinfo_path: str = "/proc/cpuinfo",
    pci_root_dir: str = "/sys/bus/pci/devices/0000:00:00.0",
) -> Tuple[bool, str, str]:
    """Strictly verify Beelink GTR9 Pro (AZW / GTR Pro) + AMD Strix Halo."""
    vendor = _read_text(os.path.join(dmi_dir, "board_vendor"), "UNKNOWN")
    board = _read_text(os.path.join(dmi_dir, "board_name"), "UNKNOWN")
    bios = _read_text(os.path.join(dmi_dir, "bios_version"), "UNKNOWN")

    fam = 0
    model = 0
    cpuinfo = _read_text(cpuinfo_path)
    m_fam = re.search(r"^cpu family\s*:\s*(\d+)", cpuinfo, re.MULTILINE)
    m_mod = re.search(r"^model\s*:\s*(\d+)", cpuinfo, re.MULTILINE)
    if m_fam:
        fam = int(m_fam.group(1))
    if m_mod:
        model = int(m_mod.group(1))

    pci_ven = _read_text(os.path.join(pci_root_dir, "vendor")).lower()
    pci_dev = _read_text(os.path.join(pci_root_dir, "device")).lower()
    pci_ok = (pci_ven == "0x1022" and pci_dev == "0x1507")

    summary = (
        f"vendor='{vendor}' board='{board}' bios='{bios}' "
        f"cpu=Fam{fam}/Mod{model} pci={pci_ven or '?'}:{pci_dev or '?'}"
    )

    if vendor != "AZW" or board != "GTR Pro":
        return (
            False,
            f"REFUSED: Beelink GTR9 Pro (AZW / GTR Pro) 전용입니다 — 감지됨: {summary}",
            bios,
        )
    if fam != 26 or model != 112 or not pci_ok:
        return (
            False,
            f"REFUSED: AMD Strix Halo (Fam26/Mod112, PCI 1022:1507) 불일치 — 감지됨: {summary}",
            bios,
        )
    return True, summary, bios


def find_it8613_hwmon(require_writable: bool = True) -> Optional[str]:
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        if _read_text(os.path.join(d, "name")) != "it8613":
            continue
        needed = ["fan2_input", "pwm2", "pwm3", "pwm2_enable", "pwm3_enable"]
        if not all(os.path.exists(os.path.join(d, f)) for f in needed):
            continue
        if require_writable:
            if not all(os.access(os.path.join(d, f), os.W_OK) for f in needed[1:]):
                continue
        freq = _read_text(os.path.join(d, "pwm2_freq"), "0")
        if freq != "23437":
            print(
                f"[THERMALD] WARN: it8613 at {d} has pwm2_freq={freq} (expected 23437)",
                file=sys.stderr,
                flush=True,
            )
        return d
    return None


def find_k10temp_path() -> Optional[str]:
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        if _read_text(os.path.join(d, "name")) == "k10temp":
            p = os.path.join(d, "temp1_input")
            if os.path.exists(p):
                return p
    return None


def find_amdgpu_hwmon() -> Optional[str]:
    for d in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*")):
        if os.path.exists(os.path.join(d, "power1_average")):
            return d
    return None


def interp_curve(temp_c: float, curve: List[Tuple[float, int]]) -> int:
    if temp_c <= curve[0][0]:
        return curve[0][1]
    for i in range(1, len(curve)):
        t0, p0 = curve[i - 1]
        t1, p1 = curve[i]
        if temp_c <= t1:
            frac = (temp_c - t0) / max(t1 - t0, 1e-6)
            return int(round(p0 + frac * (p1 - p0)))
    return curve[-1][1]


def read_mode_safe(mode_file: str) -> str:
    """Safely read mode enum using O_NOFOLLOW; any unknown value falls back to 'off'."""
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(mode_file, flags)
        try:
            raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip().lower()
        finally:
            os.close(fd)
    except OSError:
        return "off"
    return raw if raw in VALID_MODES else "off"


@dataclass
class Telemetry:
    gpu_busy: int = 0
    power_w: float = 0.0
    gpu_temp_c: float = 0.0
    cpu_temp_c: float = 0.0
    temp_c: float = 0.0
    sclk: str = "?"
    fan_rpm: int = -1


class ThermalDaemon:
    def __init__(
        self,
        mode_file: str,
        status_file: str,
        ryzenadj: str,
        bios: str,
        dry_run: bool = False,
        poll_sec: float = 0.5,
    ) -> None:
        self.mode_file = mode_file
        self.status_file = status_file
        self.ryzenadj = ryzenadj
        self.bios = bios
        self.dry_run = dry_run
        self.poll_sec = poll_sec

        self.it8613 = find_it8613_hwmon(require_writable=not dry_run)
        self.auto_start_pwm = 70
        if self.it8613:
            raw_start = _read_text(os.path.join(self.it8613, "pwm2_auto_start"), "70")
            try:
                val = int(raw_start)
                if 50 <= val <= 120:
                    self.auto_start_pwm = val
            except ValueError:
                pass

        self.amdgpu_hwmon = find_amdgpu_hwmon()
        self.k10temp_path = find_k10temp_path()
        self.gpu_busy_path = "/sys/class/drm/card0/device/gpu_busy_percent"
        self.sclk_path = "/sys/class/drm/card0/device/pp_dpm_sclk"

        # Controller state
        self.mode = "off"
        self.state = "OFF"  # OFF | IDLE | ACTIVE | COOLDOWN
        self.applied_tdp_w: Optional[int] = None
        self.applied_tctl_c: Optional[int] = None
        self.last_tdp_ts: float = 0.0
        self.fan_manual: bool = False
        self.current_pwm: int = self.auto_start_pwm
        self.thermal_throttled_boost: bool = False

        self.active_streak_s: float = 0.0
        self.idle_streak_s: float = 0.0
        self.last_status_ts: float = 0.0
        self.running: bool = True

    def read_telemetry(self) -> Telemetry:
        tel = Telemetry()
        try:
            tel.gpu_busy = int(_read_text(self.gpu_busy_path, "0") or "0")
        except ValueError:
            tel.gpu_busy = 0
        if self.amdgpu_hwmon:
            try:
                tel.power_w = int(_read_text(os.path.join(self.amdgpu_hwmon, "power1_average"), "0") or "0") / 1e6
            except ValueError:
                pass
            try:
                tel.gpu_temp_c = int(_read_text(os.path.join(self.amdgpu_hwmon, "temp1_input"), "0") or "0") / 1000.0
            except ValueError:
                pass
        if self.k10temp_path:
            try:
                tel.cpu_temp_c = int(_read_text(self.k10temp_path, "0") or "0") / 1000.0
            except ValueError:
                pass
        tel.temp_c = max(tel.gpu_temp_c, tel.cpu_temp_c)

        sclk_txt = _read_text(self.sclk_path)
        for line in sclk_txt.splitlines():
            if "*" in line:
                tel.sclk = line.strip()
                break

        if self.it8613:
            try:
                tel.fan_rpm = int(_read_text(os.path.join(self.it8613, "fan2_input"), "-1") or "-1")
            except ValueError:
                tel.fan_rpm = -1
        return tel

    def set_tdp(self, watts: int, tctl_c: int, force: bool = False) -> None:
        now = time.monotonic()
        if (
            not force
            and self.applied_tdp_w == watts
            and self.applied_tctl_c == tctl_c
            and (watts <= 120 or (now - self.last_tdp_ts) < 30.0)
        ):
            return
        mw = watts * 1000
        cmd = [
            self.ryzenadj,
            f"--stapm-limit={mw}",
            f"--fast-limit={mw}",
            f"--slow-limit={mw}",
            f"--tctl-temp={tctl_c}",
        ]
        if self.dry_run:
            print(f"[DRY-RUN] {' '.join(cmd)}", flush=True)
        else:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=5)
            if res.returncode != 0:
                print(
                    f"[THERMALD] WARN ryzenadj ({watts}W/{tctl_c}C) rc={res.returncode}: {res.stderr.strip()}",
                    file=sys.stderr,
                    flush=True,
                )
        self.applied_tdp_w = watts
        self.applied_tctl_c = tctl_c
        self.last_tdp_ts = now

    def set_fan_manual(self, target_pwm: int) -> None:
        if not self.it8613:
            return
        target_pwm = max(self.auto_start_pwm, min(255, int(target_pwm)))
        if not self.fan_manual:
            stepped = target_pwm
        else:
            diff = target_pwm - self.current_pwm
            if abs(diff) < 5 and target_pwm not in (self.auto_start_pwm, 255):
                return
            if diff > 0:
                stepped = min(target_pwm, self.current_pwm + 30)
            else:
                stepped = max(target_pwm, self.current_pwm - 10)

        if self.dry_run:
            print(f"[DRY-RUN] it8613 manual pwm2/pwm3={stepped}", flush=True)
        else:
            _write_text(os.path.join(self.it8613, "pwm2_enable"), "1", False)
            _write_text(os.path.join(self.it8613, "pwm3_enable"), "1", False)
            _write_text(os.path.join(self.it8613, "pwm2"), str(stepped), False)
            _write_text(os.path.join(self.it8613, "pwm3"), str(stepped), False)
        self.fan_manual = True
        self.current_pwm = stepped

    def restore_fan_auto(self, force: bool = False) -> None:
        """Mandatory IT8613E restore sequence: enable=1 -> pwm=auto_start -> enable=2."""
        if not self.it8613:
            self.fan_manual = False
            return
        if not force and not self.fan_manual:
            return
        sp = str(self.auto_start_pwm)
        if self.dry_run:
            print(f"[DRY-RUN] it8613 restore BIOS auto (en=1 -> pwm={sp} -> en=2)", flush=True)
        else:
            _write_text(os.path.join(self.it8613, "pwm2_enable"), "1", False)
            _write_text(os.path.join(self.it8613, "pwm3_enable"), "1", False)
            _write_text(os.path.join(self.it8613, "pwm2"), sp, False)
            _write_text(os.path.join(self.it8613, "pwm3"), sp, False)
            _write_text(os.path.join(self.it8613, "pwm2_enable"), "2", False)
            _write_text(os.path.join(self.it8613, "pwm3_enable"), "2", False)
        self.fan_manual = False
        self.current_pwm = self.auto_start_pwm

    def restore_safe_defaults(self) -> None:
        self.set_tdp(120, 90, force=True)
        self.restore_fan_auto(force=True)
        self.state = "OFF"
        self.thermal_throttled_boost = False

    def step(self, mode: str, tel: Telemetry, dt: float) -> None:
        prev_mode = self.mode
        prev_state = self.state
        self._step_core(mode, tel, dt)
        if prev_mode != self.mode or prev_state != self.state:
            print(
                f"[THERMALD] mode={self.mode} {prev_state}->{self.state} "
                f"tdp={self.applied_tdp_w}W fan={'MAN:'+str(self.current_pwm) if self.fan_manual else 'AUTO'} "
                f"pwr={tel.power_w:.1f}W busy={tel.gpu_busy}% T={tel.temp_c:.1f}C rpm={tel.fan_rpm}",
                flush=True,
            )

    def _step_core(self, mode: str, tel: Telemetry, dt: float) -> None:
        prev_mode = self.mode
        self.mode = mode

        if mode == "off":
            self.active_streak_s = 0.0
            self.idle_streak_s = 0.0
            self.thermal_throttled_boost = False
            if prev_mode != "off" or self.applied_tdp_w != 120 or self.fan_manual:
                self.set_tdp(120, 90, force=(prev_mode != "off"))
                self.restore_fan_auto(force=(prev_mode != "off"))
            self.state = "OFF"
            return

        is_summer = mode in ("summer-120w", "summer-140w")
        allow_boost = mode in ("boost-140w", "summer-140w")
        curve = CURVE_SUMMER if is_summer else CURVE_BOOST

        busy_thr = 25 if is_summer else 35
        pwr_thr = 35.0 if is_summer else 45.0
        temp_trigger = 58.0 if is_summer else 72.0
        cool_temp = 50.0 if is_summer else 56.0
        boost_stop_temp = 82.0 if is_summer else 84.0
        boost_resume_temp = 74.0 if is_summer else 76.0

        load_active = (tel.gpu_busy >= busy_thr) or (tel.power_w >= pwr_thr)
        heavy_for_boost = (tel.gpu_busy >= 35) or (tel.power_w >= 45.0)
        heat_active = tel.temp_c >= temp_trigger
        is_idle_now = (tel.gpu_busy < 15) and (tel.power_w < 30.0)

        if load_active or heat_active:
            self.active_streak_s += dt
            self.idle_streak_s = 0.0
        elif is_idle_now:
            self.idle_streak_s += dt
            self.active_streak_s = 0.0

        # Thermal safety hysteresis for 140W boost
        if tel.temp_c >= boost_stop_temp:
            self.thermal_throttled_boost = True
        elif tel.temp_c <= boost_resume_temp:
            self.thermal_throttled_boost = False

        if self.state in ("OFF", "IDLE"):
            if self.active_streak_s >= 1.0 or tel.temp_c >= (temp_trigger + 4.0):
                self.state = "ACTIVE"
            else:
                self.state = "IDLE"
                self.set_tdp(120, 90)
                self.restore_fan_auto()
                return

        if self.state == "ACTIVE":
            if is_idle_now and self.idle_streak_s >= 3.0:
                self.state = "COOLDOWN"
            else:
                if allow_boost and heavy_for_boost and not self.thermal_throttled_boost:
                    self.set_tdp(140, 86 if is_summer else 88)
                else:
                    self.set_tdp(120, 86 if is_summer else 90)
                self.set_fan_manual(interp_curve(tel.temp_c, curve))
                return

        if self.state == "COOLDOWN":
            # Immediately drop TDP to 120W during cooldown
            self.set_tdp(120, 90)
            if (load_active or heat_active) and self.active_streak_s >= 1.0:
                self.state = "ACTIVE"
                self.set_fan_manual(interp_curve(tel.temp_c, curve))
                return
            cooled = (self.idle_streak_s >= 10.0 and tel.temp_c <= cool_temp) or (
                self.idle_streak_s >= 30.0 and tel.temp_c <= (cool_temp + 6.0)
            )
            if cooled:
                self.restore_fan_auto()
                self.state = "IDLE"
            else:
                self.set_fan_manual(min(self.current_pwm, interp_curve(tel.temp_c, curve)))

    def write_status(self, tel: Telemetry, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self.last_status_ts) < 1.0:
            return
        self.last_status_ts = now
        payload = {
            "host": os.uname().nodename,
            "bios": self.bios,
            "mode": self.mode,
            "state": self.state,
            "tdp_w": self.applied_tdp_w if self.applied_tdp_w is not None else 120,
            "tctl_c": self.applied_tctl_c if self.applied_tctl_c is not None else 90,
            "fan_mode": "MANUAL" if self.fan_manual else "BIOS_AUTO",
            "fan_pwm": self.current_pwm,
            "fan_rpm": tel.fan_rpm,
            "power_w": round(tel.power_w, 1),
            "gpu_busy": tel.gpu_busy,
            "temp_c": round(tel.temp_c, 1),
            "gpu_temp_c": round(tel.gpu_temp_c, 1),
            "cpu_temp_c": round(tel.cpu_temp_c, 1),
            "sclk": tel.sclk,
            "it8613_ok": bool(self.it8613),
            "thermal_throttled": self.thermal_throttled_boost,
            "updated_at": round(time.time(), 1),
        }
        if self.dry_run:
            return
        try:
            sdir = os.path.dirname(self.status_file)
            os.makedirs(sdir, exist_ok=True)
            tmp = f"{self.status_file}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
                f.write("\n")
            os.chmod(tmp, 0o644)
            os.replace(tmp, self.status_file)
        except OSError:
            pass

    def run(self) -> int:
        def _stop(signum: int, _frame: object) -> None:
            print(f"[THERMALD] Signal {signum} received; restoring safe defaults...", flush=True)
            self.running = False

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

        print(
            f"[THERMALD] Started (bios={self.bios}, it8613={self.it8613 or 'NONE'}, "
            f"auto_start={self.auto_start_pwm}, mode_file={self.mode_file}, dry_run={self.dry_run})",
            flush=True,
        )
        try:
            # Ensure clean initial baseline on startup
            self.set_tdp(120, 90, force=True)
            self.restore_fan_auto(force=True)
            prev_ts = time.monotonic()
            while self.running:
                now = time.monotonic()
                dt = max(0.1, min(2.0, now - prev_ts))
                prev_ts = now
                mode = read_mode_safe(self.mode_file)
                tel = self.read_telemetry()
                prev_state = self.state
                prev_mode = self.mode
                self.step(mode, tel, dt)
                self.write_status(tel, force=(prev_state != self.state or prev_mode != self.mode))
                time.sleep(self.poll_sec)
        finally:
            self.restore_safe_defaults()
            self.write_status(self.read_telemetry(), force=True)
            print("[THERMALD] Exited cleanly (120W + BIOS auto fan restored).", flush=True)
        return 0


def run_self_test() -> int:
    """Offline unit test for hardware guard rejection, curve math, and state transitions."""
    # 1. Spoofed non-GTR9 Pro board MUST be refused
    with tempfile.TemporaryDirectory() as td:
        dmi = os.path.join(td, "dmi")
        pci = os.path.join(td, "pci")
        os.makedirs(dmi)
        os.makedirs(pci)
        open(os.path.join(dmi, "board_vendor"), "w").write("Framework\n")
        open(os.path.join(dmi, "board_name"), "w").write("Desktop Strix Halo\n")
        open(os.path.join(dmi, "bios_version"), "w").write("03.05\n")
        open(os.path.join(td, "cpuinfo"), "w").write("cpu family\t: 26\nmodel\t\t: 112\n")
        open(os.path.join(pci, "vendor"), "w").write("0x1022\n")
        open(os.path.join(pci, "device"), "w").write("0x1507\n")
        ok, msg, _ = verify_gtr9_pro_hw(dmi, os.path.join(td, "cpuinfo"), pci)
        assert not ok and "REFUSED" in msg, f"Expected non-GTR9 refusal, got: {ok} {msg}"

        # 2. Valid GTR9 Pro passes
        open(os.path.join(dmi, "board_vendor"), "w").write("AZW\n")
        open(os.path.join(dmi, "board_name"), "w").write("GTR Pro\n")
        ok2, msg2, _ = verify_gtr9_pro_hw(dmi, os.path.join(td, "cpuinfo"), pci)
        assert ok2, f"Expected GTR9 pass, got: {msg2}"

        # 3. Wrong CPU model refused even on AZW/GTR Pro
        open(os.path.join(td, "cpuinfo"), "w").write("cpu family\t: 25\nmodel\t\t: 116\n")
        ok3, _, _ = verify_gtr9_pro_hw(dmi, os.path.join(td, "cpuinfo"), pci)
        assert not ok3, "Expected wrong CPU model refusal"

    # 4. State machine transitions (dry-run, zero HW writes)
    d = ThermalDaemon("/nonexistent", "/nonexistent", "/bin/true", "TEST", dry_run=True)
    d.it8613 = "/mock/it8613"
    # Idle stays 120W AUTO
    d.step("boost-140w", Telemetry(gpu_busy=2, power_w=10.0, temp_c=35.0), 0.5)
    assert d.state == "IDLE" and d.applied_tdp_w == 120 and not d.fan_manual
    # Sustained prefill triggers 140W + manual fan after 1.0s
    d.step("boost-140w", Telemetry(gpu_busy=99, power_w=118.0, temp_c=68.0), 0.5)
    d.step("boost-140w", Telemetry(gpu_busy=99, power_w=120.0, temp_c=70.0), 0.5)
    assert d.state == "ACTIVE" and d.applied_tdp_w == 140 and d.fan_manual and d.current_pwm >= 175
    # Overtemp backstop >= 84C drops TDP to 120W while keeping high fan
    d.step("boost-140w", Telemetry(gpu_busy=99, power_w=138.0, temp_c=85.0), 0.5)
    assert d.applied_tdp_w == 120 and d.fan_manual and d.current_pwm >= 200
    # Idle cooldown drops to 120W then restores BIOS AUTO
    for _ in range(8):
        d.step("boost-140w", Telemetry(gpu_busy=0, power_w=11.0, temp_c=52.0), 0.5)
    assert d.state == "COOLDOWN" and d.applied_tdp_w == 120
    for _ in range(16):
        d.step("boost-140w", Telemetry(gpu_busy=0, power_w=10.0, temp_c=50.0), 0.5)
    assert d.state == "IDLE" and not d.fan_manual and d.current_pwm == d.auto_start_pwm
    # Summer-120w never exceeds 120W even under 99% load
    d.step("summer-120w", Telemetry(gpu_busy=99, power_w=118.0, temp_c=68.0), 0.5)
    d.step("summer-120w", Telemetry(gpu_busy=99, power_w=118.0, temp_c=68.0), 0.5)
    assert d.state == "ACTIVE" and d.applied_tdp_w == 120 and d.fan_manual and d.current_pwm >= 220
    # Switching to 'off' immediately restores 120W + BIOS auto
    d.step("off", Telemetry(gpu_busy=99, power_w=118.0, temp_c=68.0), 0.5)
    assert d.state == "OFF" and d.applied_tdp_w == 120 and not d.fan_manual

    print("[SELF-TEST] PASS: hardware guard rejection + state machine + thermal backstop + IT8613 restore verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Beelink GTR9 Pro dynamic TDP & IT8613E fan daemon")
    ap.add_argument("--mode-file", default=DEFAULT_MODE_FILE)
    ap.add_argument("--status-file", default=DEFAULT_STATUS_FILE)
    ap.add_argument("--ryzenadj", default=DEFAULT_RYZENADJ if os.path.exists(DEFAULT_RYZENADJ) else FALLBACK_RYZENADJ)
    ap.add_argument("--dry-run", action="store_true", help="Read sensors and log actions without writing TDP/PWM")
    ap.add_argument("--once", action="store_true", help="Verify hardware, print current telemetry once, and exit")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests (zero hardware writes)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    ok, detail, bios = verify_gtr9_pro_hw()
    if not ok:
        print(f"[HW-GUARD] {detail}", file=sys.stderr, flush=True)
        return 1
    print(f"[HW-GUARD] PASS: {detail}", flush=True)

    if not args.dry_run and not args.once:
        if os.geteuid() != 0:
            print("[THERMALD] ERROR: must run as root (systemd service).", file=sys.stderr, flush=True)
            return 1
        if not os.path.exists(args.ryzenadj):
            print(f"[THERMALD] ERROR: ryzenadj binary not found: {args.ryzenadj}", file=sys.stderr, flush=True)
            return 1

    daemon = ThermalDaemon(
        mode_file=args.mode_file,
        status_file=args.status_file,
        ryzenadj=args.ryzenadj,
        bios=bios,
        dry_run=args.dry_run or args.once,
    )
    if args.once:
        tel = daemon.read_telemetry()
        mode = read_mode_safe(args.mode_file)
        print(json.dumps({
            "mode": mode,
            "bios": bios,
            "it8613": daemon.it8613,
            "auto_start_pwm": daemon.auto_start_pwm,
            "power_w": round(tel.power_w, 1),
            "gpu_busy": tel.gpu_busy,
            "temp_c": round(tel.temp_c, 1),
            "sclk": tel.sclk,
            "fan_rpm": tel.fan_rpm,
        }, indent=2))
        return 0

    return daemon.run()


if __name__ == "__main__":
    sys.exit(main())
