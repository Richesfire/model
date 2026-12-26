"""从本仓库的 CC0 实录中剪辑落脚、落蹄和跳落。来源与使用范围见 ../采样源/README.md。"""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256

import numpy as np
import soundfile as sf
from scipy import signal

SOURCE = Path(__file__).resolve().parents[1] / "采样源"
RATE = 48000
WALK = ("step_soil", "step_grass", "step_stone", "step_water")
RUN = ("run_soil", "run_grass", "run_stone")
HORSE = ("hoof_soil", "hoof_grass", "hoof_stone", "hoof_water", "trot_soil", "trot_stone")
COUNTS = {name: 8 for name in WALK + RUN + HORSE}
COUNTS["land"] = 4

# 在 48 kHz 时间轴上按毫秒定位。各行保留不同脚步的自然受力与擦地，
# 走路和跑动取自不同段。马蹄单拍和对角双蹄分别处理。
STEPS = {
    "step_soil": (501, 1623, 2589, 3797, 4804, 8163, 9318, 10520),
    "run_soil": (13676, 14104, 14958, 15375, 16256, 16615, 17020, 17442),
    "step_grass": (32, 1115, 4313, 8580, 9664, 12494, 15681, 18887),
    "run_grass": (22182, 22983, 23891, 25298, 27937, 29245, 29629, 30054),
    "step_stone": (1877, 2804, 3763, 5643, 7465, 9295, 10282, 12257),
    "run_stone": (40476, 41161, 41466, 41810, 42828, 43498, 45538, 45877),
    "step_water": (200, 2982, 5661, 8329, 10334, 11560, 17807, 19048),
    "land": (72635, 74165, 77124, 78687),
}
HARD = (1341, 1857, 2155, 3462, 4599, 4836, 5981, 7311)
SOFT = (1681, 2018, 2616, 2956, 3291, 3482, 4180, 4364)
GRASS = (417, 851, 1305, 1644, 2093, 2469, 2948, 3174)
WET = (6336, 6877, 7318, 8083, 8269, 9364, 10189, 11964)
PAIRS = (6608, 6894, 7213, 7495, 7829, 8125, 9079, 9703)


def verify_sources():
    for line in (SOURCE/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if sha256((SOURCE/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"实录源文件有变化 {name}")


@lru_cache(maxsize=10)
def recording(number):
    x, rate = sf.read(SOURCE/f"{number}.mp3", always_2d=True)
    x = x.mean(axis=1)
    if rate == 44100:
        x = signal.resample_poly(x, 160, 147)
    elif rate != RATE:
        raise ValueError(f"采样率异常 {number}")
    return x


def band(x, lo, hi):
    return signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=RATE, output="sos"), x)


def trim(x, start, tail):
    # 用短淡入抑制剪切声。尾部余量根据相邻脚步间距逐段确定。
    x[:48*start] *= np.sin(np.linspace(0, np.pi/2, 48*start))**2
    x[-48*tail:] *= np.cos(np.linspace(0, np.pi/2, 48*tail))**2
    return x


def unit(x):
    return x / np.sqrt(np.dot(x, x))


def cut(number, peak, pre, duration, tail, lo=63, hi=13300, attack=4):
    offset = 48*(peak-pre)
    x = recording(number)
    assert 0 <= offset and offset+48*duration <= len(x)
    # 先给滤波器留下前置运行时间，避免环境底噪在切点激发伪瞬态。
    begin = max(0, offset - 4800)
    y = band(x[begin:offset+48*duration], lo, hi)
    return unit(trim(y[offset-begin:], attack, tail))


def mix(main, accent, level, delay=0):
    shift = round(delay*48)
    n = max(len(main), shift + len(accent))
    y = np.pad(unit(main), (0, n-len(main)))
    y[shift:shift+len(accent)] += unit(accent) * 10**(level/20)
    return y


def grit(i, running):
    key = "run_soil" if running else "step_soil"
    pre = (24, 20, 32, 29, 24, 31, 32, 28) if running else (31, 42, 23, 118, 53, 30, 43, 38)
    x = cut(556002, STEPS[key][i], pre[i], 246 if running else 334, 80, 75, 11300)
    # 路面以压实土为主。减轻碎石高频，避免所有野外地面都像砾石滩。
    return .46*x + .54*signal.sosfilt(signal.butter(1, 1370, fs=RATE, output="sos"), x)


def grass(i, running):
    key = "run_grass" if running else "step_grass"
    pre = (29, 42, 24, 35, 29, 40, 25, 27) if running else (29, 39, 83, 37, 95, 37, 43, 35)
    return cut(556042, STEPS[key][i], pre[i], 298 if running else 385, 94, 74, 12500)


def stone(i, running):
    key = "run_stone" if running else "step_stone"
    return cut(558812, STEPS[key][i], 22 if i != 3 else 29, 242 if running else 307, 64)


def splash(i):
    return cut(861370, STEPS["step_water"][i], 30 if i in (1,4,5) else 22, 423, 136, 132, 11800)


def hard(i):
    return cut(813382, HARD[i], 14, 107, 43, 88, 10100, 2)


def soft(i):
    return cut(479691, SOFT[i], 21, 96 if i in (0,4,6,7) else 124, 49, 83, 8050, 5)


def turf(i):
    return cut(813383, GRASS[i], 21, 102 if i in (3,4) else 139, 48, 74, 11300)


def horse(key, i):
    if key == "hoof_stone":
        # 硬面实录保留蹄壳的短击声。马蹄受力的低中频取自另一组近地录音。
        return mix(hard(i), band(soft((i+3)%8), 80, 1060), -3.0, 1)
    if key == "hoof_soil":
        grains = trim(band(grit((i+3)%8, True)[:8640], 550, 8350), 2, 54)
        return mix(soft(i), grains, -10.5, 4)
    if key == "hoof_grass":
        x = mix(turf(i), soft((i+1)%8), -5.5, 0)
        leaves = trim(band(grass((i+5)%8, True)[:9840], 605, 9750), 2, 53)
        return mix(x, leaves, -10.5, 1)
    if key == "hoof_water":
        wet = cut(479684, WET[i], 24, 159, 72, 91, 7600, 7)
        x = mix(soft(i), wet, -3.0)
        return mix(x, splash((i+1)%8), -3.5, 2)
    if key == "trot_stone":
        paired = cut(479761, PAIRS[i], (36,31,35,29,34,41,47,41)[i], 145, 59, 95, 7900, 6)
        return mix(paired, hard((i+5)%8), -7.0, 4)
    if key == "trot_soil":
        pair = mix(soft(i), soft((i+3)%8), -3.0, (12, 19, 9, 20, 13, 8, 16, 11)[i])
        grains = trim(band(grit(i, True)[:9600], 480, 7500), 2, 53)
        return mix(pair, grains, -9.0, 7)
    raise KeyError(key)


def render(key, version):
    i = version-1
    assert 0 <= i < COUNTS[key]
    running = key.startswith("run_")
    if key in HORSE:
        x = horse(key, i)
    elif key == "land":
        # 有实际双脚落地的原始片段。低通只保留受力声，表面细节留给游戏按地面选取。
        x = cut(558812, STEPS[key][i], 22, 337, 105, 49, 2350)
    elif key.endswith("_stone"):
        x = stone(i, running)
    elif key.endswith("_soil"):
        x = mix(grit(i, running), band(stone((i+5)%8, running), 59, 430), -3.8, 2)
    elif key.endswith("_grass"):
        x = grass(i, running)
    elif key.endswith("_water"):
        x = mix(splash(i), band(stone(i, False), 72, 580), -6.5)
    else:
        raise KeyError(key)
    # 按一次完整接地的能量匹配，不把每一颗碎石的瞬时峰值拉到相同响度。
    target = -28.8 if key in HORSE else (-27.8 if running else -29.1)
    if key == "land":
        target = -26.4
    target += (0.0, -.65, .44, -.22, -.46, .19, .60, -.37)[i]
    x = trim(x.copy(), 1, 18)
    x = unit(x)*np.sqrt(RATE)*10**(target/20)
    # 仅软化过高的孤立波峰，轻声处保持线性。
    a = np.abs(x)
    mask = a > .47
    x[mask] = np.sign(x[mask])*(.47+.234*np.tanh((a[mask]-.47)/.234))
    # 消除非对称瞬态经限峰后的微小直流残量，起止仍为零。
    w = trim(np.ones_like(x), 5, 20)
    x -= w * (x.sum()/w.sum())
    return np.rint(x*32767).astype(np.int16)
