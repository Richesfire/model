"""从 model 的无损母带生成 Godot 用 Ogg。默认写入独立预览目录。"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import hashlib
import math
import os
import tempfile

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
# 固定 ID 对应 FengDi/game/scripts/audio/music_catalog.gd，曲名可独立于游戏文件名。
SOURCES = {
    "title": "01_主菜单/万里河山",
    "morning": "02_野外/山河初晴",
    "plain": "02_野外/长风过野",
    "forest": "02_野外/深林幽径",
    "river": "02_野外/渭水悠悠",
    "mountain": "02_野外/群山无尽",
    "road": "02_野外/古道行人",
    "dusk": "03_暮夜/关山暮色",
    "night": "03_暮夜/秦关孤影",
    "town": "06_城镇/坊巷晨烟",
    "march": "04_军旅/天下未定",
    "alert": "04_军旅/玄旗欲动",
    "skirmish": "04_军旅/短兵相接",
    "host": "04_军旅/千军破阵",
    "victory": "05_战后/收旗",
    "loss": "05_战后/残照",
    "lament": "05_战后/山河将暮",
}
LOOPS = {"title", "skirmish", "host"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def true_peak(data, rate):
    peak = 0.0
    for pos in range(0, len(data), rate * 5):
        # 带上下文分块，降低内存开销，忽略滤波器的人造边缘。
        a, b = max(0, pos-64), min(pos + 5*rate, len(data))
        part = resample_poly(data[a:b+64], 4, 1, axis=0)
        peak = max(peak, float(np.max(np.abs(part[4*(pos-a):4*(b-a)]))))
    return 20 * math.log10(max(peak, 1e-12))


def export(track, out):
    source = ROOT / "母带" / (SOURCES[track] + ".wav")
    data, rate = sf.read(source, dtype="float32", always_2d=True)
    if rate != 48000 or data.shape[1] != 2 or not np.isfinite(data).all():
        raise ValueError(f"母带须为完整的 48 kHz 立体声：{source}")
    dest = out / (track + ".ogg")
    gain = 0.0
    # 保留配器、时长和响度。只在编码后实测超峰时整体衰减，不做动态压缩。
    # 在成品目录本身建临时文件。Windows 移动文件会保留来源目录的访问权限。
    handle, name = tempfile.mkstemp(prefix=f".{track}-", suffix=".tmp", dir=out)
    os.close(handle)
    target = Path(name)
    try:
        for _ in range(3):
            pcm = data if gain == 0 else data * (10 ** (gain / 20))
            # 部分 Windows 版 libvorbis 对一次性写入整首长曲会耗尽线程栈。
            with sf.SoundFile(target, mode="w", samplerate=rate, channels=2, format="OGG",
                              subtype="VORBIS", compression_level=0.38) as audio:
                for start in range(0, len(pcm), 8192):
                    audio.write(pcm[start:start+8192])
            decoded, hz = sf.read(target, dtype="float32", always_2d=True)
            if hz != rate or data.shape != decoded.shape or not np.isfinite(decoded).all():
                raise ValueError(f"{track} 解码时长或声道错误")
            peak = true_peak(decoded, hz)
            if peak <= -1.5:
                break
            gain -= peak + 1.8
        else:
            raise ValueError(f"{track} 峰值超标")
        lufs = pyln.Meter(hz).integrated_loudness(decoded)
        if not -26.0 < lufs < -17.0:
            raise ValueError(f"{track} 响度异常 {lufs:.2f} LUFS")
        delta = float(np.max(np.abs(decoded[0] - decoded[-1])))
        if track in LOOPS and delta > 0.025:
            raise ValueError(f"{track} 请复核循环接点，跨界差 {delta:.5f}")
        os.replace(target, dest)
    finally:
        target.unlink(missing_ok=True)
    print(f"{track:10} {len(data)/rate:8.3f} s  {lufs:.2f} LUFS  {peak:.2f} dBTP  {dest.stat().st_size/1e6:.2f} MB", flush=True)
    return [track, source.relative_to(ROOT).as_posix(), dest.name, len(data), f"{len(data)/rate:.3f}",
            f"{gain:.2f}", f"{lufs:.2f}", f"{peak:.2f}", f"{delta:.6f}", digest(source)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "导出预览", help="Ogg 输出目录")
    parser.add_argument("--track", nargs="+", choices=list(SOURCES), help="只重做选定 ID")
    parser.add_argument("--report", type=Path, help="另存实测 CSV，不写入游戏资产目录")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [export(t, args.out) for t in (args.track or SOURCES)]
    if args.report:
        with args.report.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["ID", "无损源", "播放文件", "采样帧", "秒", "编码增益_dB", "播放版_LUFS",
                             "播放版_4倍过采样峰值_dBTP", "播放版_首尾差", "源文件_SHA256"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
