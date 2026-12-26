"""把《锋镝》音效 WAV 母带转成游戏资源。依赖 numpy、soundfile 0.13 或更高版本。"""
from pathlib import Path
import argparse
import os
import tempfile
import numpy as np
import soundfile as sf
from recorded_motion import COUNTS

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "动作": ("motion", ["gear", "tack", "coin"], 4, ["ui_tick","ui_accept","ui_back","page"]),
    "战斗": ("combat", ["swing","heavy","thrust","impact","armor","parry","shield","bow",
                      "arrow","wood","draw","sheathe","fist"], 3, []),
    "环境": ("nature", [], 1, ["wind","forest","night","river","town"]),
}


def convert(src: Path, dest: Path, channels: int) -> float:
    pcm, rate = sf.read(src, dtype="float32", always_2d=True)
    if (rate != 48000 or pcm.shape[1] != channels or sf.info(src).subtype != "PCM_16"
            or len(pcm) < 1200 or not np.isfinite(pcm).all() or np.max(np.abs(pcm)) < 0.01):
        raise ValueError(f"母带格式或信号有误 {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    recorded = src.stem.rsplit("_", 1)[0] in COUNTS
    fd, temp = tempfile.mkstemp(prefix="fd-sfx-", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    try:
        with sf.SoundFile(temp, "w", samplerate=rate, channels=channels, format="OGG",
                          subtype="VORBIS", compression_level=.62 if recorded else .31) as out:
            for n in range(0, len(pcm), 8192):
                out.write(pcm[n:n+8192])
        decoded, hz = sf.read(temp, dtype="float32", always_2d=True)
        peak = float(np.max(np.abs(decoded)))
        if (hz != rate or decoded.shape != pcm.shape or not np.isfinite(decoded).all()
                or not .005 < peak < .99 or np.mean(np.square(decoded-pcm)) > np.mean(np.square(pcm))*.22):
            raise ValueError(f"回读校验失败 {src} {decoded.shape} {peak:.4f}")
        os.replace(temp, dest)
        return peak
    finally:
        Path(temp).unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT/"导出预览"/"游戏")
    args = cli.parse_args()
    for category, (folder, families, n, singles) in GROUPS.items():
        keys = [f"{key}_{i+1}" for key in families for i in range(n)] + singles
        if folder == "motion":
            keys.extend(f"{key}_{i+1}" for key, count in COUNTS.items() for i in range(count))
        channel_count = 2 if folder == "nature" else 1
        peaks = [convert(ROOT/"母带"/category/(key+".wav"), args.out/folder/(key+".ogg"),
                         channel_count) for key in keys]
        print(f"{category}  {len(keys)} 个  最高峰值 {20*np.log10(max(peaks)):.2f} dBFS")


if __name__ == "__main__":
    main()
