"""《锋镝》动作、交互拟音。脚步和马蹄剪自随仓实录，其他交互声采用合成拟音。

Python 3.12 + numpy + scipy + soundfile
    python forge_motion.py --out ./试听
    python forge_motion.py --out ./试听 --check-only

所有时间均用秒。每个文件对应一次接地事件，小跑使用对角双蹄事件。步频交给动画处理。
"""
from __future__ import annotations

import argparse
from hashlib import blake2b
from pathlib import Path

HERE = Path(__file__).resolve().parent
import numpy as np
from scipy import signal
import soundfile as sf
import recorded_motion

SR = 48_000
TAU = 2.0 * np.pi
COUNTS = {**recorded_motion.COUNTS, "gear":4, "tack":4, "coin":4}
SINGLE = ("ui_tick", "ui_accept", "ui_back", "page")
NAMES = [f"{g}_{i}" for g,n in COUNTS.items() for i in range(1, n+1)] + list(SINGLE)


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


def rms(x):
    return np.sqrt(np.mean(x*x) + 1e-24)


def seconds(t):
    return int(round(SR*t))


def times(length):
    return np.arange(max(1, seconds(length))) / SR


def band(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, hi], btype="bandpass", fs=SR, output="sos"), x)


class Foley:
    def __init__(self, label, length):
        seed = int.from_bytes(blake2b(("FD-motion-9:" + label).encode(), digest_size=8).digest(), "little")
        self.rng = np.random.default_rng(seed)
        self.u = self.rng.uniform
        self.x = np.zeros(seconds(length), dtype=float)
        self.banks = {}
        self.scale = self.u(.91, 1.09)

    def put(self, when, v):
        start = seconds(when)
        a, b = max(0, start), min(len(self.x), start+len(v))
        if b > a:
            self.x[a:b] += v[a-start:b-start]

    def noise(self, n, lo, hi):
        # 各频带共用本文件的长噪声材料，每次颗粒随机取一个起点，避免从滤波器零态突起。
        key = (lo, hi)
        if key not in self.banks:
            white = self.rng.normal(size=max(seconds(1.23), n + SR//2))
            z = band(white, lo, hi)[SR//16:]
            self.banks[key] = z/rms(z)
        block = self.banks[key]
        i = self.rng.integers(len(block)-n)
        return block[i:i+n]

    def pressure(self, t, rate, depth):
        # 滑动速度略有变化，材料断续受压。
        k = max(4, int(t[-1]*rate)+2)
        return np.interp(t, np.linspace(0, t[-1], k), self.u(1-depth, 1+depth, k))

    def puff(self, at, lo, hi, amp, attack, decay, rough=.23, rate=130, limit=None):
        """带限随机冲击，attack 为起音时间常数，decay 为释放时间常数。"""
        if at >= len(self.x)/SR:
            return
        t = times(min(limit or (5.8*decay + attack), len(self.x)/SR-at))
        env = -np.expm1(-t/max(attack, .00005)) * np.exp(-t/decay)
        env /= max(1e-9, np.max(env))
        if rough:
            env *= self.pressure(t, rate, rough)
        f = min(len(env), seconds(min(.004, decay*.5)))
        if f > 0:
            env[-f:] *= np.linspace(1, 0, f)
        self.put(at, self.noise(len(t), lo, hi) * (amp*env))

    def rub(self, at, length, levels, amp, rate=92, depth=.57):
        """鞋面、叶片或布料的持续滑擦。各频带共用手势，细节独立。"""
        t = times(length)
        a, b = self.u(.65, 1.7), self.u(.9, 2.2)
        x = np.linspace(0., 1., len(t))
        env = x**a * (1-x)**b
        env *= amp/max(1e-9, env.max())
        env *= self.pressure(t, rate, depth)
        s = np.zeros_like(env)
        for lo, hi, w in levels:
            s += self.noise(len(t), lo, hi)*w*self.pressure(t, rate*1.25, .33)
        self.put(at, env*s)

    def modes(self, at, spec, amp, shift=1., damping=1., spread=.045, attack=.00032):
        # 非整数模态、不同材料损耗和随机相位。仅用于短暂的物体自身振动。
        for freq, weight, tau in spec:
            freq *= shift * self.u(1-spread, 1+spread)
            tau *= damping * self.u(.83, 1.18)
            t = times(min(tau*7, .45))
            env = -np.expm1(-t/attack) * np.exp(-t/tau)
            wave = np.sin(TAU*freq*t+self.u(-1., 1.))
            self.put(at + self.u(0, .00024), amp*weight*env*wave)

    def grains(self, at, length, count, bands, level, tau_span, shape=(1.15, 1.62), double=.08):
        """非均匀分布的碎土、草茎、皮革和纸面细响，低层的细粒多于大粒。"""
        for _ in range(count):
            f = self.rng.beta(*shape)
            start = at + f*length
            lo, hi = bands[self.rng.integers(len(bands))]
            gain = level * self.u(.3, 1.12)**2 * (.58+.42*np.sin(f*np.pi))
            tau = self.u(*tau_span)
            self.puff(start, lo, hi, gain, min(.00065, tau*.22), tau, rough=.18)
            if self.u() < double:
                self.puff(start+self.u(.0007,.0032), lo, hi, gain*self.u(.28,.61),
                          .00016, .55*tau, rough=.1)

    def body(self, at, amp, spread=1.):
        # 足跟隔着鞋底压地。宽频段冲击提供重量，短而不齐的三种腔体响应只作衬托。
        self.puff(at, 76, 255, .55*amp, .0022*spread, .025*spread, .24)
        self.puff(at+.001, 165, 545, .58*amp, .0013*spread, .018*spread)
        self.puff(at+.004, 47, 138, .37*amp, .0034*spread, .025*spread, .18)
        self.modes(at, [(112,.36,.012),(176,.35,.009),(303,.22,.0065)],
                   amp, self.scale, spread, spread=.15, attack=.0013)

    def cloth(self, at, length, gain):
        self.rub(at,length,[(110,420,.41),(325,940,.59),(800,2110,.42),
                 (1750,4770,.27),(3970,9200,.14)], gain, 77, .45)
        self.grains(at+.007,length*.86,24,[(300,880),(970,2570),(1480,4070)],
                    gain*.35,(.001,.0058),(1.7,1.6))

    def leather(self, at, length, gain):
        u = self.u
        self.rub(at,length,[(95,355,.62),(329,855,.62),(730,1890,.36),
                 (1570,3200,.18)],gain*.69,105,.48)
        # 缰绳、皮带由受力向滑动过渡，速度不均的摩擦微脉冲激励宽而短的皮革共振。
        t = 0.0
        base = u(.004,.0092)
        while t < length:
            v = t/length
            w = np.sin(np.pi*v)**.55
            level = w*gain*u(.32,.95)
            self.puff(at+t, 160, 749, level*.61, .00043, u(.0012,.004))
            self.puff(at+t, 540, 1610, level*.46, .00021, u(.0012,.0034))
            self.modes(at+t, [(373,.46,.0028),(628,.38,.0022),(1457,.22,.0017)],
                       level, self.scale*(1+.13*v), spread=.12)
            t += base * u(.46,1.55) * (1.3-.64*w)

    def buckle(self, at, amp, size=1.):
        self.puff(at, 650, 2920, .48*amp,.00021,.004)
        self.puff(at, 3200, 9660, .34*amp,.00012,.0034)
        self.modes(at, [(1120,.61,.0093), (1688,.42,.0168),(2491,.36,.021),
                        (3270,.53,.0108),(4810,.32,.0153),(7480,.19,.0068)],
                   amp, size*self.scale, self.u(.7,1.21), spread=.054, attack=.00013)

    def gear(self, tack):
        u = self.u
        if tack:
            self.cloth(0,.201,.173)
            self.leather(.004,u(.149,.232),.37)
            self.body(u(.017,.046),.6,.96)
            self.buckle(u(.052,.077),.8,.87)
            b = u(.176,.238)
            self.leather(b,u(.145,.238),.45)
            self.cloth(b+.036,.223,.155)
            self.puff(b+.03,140,648,.51,.0022,.017)
            self.modes(b+.029,[(188,.52,.014),(329,.48,.009),(704,.28,.007)],.73,self.scale)
            for off, gain in ((.008,.32),(.042,.55),(.069,.33),(.151,.24)):
                self.buckle(b+off+u(-.006,.007),gain,u(.79,1.17))
        else:
            self.cloth(0,u(.085,.146),.227)
            self.leather(.013,u(.067,.113),.169)
            b = u(.045,.086)
            self.cloth(b+.014,u(.110,.177),.17)
            self.puff(b,250,1080,.205,.0014,.014)
            self.buckle(b,.53,u(.89,1.02))
            for _ in range(int(self.rng.integers(2,5))):
                self.buckle(b+u(.008,.098),u(.126,.243),u(.84,1.18))
            self.grains(.017,.14,19,[(510,1730),(890,2910),(1800,6220)],.105,(.0006,.003))

    def coin(self, version):
        u = self.u
        # 铜钱撞在木案上。同一枚钱的回弹沿用相同模态，位置和力度独立衰减。
        timeset = [0.003, u(.031,.071), u(.094,.147)]
        if version in (2,3):
            timeset.append(u(.145,.20))
        self.rub(.001,.126,[(210,1040,.59),(700,2650,.39),(2200,7510,.21)],.133)
        for j,pos in enumerate(timeset):
            size = u(.92,1.065)
            level = u(.76,1.)*(1-.082*j)
            for n in range(1+int(self.rng.integers(1,4))):
                self.puff(pos, 230, 1010,.66*level,.00026,.008)
                self.puff(pos, 1950, 8210,.43*level,.0001,.0032)
                self.modes(pos, [(493,.57,.010),(857,.27,.007)],.72*level,self.scale)
                self.modes(pos, [(1580,.34,.026),(2328,.54,.047),(3660,.44,.030),
                           (4922,.32,.027),(6753,.19,.016),(9210,.12,.006)],
                           level*.83,size,u(.69,1.03),.009,attack=.00009)
                pos += (u(.014,.036) if not n else u(.004,.015))
                level *= u(.25,.55)
        self.grains(.015,.17,18,[(1890,6320),(3710,9550)],.127,(.00027,.0017))

    def wood(self, at, shift, gain, damping):
        self.puff(at, 350, 1340,.45*gain,.00043,.0067)
        self.puff(at+.00038, 1240, 4600,.21*gain,.00047,.0048)
        self.puff(at, 223, 680,.31*gain,.00061,.0082)
        self.modes(at, [(415,.47,.012),(726,.68,.014),(1193,.47,.0095),
                   (1965,.28,.0065),(2912,.13,.0057)],gain,shift,damping,spread=.021,attack=.00048)

    def ui(self, name):
        if name == "ui_tick":
            self.wood(.001,1.18,.84,.60)
        elif name == "ui_accept":
            self.wood(.001,.95,.66,.75)
            self.wood(.039,1.23,.94,1.14)
            self.puff(.045,1340,5300,.072,.002,.012)
        elif name == "ui_back":
            self.wood(.001,.84,.95,.91)
            self.wood(.028,.72,.38,.67)
            self.rub(.004,.071,[(420,1730,.78),(1120,3510,.23)],.082)
        else:
            self.rub(.001,.14,[(240,1170,.51),(1000,3700,.64),(2600,9500,.28)],.29)
            # 纸帛抬起、卷过、再铺回。起伏来自每次折面和空气共同受力。
            self.grains(.004,.141,44,[(870,2550),(1900,5200),(4200,10090)],.24,(.00041,.0028))
            self.rub(.050,.240,[(121,548,.66),(430,1620,.59),(1040,4300,.32),
                     (3550,8900,.2)],.39,59,.42)
            for pos, weight in ((.076,.69),(.145,.58),(.232,.82),(.254,.31)):
                self.puff(pos, 175, 742,.51*weight,.0021,.018)
                self.puff(pos, 533, 2310,.42*weight,.0011,.013)
                self.puff(pos, 1800, 6920,.26*weight,.00042,.0081)
                self.grains(pos,.045,17,[(1480,4010),(3400,10700)],.16*weight,(.00053,.0024))
            self.rub(.206,.173,[(310,1110,.6),(860,3190,.53),(2600,7300,.24)],.18,83)

    def finish(self, label, version):
        # 几处短延迟早反射，留出游戏现场的混响空间。不使用长的房间尾音。
        x = self.x.copy()
        hard = label == "coin"
        damped = band(x, 171, 6800 if hard else 4100)
        for i, delay in enumerate((.0049,.0091,.0142,.0237,.0317,.0416)):
            k = seconds(delay*self.u(.86,1.12))
            g = (.135 if hard else .075)*(1-.13*i)
            x[k:] += damped[:-k]*g*(1 if i%2==0 else -1)
        if label not in SINGLE:
            # 短扩散声场模拟近地散射。稀落的第一簇反射后才逐渐扩散。
            t = times(.128 if hard else .093)
            ir = self.rng.normal(size=len(t)) * np.exp(-t/(.021 if hard else .017))
            ir *= np.clip((t-.006)/.017,0.,1.)
            ir *= (.153 if hard else .088) / np.linalg.norm(ir)
            x += signal.fftconvolve(damped,ir)[:len(x)]
        if label in ("gear","tack","page"):
            lo = signal.sosfilt(signal.butter(1, 1850, fs=SR, output="sos"), x)
            tilt = .33 if label in ("gear","tack") else .42
            x = (1-tilt)*x + tilt*lo
        cutoff = 100 if label.startswith("ui_") else 51
        x = band(x, cutoff, 13100 if hard else 11900, order=3)
        x -= x.mean()
        # 轻度短峰软化，固定 16 bit 量化前保留余量。不同变体有小幅力度差别。
        x /= max(1e-9,np.max(np.abs(x)))
        x = np.tanh(x*(.70 if label not in ("coin","gear") else .87))
        x[:16] *= np.sin(np.linspace(0,np.pi/2,16))**2
        tail = seconds(min(.022,len(x)/SR*.13))
        x[-tail:] *= np.cos(np.linspace(0,np.pi/2,tail))**2
        target = (-3.51,-4.24,-4.68,-3.78)[version-1] if version else -4.05
        x *= 10**(target/20)/np.max(np.abs(x))
        return np.round(x*32767).astype(np.int16)


def render(name):
    label, version = (name,0) if name in SINGLE else (name.rsplit("_",1)[0],int(name[-1]))
    if label in recorded_motion.COUNTS:
        return recorded_motion.render(label, version)
    lengths = {"gear":.298, "tack":.561, "coin":.446, "ui_tick":.079, "ui_accept":.169,
               "ui_back":.126, "page":.413}
    s = Foley(name, lengths[label])
    if label in ("gear","tack"):
        s.gear(label=="tack")
    elif label=="coin":
        s.coin(version)
    else:
        s.ui(label)
    return s.finish(label,version)


def verify(folder):
    unique = set()
    print("name               sec   peak  active50   4xpeak  onset_ms   >5kHz%")
    for name in NAMES:
        path = folder/(name+".wav")
        info = sf.info(path)
        assert (info.format,info.subtype,info.channels,info.samplerate)==("WAV","PCM_16",1,SR), path
        x, sr = sf.read(path,dtype="float64")
        key = blake2b(x.tobytes(),digest_size=16).digest()
        assert key not in unique, path
        unique.add(key)
        peak = db(np.max(np.abs(x)))
        tp = db(np.max(np.abs(signal.resample_poly(x,4,1))))
        onset = np.flatnonzero(np.abs(x)>.008)[0]*1000/sr
        power = np.cumsum(np.r_[0.,x*x])
        w = seconds(.05)
        active = db(np.sqrt(np.max(power[w:]-power[:-w])/w))
        spectrum = np.abs(np.fft.rfft(x))**2
        treble = 100*np.sum(spectrum[int(5000*len(x)/sr):])/np.sum(spectrum)
        assert -14.0 < peak < -2.90 and tp < -.5 and onset < 28, path
        assert abs(x[0])+abs(x[-1]) < 1e-4 and abs(x.mean())<.001, path
        print(f"{name:17} {len(x)/SR:.3f}  {peak:5.2f}   {active:6.2f}   {tp:6.2f}    {onset:5.1f}    {treble:6.2f}")
    print(f"OK: {len(unique)} distinct 48 kHz PCM16 mono sounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"导出预览")
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    recorded_motion.verify_sources()
    if not options.check_only:
        options.out.mkdir(parents=True,exist_ok=True)
        for name in NAMES:
            sf.write(options.out/(name+".wav"),render(name),SR,subtype="PCM_16",format="WAV")
    verify(options.out)


if __name__ == "__main__":
    main()
