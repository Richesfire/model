"""Two original, through-composed end cues for FengDi. No sample or plug-in inputs.

Run with NumPy, SciPy, soundfile, pyloudnorm. Writes to the preview folder.
The instrumental models are intended as evocative timbres, not reconstructions.
"""
from pathlib import Path
import json
import math
import time
import numpy as np
from scipy import signal
import soundfile as sf
import pyloudnorm as pyln

ROOT = Path(__file__).resolve().parents[1] / "导出预览" / "母带"
SR = 48_000
PI = np.pi
TAU = 2.0 * PI


def at(sec):
    return int(round(sec * SR))


def grid(length):
    return np.arange(at(length), dtype=np.float64) / SR


def amp(db):
    return 10 ** (db / 20)


def db(x):
    return 20 * np.log10(max(abs(float(x)), 1e-12))


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def pitch(key):
    return 440 * 2 ** ((key - 69) / 12)


def curve(t, a, b):
    y = np.clip((t - a) / max(b - a, 1.e-5), 0, 1)
    return y*y*(3 - 2*y)


def tail(t, length):
    return 1.0 - curve(t, t[-1] - length, t[-1])


def band(x, lo=None, hi=None, order=2):
    if lo is not None and hi is not None:
        sos = signal.butter(order, (lo, hi), 'bandpass', fs=SR, output='sos')
    elif hi is not None:
        sos = signal.butter(order, hi, 'lowpass', fs=SR, output='sos')
    else:
        sos = signal.butter(order, lo, 'highpass', fs=SR, output='sos')
    return signal.sosfilt(sos, x, axis=0)


def body(x, modes, dry):
    """Parallel resonances of a soundbox excited by the bridge and finger."""
    out = dry*x
    for freq, quality, volume in modes:
        b, a = signal.iirpeak(freq, quality, fs=SR)
        out += volume * signal.lfilter(b, a, x)
    return out


def shifted(x, n):
    out = np.zeros_like(x)
    if n > 0:
        out[n:] = x[:-n]
    else:
        out[:] = x
    return out


def phase(freq):
    return TAU/SR * np.cumsum(freq)


class Band:
    """Direct sound and a separate stereo room feed. One instance per cue."""
    def __init__(self, seconds, seed):
        self.gen = np.random.default_rng(seed)
        self.direct = np.zeros((at(seconds),2))
        self.send = np.zeros_like(self.direct)

    def wind(self, t, hz):
        # Low-rate hand and breath fluctuations. The smoothstep interpolation
        # retains a continuous derivative through the control points.
        q = t * hz
        i = q.astype(np.int32)
        a = self.gen.standard_normal(i[-1]+2)
        u = q - i
        return a[i] + u*u*(3-2*u)*(a[i+1]-a[i])

    def noise(self, t, lo, hi):
        v = band(self.gen.standard_normal(t.size), lo, hi)
        return v/rms(v)

    def seat(self, start, signal_mono, level, pan=0, room=.34):
        """Amplitude panning, a small interaural delay and head shadow."""
        i = at(start)
        n = min(len(self.direct)-i, len(signal_mono))
        if n <= 0:
            return
        far = shifted(signal_mono, int(round(abs(pan)*SR*.00048)))
        depth = abs(pan)*.36
        far = (1-depth)*far + depth*band(far,hi=3300)
        pos = (pan+1)*PI/4
        spread = np.column_stack((far if pan>0 else signal_mono,
                                  far if pan<0 else signal_mono))
        sound = level * spread[:n] * np.array((math.cos(pos),math.sin(pos)))
        self.direct[i:i+n] += sound
        self.send[i:i+n] += room*sound

    def silk(self, when, key, level, length=3.8, pan=-.3, touch=.165,
             slide=(), stop=.55, harmonic=False, room=.38):
        """Silk string with separate polarizations, coupled bridge and tap.
        slide: (time, semitone offset) knots for left-hand bends and glissandi.
        """
        t = grid(length)
        g = self.gen
        f = pitch(key + g.normal(0,.012))
        bend = np.zeros_like(t)
        if slide:
            bend += slide[0][1]
            for (ta,fa),(tb,fb) in zip(slide,slide[1:]):
                bend += (fb-fa)*curve(t,ta,tb)
        wobble = .013*np.sin(TAU*5.28*t + .74*self.wind(t,2.1))*curve(t,.16,.72)
        tension = .034*np.exp(-t/.036) + .005*self.wind(t,3.6) + wobble
        a = phase(f*2**((tension+bend)/12))
        coeff = g.uniform(3.4e-6,1.52e-5)
        pos = touch + g.normal(0,.012)
        dec = g.uniform(1.11,1.51) * (153/f)**.24
        if harmonic:
            dec *= 1.29
        x = np.zeros_like(t)
        count = min(38,int(9800/f))
        for h in range(1,count+1):
            # A triangular initial displacement, velocity sensed at the bridge.
            pluck = np.sin(PI*h*pos) / np.sin(PI*pos)
            weight = pluck/(h**1.20)*np.exp(-h/(4.0 if harmonic else 24.0))
            if harmonic and h > 1:
                weight *= .28
            fr = np.sqrt(1 + coeff*h*h)
            ph = h*a*fr + g.normal(0,.065)
            # A fast transverse mode feeds the slowly dissipating one.
            tau = dec / (1+.115*(h-1)+.009*(h-1)**2)
            split = TAU*g.uniform(.18,.65)*h**.55
            v = .77*np.sin(ph)*np.exp(-t/tau)
            v += .24*np.sin(ph+split*t+.19)*np.exp(-.7*t/tau)
            x += weight*v
        x *= 1-np.exp(-t/(.005 if harmonic else .0028))
        # Nail-on-silk impulse and noisy finger movement while changing length.
        ex = self.noise(t,440,5700)*np.exp(-t/.010)*(.058 if harmonic else .122)
        ex += self.noise(t,124,620)*np.exp(-t/.017)*.094
        if slide:
            scrape = np.abs(np.gradient(bend))*SR
            ex += self.noise(t,1150,3900)*np.minimum(1,scrape/11)*.014
        x += ex*curve(t,0,.0024)
        # Higher bridge modes make the attack bloom briefly before the long string.
        x += band(x,lo=760)*(.86+.95*np.exp(-t/.094))
        x = body(x,[(105,3.8,.12),(185,4.5,.19),(315,5.5,.52),
                    (518,4.0,.38),(792,4.0,.38),(1430,3,.43),(2118,4,.20)],.63)
        self.seat(when, x*tail(t,stop), level, pan, room)

    def skin(self, when, base, strength, pan=0, length=3.2, edge=.16):
        """Coupled membrane and cavity modes. Padded beater, no kick sample."""
        t = grid(length)
        g = self.gen
        w = 1 + (.043+.023*strength)*np.exp(-t/.065)+.009*np.exp(-t/.18)
        p = phase(base*w*(1+.00055*self.wind(t,9)))
        x = np.zeros_like(t)
        for ratio, a, tau in [(1.,.87,.56),(1.15,.17,.32),(1.519,.37,.36),
             (1.59,.21,.26),(2.038,.28,.29),(2.165,.14,.32),(2.32,.2,.17),
             (2.67,.16,.23),(2.95,.14,.13),(3.17,.12,.15),(3.56,.082,.117),
             (4.17,.064,.084),(5.18,.044,.071),(6.61,.037,.044),(8.12,.021,.034)]:
            att = (1+edge*(ratio-1)*.7)*a*g.uniform(.85,1.09)
            x += att*np.sin(p*ratio + g.uniform(-.9,.9))*np.exp(-t/tau)
        x += .127*self.noise(t,155,965)*np.exp(-t/.058)
        x += .035*self.noise(t,670,4300)*np.exp(-t/.025)
        x *= (1-np.exp(-t/.0057))*tail(t,.36)
        self.seat(when, x, strength, pan, .48)

    def bronze(self, when, key, strength, pan):
        """A muted bronze plate, with beating pairs and short upper partials."""
        t = grid(4.2)
        x = np.zeros_like(t)
        for factor, level, tau in [(.501,.22,1.07),(1,.8,.96),(1.005,.27,1.07),
                 (1.48,.2,.59),(1.997,.26,.71),(2.501,.094,.4),(2.79,.063,.24),
                 (3.81,.085,.36),(4.22,.046,.25),(5.73,.028,.19),(7.16,.025,.16)]:
            a = TAU*pitch(key)*factor*t
            x += level*np.sin(a+self.gen.uniform(-1.1,1.1))*np.exp(-t/tau)
        x *= (1-np.exp(-t/.012))*tail(t,.5)
        self.seat(when, x, strength, pan, .79)

    def reed(self, when, notes, level, pan=.09, dark=False):
        """One breath, modelled as an airy bamboo flute or deeper vessel flute.
        (offset, key, pressure, time taken by the preceding finger change)
        The final tuple describes the released pitch and end of the breath.
        """
        t = grid(notes[-1][0])
        g = self.gen
        start, last = notes[0], notes[-1]
        pos = np.full_like(t,start[1]+(12 if dark else 0),dtype='float64')
        finger = np.ones_like(t)
        consonant = np.zeros_like(t)
        for before, now in zip(notes,notes[1:]):
            width = now[3]
            jump = now[1]-before[1]
            if abs(jump)>.83:
                # Most pitch changes close/open holes much faster than a string
                # slide. Interrupt the standing wave briefly on tongued notes.
                width = min(width*.44, .043 if dark else .032)
                hit = now[0]-.48*width
                finger *= 1.-g.uniform(.15,.45)*np.exp(-((t-hit)/.029)**2)
                consonant += np.exp(-((t-hit)/.032)**2)
                pos -= .071*np.exp(-((t-hit-.034)/.042)**2)
            pos += jump*curve(t,now[0]-width,now[0])
        pressure = np.interp(t,[e[0] for e in notes],[e[2] for e in notes])
        # Small changes in the direction of the embouchure near phrase edges.
        pressure *= 1+.036*self.wind(t,8.6) + .015*self.wind(t,23)
        rate = (4.35 if dark else 4.88) + .23*self.wind(t,1.8)
        vib = np.sin(phase(rate)+.83)
        pos += (.052 if dark else .068)*vib*curve(t,.16,.76)*pressure
        pos += .017*self.wind(t,4.8) + .0025*self.wind(t,56)
        pos -= (.27 if dark else .18)*np.exp(-t/.071)
        pos -= .09*(1.-pressure)
        # Tiny stochastic fluctuations in air velocity at the labium.
        air = self.noise(t,52,1820)
        ph = phase(pitch(pos)) + .011*air
        env = pressure*curve(t,.021,.124 if dark else .084)*tail(t,.28)*finger
        tone = np.sin(ph)
        mags = ([.161,.071,.034,.016,.008,.004] if dark else
                [.312,.214,.102,.046,.025,.017,.009,.005])
        for h,w in enumerate(mags,2):
            relative = g.uniform(.84,1.13) * (.38+.74*pressure)
            motion = g.uniform(-PI,PI) + .17*self.wind(t,2.9)
            tone += w*relative*np.sin(h*ph+motion)
        tone *= env*(1+.025*vib)
        # Wide filtered turbulence plus a narrow, weak resonant flute edge.
        head = self.noise(t,260 if dark else 410,1630 if dark else 2850)
        hiss = self.noise(t,1380 if dark else 2580,4750 if dark else 7160)
        head = body(head,[(670,3.4,.48),(1040,4,.55),(1720,3.2,.43)],.48)
        breath = (.060*head+.015*hiss)*(.27+.73*pressure)
        breath *= 1.0+.29*np.cos(ph)+.13*self.wind(t,19.)
        breath *= curve(t,0,.034)*tail(t,.17)
        breath *= 1+.97*np.exp(-t/.138)+.52*consonant
        self.seat(when,tone+breath,level*(.78 if dark else .88),pan,.49 if dark else .40)

    def bow(self, when, key, length, level, pan, rise=.46, release=.82,
            count=3, darkness=0., contour=.52):
        """Small bowed consort with independent strokes, finite contact width,
        pressure modulation, shared woody body range and individual resonances.
        """
        g = self.gen
        for j in range(count):
            lag = g.uniform(0,.067)
            t = grid(length-lag)
            k = key + (j-(count-1)/2)*.027+g.normal(0,.017)
            v = np.sin(phase(4.54+g.normal(0,.17)+.27*self.wind(t,2.7))+g.uniform(0,6))
            q = self.wind(t,1.8)
            pitch_curve = k + (.04+.013*q)*v + .026*self.wind(t,3)
            pitch_curve += .004*self.wind(t,35) - .065*np.exp(-t/.14)
            ph = phase(pitch(pitch_curve))
            hue = g.uniform(0,TAU)
            raw = np.zeros_like(t)
            position = g.uniform(.055,.108)
            nh = min(26,int(5590/pitch(key)))
            for h in range(1,nh+1):
                # Finite bow hair width and the nodal position soften partials.
                power = np.sinc(position*h*.6) * g.uniform(.87,1.12)
                power *= h**(-.995-darkness)*np.exp(-h*.027)
                raw += power*np.sin(h*(ph+hue)+.012*h*v)
            friction = self.noise(t,410,4600)*(.023+.028*np.exp(-t/.12))
            raw += friction*(1+.21*np.cos(ph))
            raw = body(raw,[(113,3.9,.25),(185,3.5,.22),(294,3.3,.53),
                           (439,3.6,.55),(707,2,.40),(1080,2.7,.31),
                           (1730,3,.21),(2710,2.8,.18)],.45)
            center = contour*length
            arc = .59+.40*np.exp(-((t-center)/(.37*length))**2)
            env = arc*(1+.04*q+.033*self.wind(t,6.25))
            env *= curve(t,0,rise*g.uniform(.8,1.15))*tail(t,release*g.uniform(.89,1.08))
            spread = pan+(j-(count-1)/2)*.128
            self.seat(when+lag,raw*env,.91*level/np.sqrt(count),spread,.50)

    def room(self):
        # Stereo room from independent early ray groups and a diffuse tail.
        # The same chamber is used for both cues, preserving acoustic distance.
        g = np.random.default_rng(1127209)
        t = grid(3.65)
        wet = np.zeros_like(self.direct)
        common = g.standard_normal(t.size)
        for ear in range(2):
            for src in range(2):
                cross = ear != src
                ir = np.zeros_like(t)
                for instant, gain in [(.017,.46),(.026,.32),(.032,-.32),(.045,.30),
                                   (.052,-.235),(.066,.232),(.073,.134),(.094,-.141)]:
                    ir[at(instant+g.uniform(-.002,.002)+cross*.0043)] += gain*g.uniform(.8,1.1)
                ir = band(ir,130,6100)
                n = g.standard_normal(t.size)*.85+common*.19
                fog = band(n,75,405)*np.exp(-t*6.91/2.72)
                fog += band(n,405,2100)*np.exp(-t*6.91/2.08)*.74
                fog += band(n,2100,8400)*np.exp(-t*6.91/1.36)*.44
                fog *= curve(t,.026,.09)
                fog /= np.sqrt(np.sum(fog**2))
                ir += fog*.41
                y = signal.fftconvolve(self.send[:,src],ir)[:len(wet)]
                wet[:,ear] += (.57 if cross else .94)*y
        return band(wet,lo=122)

    def render(self, name, loudness=-21):
        x = self.direct + self.room()
        x = band(x,lo=37,order=3)
        # Keep the drum and long-wavelength string bodies localized in mono.
        bass_side = band(.5*(x[:,0]-x[:,1]),hi=136,order=1)
        x[:,0] -= .86*bass_side
        x[:,1] += .86*bass_side
        x = band(x,hi=14500,order=2)
        # Slow, transparent crest rounding. No dynamics processing on individual
        # stereo channels. Tails fall into absolute silence at the file edge.
        x = np.tanh(.57*x)/.57
        t = np.arange(len(x))/SR
        x *= (curve(t,0,.008)*tail(t,.72))[:,None]
        meter = pyln.Meter(SR)
        x *= amp(loudness-meter.integrated_loudness(x))
        # Triangular dither when reducing to the game's 16-bit WAV format.
        error = self.gen.random(x.shape)-self.gen.random(x.shape)
        x += error/65536*(curve(t,0,.017)*tail(t,.35))[:,None]
        x = np.rint(x*32768)/32768
        assert np.max(np.abs(x)) < .795
        ROOT.mkdir(exist_ok=True, parents=True)
        dest = ROOT/(name+'.wav')
        sf.write(dest,x,SR,subtype='PCM_16')
        decoded, rate = sf.read(dest,always_2d=True)
        assert rate==SR and decoded.shape[1]==2 and np.array_equal(x,decoded)
        tp = np.max(np.abs(signal.resample_poly(decoded,4,1,axis=0,window=('kaiser',10.0))))
        assert db(tp) < -2 and np.max(np.abs(x[-48:]))==0
        bands = [(20,75),(75,150),(150,320),(320,625),(625,1500),(1500,3200),(3200,12000)]
        profile = signal.welch(np.mean(x,axis=1),fs=SR,nperseg=12288)
        hz,p = profile
        stats = dict(length_s=len(x)/rate,rate=rate,channels=x.shape[1],integrated_lufs=meter.integrated_loudness(decoded),
                     peak_dbfs=db(np.max(np.abs(x))),peak4x_dbtp=db(tp),
                     lr_correlation=np.corrcoef(x.T)[0,1],side_mid_db=db(rms(x[:,0]-x[:,1])/rms(x[:,0]+x[:,1])),
                     first_600ms_lufs=meter.integrated_loudness(decoded[:at(.6)]),
                     first_80ms_rms_db=db(rms(x[:at(.08)])),last_200ms_rms_db=db(rms(x[-at(.2):])),
                     centroid_hz=np.sum(p*hz)/sum(p),band_energy_percent=[round(float(100*p[(hz>=a)&(hz<b)].sum()/p.sum()),3) for a,b in bands],
                     halfsec_rms_dbfs=[round(float(db(rms(x[k:k+24000]))),1) for k in range(0,len(x),24000)])
        print(name, json.dumps(stats,ensure_ascii=False),flush=True)
        return stats


def victory():
    """收旗. Two breaths above a slow F–D–C–F movement.
    The first part opens outwards. After the last drum, the strings and flute
    each release in their own time before a final, quiet touch on the silk.
    """
    b = Band(15.45, 2090521)
    # The exposed C/G are common to the two battlefield cue pitch collections.
    b.skin(.026,66.0,.355,-.14)
    b.silk(.036,48,.329,3.70,pan=-.23,touch=.184)
    b.bronze(.094,67,.148,.41)
    b.silk(.173,55,.203,2.57,pan=.28,touch=.22)
    b.silk(.477,60,.183,2.39,pan=-.24,touch=.115)
    b.silk(.546,67,.090,2.24,pan=-.24,touch=.173)
    b.bow(.037,36,2.94,.124,-.09,rise=.251,release=.78,darkness=.16)
    b.bow(.12,43,1.75,.090,.27,rise=.31,release=.60,darkness=.07)
    # The light pickup widens into a long note, lifting over the first change.
    b.reed(.446,[
        (0,60,.65,0),(.36,60,.79,.1),(.64,65,.82,.088),
        (1.32,65,.89,.12),(1.64,67,.76,.055),(1.91,69,.95,.074),
        (2.57,69,1.03,.20),(3.04,69,.85,.14),(3.33,67,.78,.075),
        (3.78,67,.64,.15),(4.12,64.95,.76,.081),
        (4.61,65,.79,.18),(5.02,62,.69,.136),(5.81,61.94,.53,.28),
        (6.22,61.63,.2,.32)
    ],.172,pan=.107)
    b.skin(1.015,84.6,.136,.21,length=2.42,edge=.68)
    b.skin(1.856,66.4,.236,-.11,length=2.88)
    b.silk(1.073,41,.228,3.15,pan=-.26,touch=.23)
    b.silk(1.204,48,.155,2.93,pan=.21)
    b.silk(1.247,60,.096,2.42,pan=.21,touch=.132)
    b.silk(1.872,57,.201,2.86,pan=-.21,touch=.21,
           slide=[(.37,0),(.80,.14),(1.12,0)])
    b.bow(.924,41,3.10,.148,-.21,rise=.43,release=.8)
    b.bow(1.059,48,3.09,.097,.26,rise=.7,release=.93)
    b.bow(1.70,53,2.38,.074,.34,rise=.64,release=.86,count=2)
    b.silk(3.579,50,.233,3.42,pan=-.26,touch=.174)
    b.silk(3.853,57,.14,2.5,pan=.29,touch=.209)
    b.silk(3.91,62,.085,2.65,pan=.29,touch=.203)
    b.bow(3.25,38,3.99,.129,-.09,rise=.54,release=1.18,darkness=.138)
    b.bow(3.65,45,2.90,.087,.32,rise=.53,release=.91)
    b.silk(4.633,53,.193,2.8,pan=-.21,touch=.166,
           slide=[(.3,0),(.72,1.91),(.85,2.0)])
    b.silk(5.533,48,.228,2.86,pan=.25,touch=.227)
    b.silk(5.707,60,.112,2.36,pan=.27,touch=.16,harmonic=True)
    # A plucked reply overlaps the release of the first flute breath.
    b.silk(6.247,55,.197,2.74,pan=-.24,touch=.186)
    b.silk(6.711,57,.155,2.16,pan=-.24,touch=.15)
    b.silk(6.96,60,.205,2.76,pan=-.24,touch=.207,
           slide=[(.31,0),(.70,.10),(.95,-.03)])
    b.silk(7.355,69,.094,2.29,pan=.27,touch=.164)
    b.silk(7.562,67,.096,2.12,pan=.27,touch=.195)
    b.bow(5.844,36,3.88,.121,-.09,rise=.7,release=1.09,darkness=.193)
    b.bow(5.98,43,3.34,.097,.23,rise=.74,release=1.14)
    b.silk(7.76,55,.134,2.62,pan=.28,touch=.235,harmonic=True)
    b.reed(8.035,[
        (0,60,.68,0),(.44,60,.82,.21),(.68,62,.79,.061),
        (.83,64.88,.79,.08),(1.42,65,.87,.35),(2.37,65,.73,.21),
        (2.92,65,.58,.15),(3.55,64.94,.50,.22),(3.97,64.79,.19,.25)
    ],.146,pan=.083)
    b.silk(8.917,41,.239,4.75,pan=-.25,touch=.216)
    b.silk(9.084,48,.174,4.0,pan=.24,touch=.188)
    b.bow(8.397,41,4.31,.132,-.16,rise=.614,release=1.85,darkness=.18)
    b.bow(8.745,48,3.97,.084,.22,rise=.72,release=1.94,darkness=.12)
    b.silk(9.779,57,.111,3.39,pan=.22,touch=.209,harmonic=True)
    b.silk(10.71,53,.158,4.07,pan=-.24,touch=.165,
           slide=[(.55,0),(1.0,.12),(1.53,.015)])
    b.silk(11.287,65,.070,3.43,pan=.28,touch=.21,harmonic=True,room=.57)
    return b.render('victory')


def loss():
    """残照. C pentatonic minor. A falling breath carried by an open fifth,
    interrupted by a plucked sigh, and a hesitant return to an empty octave.
    """
    b = Band(16.35, 2091023)
    b.skin(.028,59.6,.251,-.10,length=3.71,edge=.07)
    b.silk(.049,43,.318,3.84,pan=-.29,touch=.212,
           slide=[(.285,0),(.63,-.20),(.988,-.1)])
    b.silk(.195,48,.165,4.20,pan=.19,touch=.255)
    b.silk(.258,55,.101,3.27,pan=.19,touch=.219)
    b.bow(.008,36,4.61,.144,-.108,rise=.224,release=1.44,darkness=.209)
    b.bow(.026,43,3.63,.104,.24,rise=.28,release=1.08,darkness=.165)
    b.reed(.20,[
        (0,60,.61,0),(.47,59.98,.84,.12),(.82,58.06,.73,.205),
        (1.68,58,.75,.31),(2.04,57.92,.63,.12),(2.32,55.05,.76,.148),
        (2.99,55,.84,.15),(3.48,55,.67,.12),(4.08,53,.63,.22),
        (4.76,52.97,.49,.18),(5.28,52.67,.21,.345)
    ],.190,pan=.119,dark=True)
    b.silk(1.478,51,.181,2.9,pan=-.27,touch=.224)
    b.silk(1.544,58,.097,2.23,pan=-.27,touch=.17)
    b.silk(2.529,46,.182,3.60,pan=.18,touch=.231)
    b.bow(2.81,39,3.60,.121,.15,rise=.85,release=1.34,darkness=.135)
    b.bow(3.67,34,3.50,.092,-.19,rise=.91,release=1.32,darkness=.214)
    b.silk(4.146,41,.231,3.94,pan=-.24,touch=.21)
    b.silk(4.319,48,.106,3.75,pan=.25,touch=.23,harmonic=True)
    b.silk(4.49,60,.082,2.81,pan=.25,touch=.177)
    b.silk(5.54,55,.176,2.89,pan=-.29,touch=.181,
           slide=[(.21,0),(.82,-2.02),(1.26,-2.04)],stop=.81)
    b.silk(6.697,51,.172,3.50,pan=-.29,touch=.24)
    b.silk(6.847,63,.061,2.61,pan=-.29,touch=.202,harmonic=True)
    b.bow(5.91,36,5.18,.13,-.134,rise=1.02,release=1.34,darkness=.22)
    b.bow(6.22,43,3.35,.085,.185,rise=.78,release=1.28,darkness=.157)
    b.reed(7.272,[
        (0,51,.58,0),(.49,51,.77,.18),(.94,53,.69,.13),
        (1.535,53,.60,.15),(1.88,50.98,.61,.16),(2.13,50.91,.62,.1),
        (2.66,48.03,.67,.26),(3.35,48,.58,.27),
        (4.23,47.92,.48,.41),(4.83,47.62,.15,.42)
    ],.168,pan=.08,dark=True)
    b.silk(7.52,48,.173,3.70,pan=.225,touch=.178)
    b.silk(8.938,46,.152,2.83,pan=-.24,touch=.22,stop=.95)
    b.silk(9.919,36,.219,5.27,pan=-.185,touch=.198)
    b.silk(10.069,55,.104,3.68,pan=-.185,touch=.207)
    b.silk(10.278,43,.132,4.04,pan=.22,touch=.217)
    b.bow(9.68,36,3.42,.073,-.11,rise=.894,release=1.96,darkness=.21,count=2)
    b.silk(11.717,48,.116,4.01,pan=-.22,touch=.237,harmonic=True,room=.56)
    return b.render('loss')


if __name__ == '__main__':
    started = time.time()
    stats = dict(victory=victory(),loss=loss())
    (ROOT/'cadences.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Render time %.2f s' % (time.time()-started))
