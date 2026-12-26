"""FengDi ambient beds. All five scenes are synthesised from seeded noise,
acoustic modes and individual gestures. No waveforms, network or samples needed.

Python 3.10+, NumPy, SciPy, soundfile, pyloudnorm.
python forge_nature.py --out path/to/your/folder
Without --out, files go into 导出预览 beside this script.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

FS = 48000
TAU = 2 * np.pi
ROOT = Path(__file__).resolve().parent


def ticks(s):
    return int(round(float(s)*FS))


def clock(s):
    return np.arange(ticks(s))/FS


def db(a):
    return 20 * np.log10(max(1.e-13, float(a)))


def rms(v):
    return np.sqrt(np.mean(v*v))


def smooth(x):
    u = np.clip(x,0,1)
    return u*u*(3.0-2.0*u)


def softgate(t, rise, fall):
    return smooth(t/rise)*smooth((t[-1]-t)/fall)


def phasor(freq):
    return np.cumsum(freq)*(TAU/FS)


@lru_cache(maxsize=512)
def coefficients(lo,hi,order):
    if hi==0:
        return signal.butter(order,lo,btype='highpass',fs=FS,output='sos')
    if lo==0:
        return signal.butter(order,hi,btype='lowpass',fs=FS,output='sos')
    return signal.butter(order,(lo,hi),btype='bandpass',fs=FS,output='sos')


def eq(v,lo=0,hi=0,order=2):
    return signal.sosfilt(coefficients(lo,hi,order),v)


def circular_filter(x,lo,hi,order=2):
    # The input is a ring. Warm the IIR with its own preceding samples.
    guard = min(FS,len(x))
    return eq(np.concatenate((x[-guard:],x)),lo,hi,order)[guard:]


def add_ring(dest, start, event):
    i = start % len(dest)
    span = min(len(dest)-i,len(event))
    dest[i:i+span] += event[:span]
    if span < len(event):
        dest[:len(event)-span] += event[span:]


def convolve_ring(x,ir):
    y = signal.oaconvolve(x,ir)
    n = len(x)
    y[:len(y)-n] += y[n:]
    return y[:n]


class World:
    def __init__(self,seconds,seed):
        self.duration = seconds
        self.n = ticks(seconds)
        self.gen = np.random.default_rng(seed)
        self.mix = np.zeros((2,self.n))
        self.room = np.zeros_like(self.mix)
        self.u = self.gen.uniform
        self.np = self.gen.normal
        self.ix = self.gen.integers

    def flow(self,hz):
        # A circular random control sequence, not an LFO or an extracted loop.
        n = max(3,round(self.duration*hz))
        controls = np.clip(self.np(0,1,n),-1.85,1.85)
        controls -= controls.mean()
        controls /= max(controls.std(),.56)
        knots = np.arange(n*32+1)/32
        lower = knots.astype(int)
        fine = controls[lower%n] + smooth(knots-lower)*(
            controls[(lower+1)%n]-controls[lower%n])
        return np.interp(np.arange(self.n),knots*(self.n/n),fine)

    def texture(self,t,rate):
        n = max(2,int(t[-1]*rate)+2)
        return np.interp(t,np.linspace(0,t[-1],n),self.np(0,1,n))

    def noise(self,t,lo,hi):
        n = eq(self.gen.standard_normal(len(t)),lo,hi)
        return n/max(rms(n),1e-8)

    def bed(self,lo,hi,gain,width=.42,pan=0.):
        n = self.n
        left = circular_filter(self.gen.standard_normal(n),lo,hi)
        side = circular_filter(self.gen.standard_normal(n),lo,hi)
        left *= gain/rms(left)
        side *= width*gain/rms(side)
        self.mix[0] += (left+side)*np.sqrt(1.-pan)
        self.mix[1] += (left-side)*np.sqrt(1.+pan)

    def event(self,when,v,gain,pan=0.,send=.33):
        # Directional sound crosses the head with both time and level changes.
        pan = np.clip(pan,-.97,.97)
        d = ticks(.0006 * abs(pan))
        pos = ticks(when)
        for ear in range(2):
            far = (ear==0 and pan>0) or (ear==1 and pan<0)
            if far:
                shade = abs(pan)*.54
                voice = (1-shade)*v + shade*eq(v,hi=4400)
            else:
                voice = v
            voice = voice*(gain*np.sqrt(1.0+(2*ear-1)*pan))
            add_ring(self.mix[ear],pos+(d if far else 0),voice)
            if send:
                add_ring(self.room[ear],pos,voice*send)

    def distances(self,early,decay,top,density=1.):
        # Sparse reflected impulses from trees, banks or walls; the diffuse
        # part loses its shorter wavelengths first. Convolve around the seam.
        t = clock(decay*1.31)
        for ear in range(2):
            for src in range(2):
                ir = np.zeros_like(t)
                for j in range(int(28*density)):
                    delay = self.u(early, min(.48*decay,early*5.8))
                    strength = self.u(.091,.32)*np.exp(-2.1*delay/decay)
                    ir[ticks(delay)] += (-1 if self.u()<.5 else 1)*strength
                ir = eq(ir,110,top)
                late = self.np(0,1,len(t))*smooth((t-early*1.4)/(.12*decay))
                late *= np.exp(-t*6.91/decay)
                late = eq(late,145,top*.62)
                late *= .29 / max(np.sqrt(np.sum(late**2)),1e-8)
                ir += late
                self.mix[ear] += convolve_ring(self.room[src],ir)*(.68 if src!=ear else 1)
        self.room.fill(0)

    def air(self,amount,open_air=1):
        # Several advecting air masses reach the high branches and ground
        # at different instants. Low frequencies remain centred and broad.
        far = self.flow(.105)
        gust = self.flow(.29)
        wake = self.flow(.66)
        lean = .20*np.tanh(.8*self.flow(.19)+.42*gust)
        wind = np.clip(.93+.199*far+.143*gust+.044*wake,.36,1.77)
        u = amount
        self.bed(41,96,.095*u*(.9+.20*far),.115)
        self.bed(76,167,.174*u*wind,.27,lean*.45)
        self.bed(150,315,.158*u*np.roll(wind,ticks(.31)),.365,lean)
        self.bed(269,531,.102*u*(.87+.165*far+.111*wake),.485,-lean*.62)
        self.bed(438,947,.076*u*wind,.51,lean)
        bright = np.clip(.84+.14*far+.191*gust+.057*self.flow(1.18),.32,1.68)
        self.bed(907,1780,.051*u*open_air*bright,.62,-lean)
        self.bed(1640,3370,.037*u*open_air*bright,.70,lean)
        self.bed(3140,6080,.020*u*open_air*bright,.74,-lean*.37)
        self.bed(5570,10600,.009*u*open_air*bright,.72)

    def gust(self,when,length,gain,pan,bright=False):
        t = clock(length)
        mid = length*self.u(.26,.70)
        attack = max(.07,mid*self.u(.51,1.06))
        envelope = smooth(t/attack)*smooth((length-t)/(length-mid))
        envelope *= np.maximum(.1,1+self.texture(t,3.8)*.131+self.texture(t,12.4)*.043)
        x = self.noise(t,620,1580)*.50 + self.noise(t,1050,3710)*.26
        if bright:
            x += self.noise(t,2230,6650)*.53+self.noise(t,6520,11520)*.19
        else:
            x += self.noise(t,155,432)*.72+self.noise(t,490,820)*.23
        self.event(when,x*envelope*softgate(t,.09,.14),gain,pan,.105)

    def leaf(self,when,pan,level,grain=1):
        # Short irregular crinkles, with a first impact and secondary folds.
        dur = self.u(.031,.17)*grain
        t = clock(dur)
        a = self.noise(t,1480,4720)*.53+self.noise(t,3720,10400)*.83
        env = (1-np.exp(-t/.0017))*np.exp(-t/(dur*self.u(.18,.47)))
        env *= np.clip(1+.39*self.texture(t,82),.05,2.16)
        if self.u()<.58:
            pos = self.u(.18,.57)*dur
            env += .41*np.exp(-((t-pos)/(.074*dur))**2)
        self.event(when, a*env*softgate(t,.00069,dur*.22),level,pan,.15)

    def leaves(self,when,duration,pan,level,count):
        self.gust(when,duration,level*.46,pan,True)
        for _ in range(count):
            u = self.gen.beta(1.7,2.2)
            level_i = self.u(.22,1.06)*level*(.52+np.sin(np.pi*u)*.45)
            self.leaf(when+duration*u,self.np(pan,.114),level_i,self.u(.72,1.22))

    def save(self,name,out):
        # All synthesis, filtering, reflections and envelope controls wrap.
        # No fade to silence and no duplication of samples at either boundary.
        x = np.column_stack([circular_filter(ch,32,14400,3) for ch in self.mix])
        m = pyln.Meter(FS)
        x *= 10**((-23-m.integrated_loudness(x))/20)
        # A soft shoulder only on the loudest incidental transients.
        knee = .425
        hot = np.abs(x)>knee
        x[hot] = np.sign(x[hot])*(knee+.231*np.tanh((np.abs(x[hot])-knee)/.231))
        x *= 10**((-23-m.integrated_loudness(x))/20)
        dither = self.gen.random(x.shape)-self.gen.random(x.shape)
        x = np.rint(x*32768+dither*.82)/32768
        dest = out / (name+'.wav')
        sf.write(dest,x,FS,subtype='PCM_16')
        y,rate = sf.read(dest,always_2d=True)
        assert rate==FS and y.shape[1]==2 and np.array_equal(x,y)
        meter = m.integrated_loudness(y)
        # Check intersample peaks including one full join of the ring.
        pk = 0.
        for ch in y.T:
            ring = np.r_[ch[-160:],ch,ch[:160]]
            peak = np.max(np.abs(signal.resample_poly(ring,4,1,window=('kaiser',10.))))
            pk = max(pk,peak)
        step = np.abs(y[0]-y[-1])
        typical = np.sqrt(np.mean(np.diff(y,axis=0)**2,axis=0))
        simultaneous = np.abs(np.diff(y,axis=0))
        percentile = np.mean(simultaneous<=step,axis=0)
        assert db(pk)<-2 and abs(meter+23)<.04
        assert np.max(step/typical)<5
        energy = [db(rms(y[k:k+FS])) for k in range(0,len(y)-FS+1,FS)]
        metrics = dict(seconds=len(y)/FS,hz=rate,channels=2,bits=16,
            LUFS=round(float(meter),3),true_peak_4x_dBTP=round(db(pk),3),
            correlation=round(float(np.corrcoef(y.T)[0,1]),4),
            first_second_LUFS=round(float(m.integrated_loudness(y[:FS,:])),3),
            join_delta_dbfs=[round(db(v),2) for v in step],
            join_delta_rms_units=np.round(step/typical,3).tolist(),
            join_percentiles=np.round(100*percentile,2).tolist(),
            second_rms_range_dBFS=np.round([min(energy),max(energy)],2).tolist(),
            peak_shoulder_percent=round(float(100*hot.mean()),5))
        print(name,json.dumps(metrics),flush=True)
        return metrics


def wind():
    w = World(44.37,1347027)
    w.air(1.07,1.17)
    for t,n,g,p in [(-2.21,5.1,.093,.51),(3.56,3.2,.081,-.40),
                    (6.73,7.44,.108,-.24),(9.30,5.33,.092,.58),
                    (16.8,3.70,.080,.31),(20.3,6.58,.113,-.60),
                    (24.6,4.19,.087,.06),(29.39,7.9,.085,.50),
                    (34.67,4.2,.110,-.59),(38.9,3.43,.072,.28)]:
        w.gust(t,n,g,p)
    for start,dur,pan,gain in [(.89,1.65,-.74,.019),(7.41,2.90,.54,.032),
            (12.56,1.86,-.57,.026),(21.36,3.96,.66,.029),
            (23.09,3.71,-.44,.022),(30.76,3.28,-.29,.027),(40.01,1.87,.65,.020)]:
        w.leaves(start,dur,pan,gain,int(20*dur))
    # Wind grazing soft edges creates a broad, slowly bending pressure band.
    # Give each gust a different contour, without a pitched whistle.
    for when,span,pan,pressure in [(-.53,3.58,.21,.053),(5.87,6.08,-.5,.079),
                 (12.17,4.52,.49,.066),(20.68,5.30,-.48,.058),
                 (28.71,8.32,.42,.065),(36.81,4.18,-.30,.063)]:
        t = clock(span)
        bend = np.sin(np.pi*t/span)
        rate = w.u(160,231)*(1.+w.u(.15,.34)*bend+.033*w.texture(t,2.2))
        phase = phasor(rate)
        air = w.noise(t,0,34)*np.cos(phase)+w.noise(t,0,34)*np.sin(phase)
        air += .38*(w.noise(t,0,75)*np.cos(phase*1.87)+w.noise(t,0,75)*np.sin(phase*1.87))
        air *= softgate(t,span*.49,span*.46)*(.86+.12*w.texture(t,3.1))
        w.event(when,air,pressure,pan,.25)
    w.distances(.071,1.14,3740)
    return w


def bird(w,start,pitch,pattern,pan,gain,far):
    """A small syrinx whistle. Contours are in log frequency; each gesture has
    its own contour, breathiness, partial count and length, including rests."""
    t0 = start
    for gap, dur, points, pressure in pattern:
        t0 += gap*w.u(.95,1.08)
        dur *= w.u(.953,1.05)
        t = clock(dur)
        q = np.linspace(0,t[-1],len(points))
        # Piecewise log-frequency contours with fast curvature near the attack.
        f = pitch*2**np.interp(t,q,points)
        f *= 1 + .007*w.texture(t,81)+w.u(.003,.015)*np.sin(TAU*w.u(20,37)*t)
        phase = phasor(f) + .019*w.noise(t,420,3500)
        breath = w.noise(t,1420,5980)
        over = w.u(.052,.143)
        tone = np.sin(phase)+over*np.sin(phase*2+.31)+.018*np.sin(phase*3+.11)
        tone += breath*w.u(.024,.066)
        env = softgate(t,dur*w.u(.14,.32),dur*w.u(.27,.60))
        env *= np.clip(1+.085*w.texture(t,48),.61,1.27)
        if far:
            tone = eq(tone,hi=3750)
        w.event(t0,env*tone,pressure*gain*w.u(.89,1.07),pan+w.np(0,.031),
                .87 if far else .39)
        t0 += dur


def forest():
    w = World(47.03,2091708)
    w.air(.51,.71)
    growth = np.clip(.86+.21*w.flow(.13)+.11*w.flow(.62),.30,1.53)
    w.bed(464,1460,.044*growth,.68)
    w.bed(1230,3040,.032*growth,.65)
    w.bed(2920,7190,.025*growth,.74)
    w.bed(5500,10300,.010*growth,.68)
    for i in range(30):
        t = w.u(0,w.duration)
        d = w.u(.76,4.57)
        pan = w.u(-.89,.89)
        gain = w.u(.037,.078)
        w.leaves(t,d,pan,gain,int(d*w.u(14,28)))
        if i%3==0:
            w.leaves(t+w.u(.28,.79),d*.73,-pan*.68,gain*.72,int(d*12))
    # Sparse, independent birds in different parts of the canopy.
    calls = [
        (1.51,1890,-.51,.114,False,[(0,.139,[-.04,.27,.42,.32],.90),
           (.073,.21,[.12,.46,.38,-.09],1),(.35,.096,[.19,.20,-.04],.58)]),
        (5.97,2470,.65,.072,True,[(0,.071,[0,.22,-.05],.9),
           (.13,.084,[.08,.32,.11],1),(.063,.091,[.12,.31,-.07],.75)]),
        (8.82,1535,.22,.084,True,[(0,.236,[-.04,.25,.36,.26,.01],.9),
           (.18,.173,[.03,.29,.40,.17],1)]),
        (12.32,2154,-.29,.134,False,[(0,.109,[0,.21,.28,.26],1),
           (.17,.168,[.18,.38,.28,-.07],.9),(.044,.101,[.01,.25,.32,.15],.76),
           (.35,.148,[.07,.31,.16,-.19],.69)]),
        (16.56,3004,.76,.083,True,[(0,.066,[-.07,.24,.17],.86),
           (.08,.091,[0,.33,.04],1)]),
        (23.23,1750,.53,.139,False,[(0,.132,[-.09,.22,.40,.26],1),
           (.119,.194,[.17,.47,.39,.16,-.09],.95),
           (.252,.118,[.21,.35,.06],.74)]),
        (25.35,1920,.46,.101,False,[(0,.184,[.15,.41,.29,.02],1),
           (.038,.11,[.05,.19,-.09],.69)]),
        (27.99,2527,-.39,.082,True,[(0,.119,[.0,.19,-.02],.85),
           (.094,.087,[.07,.23,.03],1),(.072,.066,[.02,.25,.04],.73)]),
        (33.66,1402,-.72,.071,True,[(0,.23,[-.05,.10,.28,.13],1),
           (.23,.262,[.13,.21,.18,-.05],.81)]),
        (39.36,2450,.05,.112,False,[(0,.119,[-.2,.13,.27,.15],.85),
           (.11,.093,[.08,.29,.11],.81),(.14,.191,[.01,.23,.31,.12,-.33],1)]),
        (44.39,2895,.48,.070,True,[(0,.092,[.04,.28,.09],1),
           (.157,.074,[-.06,.18,-.04],.84)])]
    for start,center,pan,level,distant,notes in calls:
        bird(w,start,center,notes,pan,level*1.19,distant)
    for start in (3.92,11.14,22.81,38.04,38.21,43.12):
        t = clock(.13)
        snap = w.noise(t,790,2840)*np.exp(-t/.010)
        snap += .52*w.noise(t,320,780)*np.exp(-t/.024)
        snap += .49*w.noise(t,2150,8500)*np.exp(-t/.013)
        w.event(start,snap*softgate(t,.001,.021),w.u(.101,.178),w.u(-.68,.68))
    w.distances(.043,.95,4620,1.38)
    return w


def stridulation(w,when,frequency,length,rate,pan,gain,far=False):
    """Individual wing strokes excite the resonances of a cricket's forewing."""
    t = clock(length)
    v = np.zeros_like(t)
    position = 0.
    # Pulse intervals and radiated pitch move together under varying tension.
    drift = w.u(-.026,.023)
    while position < length-.004:
        dt = w.u(.91,1.087)/rate
        span = dt*w.u(.48,.83)
        began = ticks(position)
        u = t[began:began+ticks(span)]-position
        if len(u)<28:
            break
        q = position/length
        center = frequency*(1.+drift*q+w.np(0,.0085))
        f = center*(1+.027*np.exp(-u/.004)-.018*u/span)
        phase = phasor(f)+.029*w.np(0,1,len(u))
        pulse = np.sin(phase) + .085*np.sin(phase*1.98+.13)
        pulse += .133*np.sin(phase*w.u(.936,.983)+w.u(-2.3,2.3))
        pulse += .36*w.noise(u,round(frequency/310)*195,round(frequency/310)*382)
        wave = softgate(u,span*.24,span*.62)
        loud = w.u(.64,1.16)*(.70+.30*np.sin(q*np.pi))
        v[began:began+len(u)] += pulse*wave*loud
        position += dt
    if far:
        v = eq(v,hi=3700)
    v *= softgate(t,min(length*.25,.045),min(length*.36,.14))
    w.event(when,v,gain,pan,.83 if far else .38)


def night():
    w = World(49.11,1773209)
    w.air(.305,.51)
    w.bed(540,1440,.018*np.clip(.92+.18*w.flow(.33),.27,1.61),.56)
    w.bed(1910,4930,.008*(.88+.16*w.flow(.49)),.76)
    # Thin distant wings soften into an irregular chorus, then leave gaps.
    for i in range(11):
        t0 = w.u(-1.7,3.41)
        f = w.u(2790,5960)
        pan = w.u(-.92,.92)
        hz = w.u(45,85)
        while t0<w.duration-1.:
            dur = w.u(.35,1.42)
            stridulation(w,t0,f*w.u(.974,1.032),dur,hz,pan,w.u(.014,.032),True)
            t0 += dur+w.u(1.3,5.30)
    # The nearer field crickets have their own habits, locations and pauses.
    for offset,f,hz,pan,gain,replies,span in [
        (.43,3972,27,-.58,.058,(2,5),(.14,.25)),
        (4.72,3181,46,.42,.042,(1,4),(.21,.43)),
        (8.67,4744,35,.72,.047,(2,4),(.108,.22)),
        (13.4,2534,64,-.14,.035,(1,3),(.46,.92))]:
        t0 = offset
        while t0<w.duration-.44:
            strength = gain*w.u(.79,1.16)
            count = int(w.ix(replies[0],replies[1]+1))
            rest = w.u(.153,.371)
            for j in range(count):
                dur = w.u(*span)
                stridulation(w,t0,f*w.u(.982,1.017),dur,hz*w.u(.95,1.06),
                             pan+w.np(0,.017),strength*w.u(.74,1.11))
                t0 += dur+rest*w.u(.77,1.25)
            t0 += w.u(3.18,8.06)
    for when,duration,pan in [(2.08,3.71,.59),(15.21,4.13,-.69),(29.63,2.61,.40),
                              (34.66,3.20,-.21),(45.30,2.14,.73)]:
        w.gust(when,duration,.014,pan,True)
        w.leaves(when+.31,duration*.73,pan,.009,14)
    w.distances(.133,1.73,3580,.74)
    return w


def bubble(w,t0,pan,base,gain):
    # Gas cavity resonance. The small bubbles rise in pitch as they contract.
    tau = np.clip(.019*(680/base)**.76*w.u(.57,1.29),.0024,.044)
    t = clock(5*tau)
    f = base*(1+w.u(.023,.157)*(1-np.exp(-t/(.59*tau))))
    sound = np.sin(phasor(f)) + .10*np.sin(phasor(f)*1.94+.64)
    sound *= (1-np.exp(-t/(.11*tau)))*np.exp(-t/tau)
    w.event(t0,sound*softgate(t,.00041,tau*.62),gain,pan,.13)


def ripple(w,start,length,gain,pan,near):
    t = clock(length)
    rise = min(length*.68,w.u(.17,.76))
    wave = smooth(t/rise)*smooth((length-t)/(length-rise))
    x = w.noise(t,162,578)*.62+w.noise(t,489,1370)*.79
    x *= np.clip(1+.22*w.texture(t,9)+.11*w.texture(t,35),.11,2.)
    spray = w.noise(t,1270,4070)*.60+w.noise(t,3460,9300)*.31
    x += spray*(.39+.54*np.exp(-((t-rise)/(.24*length))**2))
    w.event(start,x*wave*softgate(t,.01,.023),gain*.60,pan,.18)
    # Clusters of entrained bubbles in the curling edge of the eddy.
    for i in range(int(length*w.u(33,67))):
        q = w.gen.beta(1.88,2.48)
        f = np.exp(w.u(np.log(290 if near else 460),np.log(3410)))
        a = gain*w.u(.21,1.38)*(1.-.26*q)
        bubble(w,start+q*length,w.np(pan,.072),f,a*(2.68 if near else 1.80))
    for i in range(int(length*w.u(5,18))):
        d = w.u(.025,.119)
        t = clock(d)
        wet = .72*w.noise(t,790,3270)+.53*w.noise(t,2670,8020)
        wet *= softgate(t,d*.054,d*.80)
        w.event(start+w.u(0,length),wet,gain*w.u(.22,.78),w.np(pan,.088),.19)


def river():
    w = World(42.67,270901)
    # The river's broad middle has a stable, low water sound; turbulence and
    # little breaking waves come from nearer the bank at independent speeds.
    current = np.clip(.91+.13*w.flow(.142)+.068*w.flow(.51),.54,1.38)
    motion = .29*np.tanh(w.flow(.235))
    w.bed(52,143,.070*current,.16)
    w.bed(120,286,.097*current,.32,motion*.52)
    w.bed(225,526,.078*(.9+.13*w.flow(.43)),.54,motion)
    w.bed(462,1140,.064*(.94+.12*w.flow(.53)),.59,-motion)
    w.bed(967,2120,.039*(.89+.15*w.flow(.56)),.58,motion)
    w.bed(1870,4740,.031*(.88+.14*w.flow(.71)),.64,-motion)
    w.bed(3870,8240,.014*(.94+.16*w.flow(.91)),.72)
    # Current moving past stones: broken low gurgles with no periodic surge.
    for i in range(2280):
        center = np.exp(w.u(np.log(340),np.log(1760)))
        bubble(w,w.u(0,w.duration),w.u(-.78,.78),center,w.u(.055,.186))
    for side in (-.67,-.18,.27,.69):
        t0 = w.u(-1.88,1.52)
        while t0<w.duration-.46:
            dur = w.u(.412,1.78)
            near = w.u()<.36
            lev = w.u(.068,.130) if near else w.u(.036,.074)
            ripple(w,t0,dur,lev,w.np(side,.121),near)
            t0 += dur + w.u(.49,2.93)
    w.distances(.048,.70,4320,.79)
    return w


def object_tap(w,start,pan,gain,base,material='timber',distance=.55):
    # Inharmonic hollow timber, trays, ceramic vessels. A returning contact is
    # much softer, with changed mode weights. No evenly timed sequence.
    if material=='cellar':
        modes = [(1,.49,.081),(1.48,.28,.049),(2.75,.30,.038),(4.16,.23,.024),
                 (5.63,.16,.04),(8.34,.08,.017)]
        tap = .32
    elif material=='ceramic':
        modes = [(1,.41,.092),(1.019,.21,.091),(1.79,.36,.052),(2.65,.21,.058),
                 (3.37,.12,.027),(4.08,.09,.021)]
        tap = .18
    elif material=='tray':
        modes = [(1,.38,.031),(1.76,.31,.026),(2.37,.23,.026),(3.15,.22,.018),
                 (4.47,.19,.017),(6.41,.11,.014)]
        tap = .32
    else:
        modes = [(1,.52,.051),(1.53,.31,.047),(2.49,.21,.034),(3.74,.25,.021),
                 (4.71,.08,.022),(6.63,.08,.014),(9.61,.04,.012)]
        tap = .25
    t = clock(.56)
    y = np.zeros_like(t)
    for ratio,g,decay in modes:
        y += (g*w.u(.72,1.14)*np.exp(-t/(decay*w.u(.83,1.1)))*
              np.sin(TAU*base*ratio*w.u(.994,1.01)*t+w.u(0,TAU)))
    y += tap*w.noise(t,370,3290)*np.exp(-t/.015)
    y += .119*w.noise(t,1390,8310)*np.exp(-t/.006)
    y *= softgate(t,w.u(.00061,.0027),.086)
    y = eq(y,hi=1970+6330*(1-distance))
    w.event(start,y,gain,pan,.37+.62*distance)


def foot(w,start,pan,gain,distance,sole):
    # Two pressure lobes separated by toe roll. Filter the grain scatter by
    # distance so these footsteps stay separate from the player's own sounds.
    t = clock(.36)
    roll = w.u(.074,.145)
    heel = (1-np.exp(-t/.0035))*np.exp(-t/.030)
    f = 114*sole*w.u(.92,1.11)
    impact = .70*w.noise(t,77,231)+.36*w.noise(t,196,615)
    impact += .43*np.sin(phasor(f*(1+.21*np.exp(-t/.014))))
    grit = .55*w.noise(t,413,1270)+.39*w.noise(t,1180,5270)
    pressure = np.exp(-((t-roll)/.046)**2)*w.u(.24,.48)
    y = impact*(heel+pressure)+grit*(.58*heel+.74*pressure)
    y *= np.clip(1+.26*w.texture(t,97),.31,1.62)
    for j in range(int(w.ix(4,13))):
        a = w.u(.01,.215)
        y += grit*w.u(.092,.34)*np.exp(-((t-a)/w.u(.002,.009))**2)
    y *= softgate(t,.002,.056)
    w.event(start,eq(y,hi=1520+3750*(1-distance)),gain,pan,.30+.77*distance)


def passersby(w,begin,count,pace,source,dest,level,distance):
    sole = w.u(.85,1.22)
    t = begin
    rate = w.u(-.046,.047)
    for j in range(count):
        fraction = j/(count-1)
        pan = source+(dest-source)*fraction+w.np(0,.016)
        approach = np.sin(np.pi*fraction)
        gain = level*(.54+.56*approach)*w.u(.86,1.13)
        foot(w,t,pan,gain,distance+.09*(1-approach),sole)
        t += pace*(1+rate*fraction+w.u(-.045,.063)+(-.036 if j%2 else .036))


def wood_drag(w,begin,duration,pan,level):
    # Low friction and patches of catching wood on a dusty surface. The
    # stick/slip pulses speed up and cease before the object comes to rest.
    t = clock(duration)
    env = softgate(t,.19*duration,.37*duration)
    env *= np.maximum(0,.78+.27*w.texture(t,10.)+.23*w.texture(t,28.))
    low = .51*w.noise(t,84,334)+.22*w.noise(t,282,917)
    rasp = w.noise(t,1110,5220)
    slip_rate = np.maximum(12.,32+17*w.texture(t,9.2))
    rasp *= .13*(.73+.65*np.sin(phasor(slip_rate)))
    x = (low+rasp)*env
    w.event(begin,x,level,pan,.67)
    object_tap(w,begin+duration*.84,pan,level*1.75,w.u(143,190),'cellar',.65)


def cloth(w,start,duration,pan,level):
    t = clock(duration)
    env = softgate(t,duration*.31,duration*.48)
    env *= np.maximum(.2,1+w.texture(t,16)*.18+w.texture(t,42)*.21)
    rasp = w.noise(t,330,926)*.51 + w.noise(t,1160,3920)*.68
    rasp += .23*w.noise(t,3980,7780)
    w.event(start,env*rasp,level,pan,.33)


def town():
    w = World(48.31,11272209)
    # Shaded, lived-in alley. No people speaking, crowd sample, or pitched bed.
    w.air(.264,.55)
    drift = .90+.15*w.flow(.21)
    w.bed(221,580,.019*drift,.36)
    w.bed(573,1630,.015*(.92+.16*w.flow(.4)),.50)
    w.bed(1320,3970,.007*(.92+.17*w.flow(.7)),.58)
    for t,span,p,gain in [(2.57,2.46,-.63,.025),(8.53,1.88,.78,.023),
                 (16.16,3.1,-.69,.032),(23.61,1.83,.36,.028),
                 (31.04,2.1,.59,.019),(39.34,2.9,-.35,.024),(46.98,2.18,.70,.024)]:
        w.leaves(t,span,p,gain*.62,int(span*13))
    # Different distances and shoes. Passage continues across the loop join.
    for track in [
        (-1.06,8,.536,-.81,.39,.174,.72),
        (5.42,7,.483,.70,.21,.130,.79),
        (11.33,11,.566,.82,-.73,.183,.57),
        (15.52,6,.409,.72,.05,.112,.79),
        (21.85,9,.599,-.75,.03,.148,.67),
        (28.15,6,.511,-.48,.23,.165,.70),
        (33.82,10,.492,.76,-.53,.168,.64),
        (40.91,7,.654,.19,.73,.118,.84)]:
        passersby(w,*track)
    # A shutter, a few tools, a stack of trays and small vessels.
    gestures = [
        (.62,.50,244,'timber',.54,[(0,.29),(.205,.172),(.893,.20)]),
        (3.76,-.46,385,'tray',.75,[(0,.26),(.08,.14),(.71,.21)]),
        (6.09,-.67,171,'cellar',.67,[(0,.36),(.47,.24),(1.28,.20)]),
        (8.44,.52,1151,'ceramic',.49,[(0,.19),(.117,.143),(.645,.119)]),
        (10.53,.13,422,'tray',.61,[(0,.246),(.17,.138)]),
        (14.77,-.59,267,'timber',.82,[(0,.22),(.25,.153),(.691,.21),(.944,.138)]),
        (18.53,.54,182,'cellar',.62,[(0,.33),(.186,.199)]),
        (19.56,-.46,967,'ceramic',.72,[(0,.12),(.097,.075)]),
        (23.32,.62,307,'timber',.54,[(0,.24),(.164,.19),(.31,.128)]),
        (25.33,-.24,463,'tray',.55,[(0,.22),(.49,.185),(.56,.114)]),
        (27.93,.19,170,'cellar',.76,[(0,.236),(.092,.114)]),
        (30.71,-.66,189,'timber',.6,[(0,.31),(.32,.24),(.58,.16),(1.71,.19)]),
        (34.99,-.31,1247,'ceramic',.72,[(0,.16),(.336,.10)]),
        (36.74,.59,418,'tray',.47,[(0,.19),(.144,.15),(.623,.20)]),
        (40.69,-.54,246,'timber',.61,[(0,.28),(.74,.22)]),
        (43.81,.56,185,'cellar',.74,[(0,.28),(.155,.17),(.46,.125)]),
        (46.16,-.43,312,'tray',.65,[(0,.22),(.163,.11)])]
    for start,pan,f,kind,d,events in gestures:
        for lag,gain in events:
            object_tap(w,start+lag,pan+w.np(0,.026),gain*1.12,f*w.u(.968,1.042),kind,d)
    for a in [(2.05,.63,.43,.091),(10.78,.77,-.75,.068),
              (17.64,.93,.52,.104),(26.55,.56,-.27,.080),(39.47,.78,.54,.080)]:
        wood_drag(w,*a)
    for a in [(4.61,.43,-.24,.066),(5.02,.37,-.29,.045),(9.29,.44,.32,.061),
              (16.96,.31,.52,.042),(20.25,.67,-.60,.068),(24.81,.407,.35,.063),
              (32.37,.42,-.13,.065),(32.92,.29,-.19,.044),
              (38.89,.48,.57,.059),(45.80,.48,-.63,.060)]:
        cloth(w,*a)
    w.distances(.016,.78,4010,1.50)
    return w


SCENES = dict(wind=wind,forest=forest,night=night,river=river,town=town)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'导出预览')
    ap.add_argument('--only',nargs='+',choices=SCENES,help='Optionally render specific beds')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    started = monotonic()
    stats = {}
    for name in args.only or SCENES:
        stats[name] = SCENES[name]().save(name,args.out)
    if not args.only:
        (args.out/'checks.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print('Rendered %d ambient beds in %.2f s.' % (len(stats),monotonic()-started))


if __name__=='__main__':
    main()
