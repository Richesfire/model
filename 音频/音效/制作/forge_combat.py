"""锋镝 · 近战与弓箭。纯合成、无采样。Python 3.12 + NumPy + SciPy。

python forge_combat.py [--out 目标目录]
每个声音独立设置随机种子。时间使用秒，频率使用赫兹。
"""
import argparse
from pathlib import Path
import wave
import numpy as np
from scipy.signal import butter, sosfilt, oaconvolve

RATE = 48000
KINDS = ('swing', 'heavy', 'thrust', 'impact', 'armor', 'parry', 'shield',
         'bow', 'arrow', 'wood', 'draw', 'sheathe', 'fist')


def filt(x, band, mode='bandpass', order=2):
    return sosfilt(butter(order, band, btype=mode, fs=RATE, output='sos'), x)


def rms(x):
    return np.sqrt(np.mean(x*x)+1e-18)


def unit(x):
    return x / rms(x)


def bell(t, center, before, after):
    return np.exp(-.5*((t-center)/np.where(t<center,before,after))**2)


class Strike:
    def __init__(self, label, v):
        self.v = v
        self.seed = 73493 + 131*KINDS.index(label) + 27*v
        self.rng = np.random.default_rng(self.seed)
        self.r = self.rng.uniform
        self.t = np.arange(int(RATE*1.35))/RATE
        self.y = np.zeros_like(self.t)

    def pick(self,a,b,c):
        return (a,b,c)[self.v]

    def noise(self,t,lo,hi):
        # Before cutting the grain, let the band filter settle.
        return unit(filt(self.rng.standard_normal(len(t)+900),(lo,hi))[900:])

    def drift(self,t,rate):
        anchors = np.arange(-1,int(t[-1]*rate)+3)
        return np.interp(t*rate,anchors,self.rng.uniform(-1,1,len(anchors)))

    def add(self,at,x,gain):
        i = round(at*RATE)
        n = min(len(x),len(self.y)-i)
        if n>0:
            self.y[i:i+n] += x[:n]*gain

    def burst(self,at,band,tau,gain,attack=.00048):
        t = self.t[:int((tau*7+attack*4)*RATE)]
        e = np.exp(-t/tau)*(1-np.exp(-t/attack))
        air = self.noise(t,*band)
        self.add(at,air*e,gain)

    def flecks(self,at,span,count,band,gain,length=.003):
        for k in range(count):
            f = self.r(.72,1.32)
            self.burst(at+self.r(0,span),(band[0]*f,band[1]*f),
                       length*self.r(.4,1.66),gain*self.r(.4,1.2),.00019)

    def modes(self,at,f,partials,tau,gain,attack=.0005,bend=0,pairs=0):
        # Impact excites non-harmonic modes with independent attack, decay and
        # detuning. Paired modes give a blade its short beating after the bind.
        t = self.t[:int((tau*7.8+attack*3)*RATE)]
        y = np.zeros_like(t)
        u = t+bend*.013*(1-np.exp(-t/.013))
        for ratio,weight,decay in partials:
            freq = f*ratio*self.r(.985,1.015)
            if freq>14500:
                continue
            amp = weight*self.r(.72,1.22)
            mode = np.sin(2*np.pi*freq*u+self.r(-1.1,1.1))
            if pairs:
                mode += pairs*np.sin(2*np.pi*(freq+self.r(3,13))*u+self.r(-3,3))
            y += amp*mode*np.exp(-t/(tau*decay*self.r(.87,1.11)))
        y *= 1-np.exp(-t/attack)
        self.add(at,y,gain)

    def cloth(self,at,span,gain):
        t = self.t[:round(span*RATE)]
        e = np.sin(np.pi*t/span)**1.45*(1+.45*self.drift(t,83)+.30*self.drift(t,262))
        x = .74*self.noise(t,280,960)+.42*self.noise(t,1250,3800)+.18*self.noise(t,3900,8100)
        self.add(at,e*x,gain)

    def air(self,at,center,pre,post,lo,hi,gain,flutter=38,down=False):
        # Turbulence moves across overlapping bands as the edge passes the ear.
        # Constrain both sides separately so a thrust and a turn have distinct tails.
        t = self.t[:round((center+4*post)*RATE)]
        e = bell(t,center,pre,post)
        path = 1/(1+np.exp(np.clip((t-center)/(.55*pre),-60,60)))
        path = .14+.80*path if down else .09+.68*e+.19*path
        path += .062*self.drift(t,flutter)
        x = np.zeros_like(t)
        for j,f in enumerate(np.geomspace(lo,hi,7)):
            band = self.noise(t,.58*f,min(14500,1.71*f))
            x += band*np.exp(-.5*((path-j/6)/.17)**2)
        x += .39*self.noise(t,lo*.72,lo*1.93)+.22*self.noise(t,hi*.93,min(17100,hi*2.54))
        e *= (1+.16*self.drift(t,flutter)+.07*self.drift(t,flutter*5))*(1-np.exp(-t/.0019))
        self.add(at,x*e,gain)

    def hilt(self,at,gain):
        self.burst(at,(430,2180),.007,gain)
        self.burst(at+.0024,(1540,7290),.004,.46*gain)
        self.modes(at,496,[(1,1,.74),(1.64,.65,1),(2.49,.50,.68),(4.7,.46,.53),(6.4,.25,.43)],
                   .018,gain*.70,.00035,.004,.26)

    def scatter(self,at,span,low,high,gain,amount=10):
        # Coupled, damped resonances: contact moves between different points of
        # a curved surface. A soft bed of noise keeps these from sounding like bells.
        t = self.t[:round(span*RATE)]
        x = np.zeros_like(t)
        for f in np.geomspace(low,high,amount):
            f *= self.r(.93,1.09)
            q = self.r(.026,.118)
            x += self.noise(t,f*(1-q),f*(1+q))*self.r(.69,1.14)*(1+.33*self.drift(t,110))
        envelope = np.exp(-4.25*t/span)*(1-np.exp(-t/.00082))
        self.add(at,unit(x)*envelope,gain)

    def swing(self):
        z = self.pick(1,.82,1.19)
        c = self.pick(.084,.063,.101)
        self.cloth(0,.12*z,.093)
        self.air(.003,c,.032*z,.039*z,117,710,.52)
        self.air(0,c+.009,.022*z,.030*z,530,2460,.235,63)
        self.air(.023,c+.012,.027*z,.044*z,149,467,.16,28,True)
        if self.v==2:
            self.air(.104,.051,.023,.034,360,1490,.115)
        self.hilt(.009,.080)

    def heavy(self):
        z = self.pick(1,1.15,.87)
        c = self.pick(.118,.149,.087)
        self.cloth(0,.154*z,.105)
        self.air(0,c,.051*z,.067*z,78,394,.59,26)
        self.air(.013,c+.016,.038*z,.043*z,370,1480,.196,34)
        self.air(.017,c+.033,.045*z,.048*z,93,541,.26,38,True)
        self.air(c+.012,.071*z,.026*z,.036*z,133,697,.126)
        self.hilt(self.pick(.017,.024,.006),.102)
        self.cloth(c+.05,.14*z,.053)

    def thrust(self):
        z = self.pick(.85,1.16,1)
        c = self.pick(.034,.061,.049)
        self.cloth(0,.087*z,.122)
        self.air(.001,c,.017*z,.026*z,219,1220,.47,53)
        self.air(.003,c+.002,.012*z,.026*z,740,3520,.26,93,True)
        self.burst(c+.015,(210,633),.023,.17,.004)
        self.hilt(.004,.088)
        self.flecks(c,.022,4,(1800,5200),.05)

    def body(self,pitch,gain,decay,slap):
        # Brief nonlinear membrane movement, padded contact and a low loose thud.
        self.burst(0,(83,326),.027*decay,.71*gain,.00063)
        self.burst(.0012,(155,560),.012*decay,.73*gain,.00046)
        self.modes(.0003,pitch,[(1,1,1),(1.44,.67,.74),(1.92,.39,.73),(2.31,.30,.48),(3.17,.19,.39)],
                   .035*decay,.98*gain,.00135,.37)
        self.burst(0,(690,2020),.0068*decay,.69*slap,.00028)
        self.burst(.0004,(2150,6100),.0049*decay,.35*slap,.00014)
        self.flecks(.002,.011,6,(620,3100),.17*slap,.0017)
        self.cloth(.001,.105*decay,.123*slap)

    def impact(self):
        z = self.pick(.92,1.23,1.06)
        self.body(self.pick(106,88,127),1.03,z,.91)
        self.burst(.003,(490,1470),.014*z,.36,.001)
        self.flecks(.002,.037,12,(1690,4990),.114,.0026)
        self.air(.002,.022,.011,.019*z,266,872,.113,83,True)
        self.cloth(.019,.121*z,.105)
        self.burst(.019*z,(138,443),.019,.17)

    def fist(self):
        z = self.pick(.80,1.02,1.16)
        self.body(self.pick(146,123,101),.83,z,self.pick(1.2,.98,.86))
        self.burst(.0009,(320,980),.0058,.72,.00022)
        self.burst(.002,(2350,5110),.0026,.29,.00018)
        self.burst(.009*z,(144,660),.009*z,.24,.001)

    def lamella(self,at,pitch,gain,tau):
        self.modes(at,pitch,[(1,.88,.73),(1.38,1,.89),(1.87,.91,.74),(2.11,.81,1),
                            (2.9,.60,.76),(3.56,.59,.61),(4.53,.4,.49),(5.98,.18,.45)],
                   tau,gain,.00033,.004,.52)
        self.burst(at,(1190,6240),.0043,.57*gain,.00017)

    def armor(self):
        z = self.pick(1,.78,1.19)
        self.body(self.pick(116,142,99),.75,.94,.59)
        self.burst(0,(496,2970),.0086,.92,.00022)
        self.burst(.00015,(2700,7150),.006,.38,.00020)
        self.lamella(0,self.pick(555,701,471),.36,.041*z)
        for j,at in enumerate([.0024,.0066,.011,.022,.031,.046,.064,.086]):
            self.lamella(at*z*self.r(.89,1.18),self.r(508,1114),.26*.84**j,self.r(.012,.027))
        self.cloth(.011,.14*z,.145)
        self.flecks(.009,.106*z,18,(1210,5170),.16,.0024)
        self.scatter(.001,.14*z,427,5740,.45)
        self.scatter(.036*z,.102*z,750,3420,.14)
        self.lamella(.093*z,self.pick(614,883,471),.074,.022)

    def blade(self,at,pitch,gain,duration,attack=.00028):
        self.modes(at,pitch,[(1,.49,.72),(2.49,.86,1),(3.90,.49,.75),(4.74,.65,.86),
                            (6.35,.43,.72),(8.17,.30,.74),(9.03,.24,.54),(11.95,.14,.40),
                            (15.34,.085,.32),(18.09,.06,.26)],duration,gain,attack,.0018,.48)

    def parry(self):
        z = self.pick(.96,.77,1.17)
        self.burst(0,(219,1310),.0094,.94,.00021)
        self.burst(0,(855,3680),.0062,.96,.00016)
        self.burst(.0001,(3200,9030),.006,.46,.00018)
        self.burst(.0008,(133,498),.016,.63,.00059)
        self.blade(.00005,self.pick(388,479,346),.41,.092*z)
        self.blade(.00126,self.pick(592,351,476),.36,.068*z)
        self.lamella(.0028,self.pick(1021,792,878),.17,.036*z)
        self.flecks(.0009,.016,9,(965,5420),.21,.0016)
        self.air(.003,.013,.008,.021*z,920,3680,.19,142,True)
        self.scatter(.0004,.179*z,501,6240,.58,18)
        self.scatter(.005,.258*z,1410,5520,.24,19)
        self.hilt(.023*z,.21)
        self.flecks(.016,.038*z,8,(1560,5580),.122,.0024)

    def timber(self,at,pitch,gain,tau):
        self.modes(at,pitch,[(1,1,.92),(1.58,.84,.81),(2.28,.71,1),(2.92,.29,.72),
                             (3.87,.44,.70),(5.73,.24,.46),(7.82,.22,.37),(10.13,.16,.38)],
                   tau,gain,.00052,.044,.11)
        self.burst(at,(251,1240),.010,.67*gain,.00012)
        self.burst(at+.0002,(1070,4290),.0052,.52*gain,.00014)

    def shield(self):
        z = self.pick(.93,1.18,.78)
        self.timber(0,self.pick(131,102,164),.76,.045*z)
        self.burst(0,(88,420),.022*z,.95,.00068)
        self.burst(0,(1030,4100),.007,.56,.00014)
        self.lamella(.0005,self.pick(530,439,704),.21,.042*z)
        self.timber(.006*z,self.pick(208,172,241),.29,.035*z)
        self.burst(.016*z,(109,401),.026*z,.27,.0014)
        self.cloth(.010,.126*z,.078)
        self.hilt(.024*z,.15)
        self.flecks(.007,.041,7,(820,3650),.12,.0024)
        self.scatter(.0016,.127*z,95,1720,.46)
        self.scatter(.016*z,.126*z,243,1350,.23)
        self.cloth(.033,.127*z,.10)

    def wood(self):
        z = self.pick(1.10,.76,.94)
        self.timber(0,self.pick(212,343,257),.68,.026*z)
        self.burst(0,(670,3190),.0044,.77,.00015)
        self.burst(.0002,(2400,7900),.0027,.45,.00020)
        self.burst(.001,(114,488),.016,.56,.00049)
        self.flecks(.0007,.029*z,12,(1210,4900),.21,.0018)
        self.scatter(.0009,.081*z,237,3010,.64)
        self.scatter(.003,.107*z,121,740,.35)
        self.burst(.008*z,(220,980),.009*z,.33)
        self.burst(.027*z,(370,1710),.0097*z,.18)
        self.modes(.004,self.pick(122,172,139),[(1,1,1),(2.69,.46,.68),(4.39,.31,.43)],
                   .039*z,.14,.0022,.042)

    def bow(self):
        # Release, acceleration, vibration of the two limbs, nock and receding shaft.
        z = self.pick(1,.83,1.17)
        f = self.pick(196,237,162)
        self.burst(0,(670,2600),.005,.84,.0002)
        self.burst(.0003,(2320,7820),.0043,.41,.00015)
        self.burst(.002,(162,680),.014*z,.41)
        self.timber(.0051*z,f*1.87,.27,.013*z)
        self.timber(.0084*z,f*1.43,.22,.012*z)
        self.modes(.0009,f,[(k*(1+k*k*.00012),1/k**.70,1/k**.30) for k in range(1,17)],
                   .071*z,.56,.0013,.245,.094)
        self.modes(.0067*z,f*.787,[(1,1,1),(1.96,.69,.70),(3.16,.21,.58)],
                   .033*z,.31,.0011,.033)
        self.flecks(.005,.013,5,(1440,4680),.13,.0022)
        self.air(.004,.021,.009,.035*z,523,2140,.185,78,True)
        self.burst(.011*z,(1264,4870),.0055,.38,.00023)
        self.cloth(.008,.130*z,.060)
        self.scatter(.016,.106*z,261,2100,.179)

    def arrow(self):
        z = self.pick(.85,1.14,1.00)
        c = self.pick(.049,.088,.069)
        self.air(0,c,.032*z,.033*z,418,2800,.43,74,True)
        self.air(.002,c+.006,.019*z,.022*z,1350,5510,.22,116,True)
        self.air(.003,c+.008,.014*z,.026*z,241,961,.24,39,True)
        # Soft, narrow pressure trace in the fletching. No tonal whistle.
        t = self.t[:round((c+.105)*RATE)]
        x = np.zeros_like(t)
        for k,f in enumerate([2490,2070,1690,1280,1100,937]):
            x += self.noise(t,f*.86,f*1.14)*bell(t,c+(k-2.3)*.014*z,.013*z,.016*z)
        self.add(0,x*bell(t,c,.038*z,.039*z),.12)
        self.flecks(c+.004,.018*z,4,(3000,7940),.059,.0014)

    def scrape(self,at,length,opening,gain):
        t = self.t[:round(length*RATE)]
        x = t/length
        travel = x if opening else 1-x
        rough = .75+.21*self.drift(t,61)+.24*self.drift(t,239)+.15*self.drift(t,461)
        env = rough*np.sin(np.pi*x)**.61
        slide = self.noise(t,287,1225)*(.62-.24*travel)
        slide += self.noise(t,1380,3970)*(.23+.31*travel)
        slide += self.noise(t,3610,7820)*(.112+.097*travel)
        # Ring from the scabbard throat, excited by an irregular stream of grains.
        for i,f in enumerate((563,1054,1789,2351,3160)):
            f *= self.r(.91,1.12)
            tone = self.noise(t,f*.983,f*1.017)
            slide += tone*(.12+.24*travel)*(1+.32*self.drift(t,39))
            v = 2*np.pi*f*np.cumsum(1+.018*self.drift(t,48)+.025*travel)/RATE
            slide += np.sin(v)*(.26+.16*travel)*(1+.38*self.drift(t,36))
        self.add(at,slide*env,gain)
        self.flecks(at+.004,length-.008,round(length*168),(1390,6300),gain*.48,.0016)

    def draw(self):
        z = self.pick(.93,1.23,.76)
        length = .309*z
        self.hilt(0,.59)
        self.timber(.006,287,.21,.016)
        self.scrape(.012,length,True,.254)
        self.cloth(.002,length+.041,.090)
        self.blade(.024,self.pick(417,358,478),.107,.045)
        self.blade(length*.76,self.pick(393,366,454),.124,.077*z,.024)
        self.scatter(length*.73,.182*z,590,4060,.188,16)
        self.air(length*.71,.053*z,.026*z,.037*z,219,1180,.116,47)
        self.burst(length+.005,(1750,6010),.009,.11)

    def sheathe(self):
        z = self.pick(1.22,.81,1.0)
        length = .255*z
        self.hilt(0,.24)
        self.scrape(.002,length,False,.178)
        self.cloth(.008,length+.03,.088)
        self.blade(.003,self.pick(378,471,413),.083,.042)
        self.timber(length,self.pick(242,318,285),.44,.016*z)
        self.hilt(length+.001,.56)
        self.scatter(length,.079*z,362,2890,.29)
        self.burst(length+.0006,(175,671),.012,.66,.00024)
        self.hilt(length+.015*z,.153)
        self.cloth(length+.003,.081,.051)

    def render(self,kind):
        getattr(self,kind)()
        # A few very early diffuse reflections from the body and nearby equipment,
        # without baking a room into a sample that the game will spatialise again.
        t = self.t[:round(.056*RATE)]
        early = self.noise(t,202,4690)*np.exp(-t/.0105)
        early[t<.0034]=0
        early *= self.pick(.115,.136,.152)/np.linalg.norm(early)
        self.y += oaconvolve(self.y,early)[:len(self.y)]
        y = filt(filt(self.y,42,'highpass',3),14500,'lowpass',3)
        # Slight distance and fatigue control. Keep the transient dry for positional audio.
        y -= .15*filt(y,(2610,5460))
        if kind in ('parry','draw','arrow','armor'):
            y -= .106*filt(y,(1650,5920))
        # Aim for similar peak-to-energy ratios within one family of alternates.
        energy = np.r_[0,np.cumsum(y*y)]
        fast = np.sqrt(np.max(energy[2400:]-energy[:-2400])/2400)
        crest = np.max(abs(y))/fast
        y = np.tanh(y/(np.max(abs(y))*np.clip(.87*3.9/crest,.47,1.14)))
        y *= 10**(self.pick(-4,-4.37,-3.83)/20)/np.max(abs(y))
        y[:10] *= np.sin(np.linspace(0,np.pi*.5,10))**2
        last = np.flatnonzero(abs(y)>.00048)[-1]
        y = y[:last+round(.009*RATE)].copy()
        n = round(.016*RATE)
        y[-n:] *= np.cos(np.linspace(0,np.pi/2,n))**2
        y[0] = y[-1] = 0
        return np.round(y*32767).astype('<i2')


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'导出预览')
    target = parse.parse_args().out
    target.mkdir(parents=True,exist_ok=True)
    for name in KINDS:
        for v in range(3):
            pcm = Strike(name,v).render(name)
            path = target / f'{name}_{v+1}.wav'
            x = pcm.astype(float)/32768
            peak = 20*np.log10(abs(x).max())
            onset = np.flatnonzero(abs(x)>.01)[0]*1000/RATE
            assert -5.1<=peak<=-3.0 and x[0]==x[-1]==0 and len(pcm)<RATE*1.30
            with wave.open(str(path),'wb') as stream:
                stream.setparams((1,2,RATE,0,'NONE','not compressed'))
                stream.writeframes(pcm.tobytes())
            print(f'{path.name:16s} {len(x)/RATE:6.3f}s {peak:5.1f} dBFS  onset {onset:5.1f}ms')


if __name__=='__main__':
    main()
