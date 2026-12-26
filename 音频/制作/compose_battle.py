"""锋镝 · 短兵相接 / 千军破阵. Original scores and acoustic instrument synthesis.

Run: python compose_battle.py [skirmish|host]
Python 3.12, numpy, scipy, soundfile and pyloudnorm. No sample packs or network.
"""
from pathlib import Path
import json, sys
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d
import soundfile as sf
import pyloudnorm as pyln

OUT = Path(__file__).resolve().parents[1] / "导出预览" / "母带"
SR = 48000
PI = np.pi
TAU = 2 * PI
F = np.float32


def clock(seconds):
    return np.arange(round(SR * seconds), dtype=F) / SR


def hz(midi):
    return 440.0 * 2 ** ((midi-69) / 12)


def filtered(y, cut, kind="bandpass", order=2):
    filt = signal.butter(order, cut, btype=kind, fs=SR, output="sos")
    return signal.sosfilt(filt, y).astype(F)


def profile(y, span=.12):
    """Calibrate strike energy, retaining the stick's natural crest."""
    y = y.copy()
    n = min(960,len(y)//5)
    y[-n:] *= .5+.5*np.cos(np.linspace(0,PI,n))
    y[:20] *= np.linspace(0,1,20)
    a = y[:round(SR*span)]
    return y * min(.13/max(.00001, np.mean(a*a)**.5), .85/max(.0001,abs(y).max()))


class Ensemble:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.bank = {}
        self.last = {}

    def noise(self,t,lo,hi):
        y = filtered(self.rng.standard_normal(len(t), dtype=F), (lo,hi))
        return y / (np.mean(y*y)**.5+1e-6)

    def skin(self, pitch, size):
        """Membrane modes + a flexible shell, beater contact and snareless skin buzz."""
        r = self.rng.uniform
        t = clock(1.46*size + .16)
        f = pitch*r(.975,1.028)
        # Looser heads stretch more on impact. Unequal tension splits the modes.
        bend = r(.045,.095)
        u = t+.045*bend*(1-np.exp(-t/.045))+.00075*(1-np.exp(-t/.006))
        y = np.zeros(len(t),F)
        modes = [1,1.58,2.13,2.30,2.66,2.93,3.16,3.5,3.6,3.93,4.24,4.72,5.34,6.04,7.12]
        amps = [1,.70,.46,.29,.17,.32,.19,.16,.10,.10,.13,.08,.06,.045,.035]
        for i,(ratio,gain) in enumerate(zip(modes,amps)):
            fall = r(.175,.246)*size/(ratio**.86)
            phase = TAU*(f*ratio*r(.988,1.012))*u+r(-.84,.84)
            y += gain*r(.74,1.22)*np.exp(-t/fall)*np.sin(phase)
            if i in (1,2,4,6):
                y += gain*.36*np.exp(-t/fall)*np.sin(phase*r(.981,1.020)+1.65)
        y *= 1-np.exp(-t/.0029)
        y += .26*np.sin(TAU*u*f*.763)*np.exp(-t/(.21*size))*(1-np.exp(-t/.009))
        n = round(.29*SR)
        z = t[:n]
        hit = self.noise(z,220,1250/size)*np.exp(-z/(.017*size))
        hit += .47*self.noise(z,1280,4300)*np.exp(-z/.007)
        hit += .16*self.noise(z,220,1950)*np.exp(-z/(.056*size))
        y[:n] += hit*(1-np.exp(-z/.00088))*.90
        return profile(np.tanh(y*.96))

    def block(self, pitch, hollow):
        r = self.rng.uniform
        t = clock(.34 if hollow else .19)
        f = pitch*r(.974,1.024)
        y = np.zeros(len(t),F)
        for a,ratio,tau in [(1,1,.046),(.56,1.43,.021),(.44,2.79,.020),(.26,4.61,.011),(.12,7.1,.006)]:
            y += a*r(.74,1.28)*np.exp(-t/(tau*(1 if hollow else .51))) * np.sin(TAU*f*ratio*t+r(-1,1))
        y += self.noise(t,640,7510)*(.85*np.exp(-t/.0034)+.22*np.exp(-t/.017))
        return profile(np.tanh(y*.85),.071)

    def bronze(self, pitch, bright):
        """Bent partials split in pairs. Higher gong modes rise after the mallet."""
        r = self.rng.uniform
        t = clock(4.9 if bright else 6.2)
        u = t-r(.002,.004)*(1-np.exp(-t/.085))
        y = np.zeros_like(t)
        ratios = [1,1.482,1.993,2.73,3.016,3.94,4.18,4.94,5.66,6.14,7.67,9.1,10.31,12.9,15.4,17.8,22.1]
        for i,ratio in enumerate(ratios):
            fall = r(.7,1.22) / ratio**.43
            gain = r(.52,1.08) / ratio**(.70 if bright else .81)
            f = pitch*ratio*r(.995,1.005)
            e = np.exp(-t/fall)*(1-np.exp(-t/r(.003,.018) if i<3 else -t/r(.016,.08)))
            y += gain*e*(np.sin(TAU*f*u+r(0,TAU))+.67*np.sin(TAU*(f+r(.9,4.1))*u+r(0,TAU)))
        n = int(.82*SR)
        z = t[:n]
        y[:n] += .34*self.noise(z,850,6400)*np.exp(-z/.062)
        return profile(y,.34)

    def plectrum(self, midi, mute):
        """Silk-string attack with bridge dispersion, stopped damping and body modes."""
        r = self.rng.uniform
        f = hz(midi)*r(.9978,1.0022)
        duration = .72 if mute else 1.92
        t = clock(duration)
        u = t+.00035*(1-np.exp(-t/.041))
        y = np.zeros_like(t)
        pick = r(.135,.274)
        damp = r(.105,.148) if mute else r(.34,.48)
        for k in range(1, min(26, int(8300/f))):
            partial = f*k*(1+.000045*k*k)**.5
            gain = np.sin(PI*pick*k)*k**(-.88)*r(.81,1.16)
            decay = damp/(1+.082*k**1.28)
            body = 1+.47*np.exp(-((partial-463)/153)**2)+.24*np.exp(-((partial-1170)/175)**2)
            y += body*gain*np.exp(-t/decay)*np.sin(TAU*partial*u+r(-.38,.38))
        n = round(.18*SR)
        z = t[:n]
        scrape = .17*self.noise(z,540,4360)*np.exp(-z/.008)
        scrape += .19*self.noise(z,140,710)*np.exp(-z/.019)
        y[:n] += scrape
        y *= 1-np.exp(-t/.0014)
        return profile(y,.175 if not mute else .093)

    def breath(self, midi, length, voice, offset=0, falloff=0):
        """Sheng-like reed, bowed bass and far horn; independent lip and bow movement."""
        r = self.rng.uniform
        horn, bow = voice=="horn", voice=="bow"
        attack = min(length*.24,r(.072,.18) if horn else r(.14,.26))
        release = min(length*.40,r(.23,.43))
        t = clock(length+.13)
        n = len(t)
        fine = np.interp(t, np.arange(0,length+.5,.055),self.rng.normal(0,.0013,len(np.arange(0,length+.5,.055))))
        drift = .0024*np.sin(TAU*r(3.4,5.0)*t+r(0,TAU))*(1-np.exp(-t/.32))
        bend = (-r(.016,.046) if horn else -r(.004,.014))*np.exp(-t/(attack*.8))
        if falloff:
            bend -= falloff*np.clip((t-length+release)/release,0,1)**2
        freq = hz(midi+offset/100)*(1+fine+drift+bend)
        phase = (np.cumsum(freq,dtype=np.float64)*TAU/SR).astype(F)
        env = np.sin(PI*.5*np.clip(t/attack,0,1))**1.43
        env *= np.sin(PI*.5*np.clip((length-t)/release,0,1))**1.6
        env *= .89+.11*np.sin(TAU*t*r(.33,.81)+r(0,TAU))
        # A late swell opens the bell. Every tone gets an individual breath.
        change = np.interp(t,[0,.15*length,.39*length,.74*length,length],
                           [0,r(.7,1),r(.48,.91),r(.75,1),.24]).astype(F)
        y = np.zeros_like(t)
        for k in range(1,min(21,int(6970/hz(midi)))):
            h = k*hz(midi)
            if horn:
                a = k**(-1.15)*(.70+1.75*np.exp(-((h-516)/275)**2)+.67*np.exp(-((h-1310)/465)**2))
            elif bow:
                a = k**(-1.18)*(.83+1.02*np.exp(-((h-325)/108)**2)+.47*np.exp(-((h-1610)/670)**2))
            else:
                a = k**(-1.45)*(.92 if k%2 else .71)
            shape = (.22+.78*change)**min(2.2,k*.21) if horn else 1
            y += a*r(.73,1.22)*shape*np.sin(phase*k+r(0,TAU))
        y += self.noise(t,350 if horn else 860,2600 if horn else 4280)*(.026 if bow or horn else .021)
        y += self.noise(t,120,710)*(.041 if bow else .022)
        return profile(y*env*(.53+.47*change),length)

    def get(self, instrument, pitch=0):
        key = (instrument,pitch)
        reps = 3 if instrument in ('plink','mute') else 7
        alt = int(self.rng.integers(reps))
        if self.last.get(key)==alt:
            alt = (alt+1)%reps
        self.last[key] = alt
        index = key+(alt,)
        if index not in self.bank:
            if instrument in ('deep','field','side','skin'):
                f,s = {'deep':(57,1.35),'field':(84,1.01),'side':(126,.74),'skin':(174,.60)}[instrument]
                y = self.skin(f,s)
            elif instrument in ('rim','wood'):
                y = self.block(738 if instrument=='rim' else 429, instrument=='wood')
            elif instrument in ('bell','gong'):
                y = self.bronze(hz(pitch),instrument=='bell')
            else:
                y = self.plectrum(pitch,instrument=='mute')
            self.bank[index] = y
        return self.bank[index]


class Take:
    """Three stage depths. Tails are rendered into the next turn of the score."""
    def __init__(self, seed, sections, width, bpm, roots):
        self.inst = Ensemble(seed)
        self.rng = np.random.default_rng(seed+57)
        self.bar = width
        self.bars = len(roots)
        self.roots = roots
        self.energy = sections
        self.count = self.bars*width
        self.length = round(self.count*60/bpm*SR)
        # The tempo bows very slightly towards the end of each breath.
        x = np.arange(self.bars)
        tempos = 1+.012*np.cos(TAU*x/8)+.009*np.sin(TAU*x/self.bars)+self.rng.uniform(-.006,.006,self.bars)
        self.times = np.r_[0,np.repeat(tempos,width).cumsum()]
        self.times *= self.length/self.times[-1]
        self.stems = np.zeros((3,self.length,2),F)
        self.events = 0

    def time(self, p):
        cycle, p = divmod(p,self.count)
        return round(cycle*self.length + np.interp(p,np.arange(self.count+1),self.times))

    def put(self,p,y,gain,pan,layer=0,jitter=.009):
        at = (self.time(p) + round(self.rng.normal(0,jitter)*SR)) % self.length
        pan = np.clip(pan+self.rng.normal(0,.035),-.94,.94)
        angle = (pan+1)*PI/4
        level = gain*self.rng.uniform(.932,1.064)
        n = min(len(y),self.length-at)
        for c,k in enumerate((np.cos(angle)*level,np.sin(angle)*level)):
            v = y*F(k)
            self.stems[layer,at:at+n,c] += v[:n]
            if n<len(y):
                self.stems[layer,:len(y)-n,c] += v[n:]
        self.events += 1

    def hit(self,p,kind,gain,pan=0,pitch=0):
        distant = kind in ('gong','bell')
        z = self.inst.get(kind,pitch)
        self.put(p,z,gain,pan,2 if distant else 0,.011 if distant else .0065)

    def pulse(self,b,kind,pattern,gain,pan=0,offset=0):
        assert len(pattern)==self.bar or len(pattern)==2*self.bar, pattern
        for i,ch in enumerate(pattern):
            if ch=='.':
                continue
            weight = {'X':1,'x':.71,'o':.44,'+':.29,'-':.18}[ch]
            p = b*self.bar+i*self.bar/len(pattern)+offset
            self.hit(p,kind,gain*weight,pan)

    def pluck(self,b,p,midi,gain,pan,mute=False):
        y = self.inst.get('mute' if mute else 'plink',midi)
        self.put(b*self.bar+p,y,gain,pan,1,.008)

    def wind(self,b,p,midi,beats,gain,pan,kind='horn',n=1,fall=0):
        pos = b*self.bar+p
        for j in range(n):
            detune = self.rng.uniform(-6,6) if n>1 else self.rng.uniform(-2,2)
            t0 = pos + self.rng.normal(0,.045)
            dur = (self.time(t0+beats)-self.time(t0))/SR
            y = self.inst.breath(midi,dur*self.rng.uniform(.981,1.018),kind,detune,fall)
            # A pair on opposite sides of the formation remains clear when folded to mono.
            spread = (j-(n-1)*.5)*(.38 if kind=='bow' else .24)
            self.put(t0,y,gain/n**.5,pan+spread,1 if kind=='bow' else 2,.013)

    def flourish(self,b,p,steps,n,kind,pan,gain,dim=False):
        for i in range(n):
            f = i / max(1,n-1)
            strength = (1-f if dim else f)**1.28
            self.hit(b*self.bar+p+steps*i/n,kind,gain*(.23+.62*strength)*(.8 if i%2 else 1),
                     pan + (-.09 if i%2 else .09))


def skirmish():
    # Eight sections: approach, feint, exchange, charge, gap, riposte, peak, turn.
    # D minor pentatonic. Each entry is the pitch of a new bar's lower string.
    D,F3,G,A,C = 38,41,43,45,48
    roots = [D,D,C,A,D,F3,G,A, D,G,D,C,A,A,G,D, F3,F3,G,D,C,A,G,A, D,D,A,C,D,F3,G,A,
             G,G,F3,D,A,A,C,C, D,A,G,F3,D,C,A,A, D,D,F3,G,C,A,D,D, G,A,C,G,F3,D,A,A]
    arc = [1.0,.94,1.04,1.10,.80,.97,1.14,.99]
    s = Take(52197,arc,8,276,roots)
    # Contrasting 3+3+2, syncopated, and displaced patterns. Lower drummer leaves
    # space for the string on the front edge of many bars.
    low = [
        ["X..x..x.","X....oX.","X..x...o","x.o.X..."],
        ["X...x..o","..x..X..","X..o.x..","X..X..o."],
        ["X..o..x.","..x.X...","X.o...X.","...x..X."],
        ["X.x..X..","X..oX.x.","X..X...x","X.x...X."],
        ["X.....o.","...o...x","X...o...","..x...o."],
        ["X..o..X.","o..X.x..","X....x.x","..x.X..o"],
        ["X..X..x.","Xo..X.x.","X..x.X..","X.x...X."],
        ["X..o..x.","X....x..","x..X..o.","X..o.X.."]]
    side = [
        ["..x.o..x",".o.x..o.","..x.ox..",".ox...xo"],
        [".+x..ox.","..X.o..o","..xo..x.",".x..o.xo"],
        ["..x..o.+",".x..o.X.","...x.o.+",".ox.o..x"],
        [".o..xo.x",".+x..oxo","..X.o..o",".o.x.o.X"],
        ["..o....+","o...X...","..o...+.",".o...x.."],
        ["..x.o..x","ox...+x.",".x.ox..o","x..o.+x."],
        [".ox.o..x",".o.x.ox.","..x.o.ox",".o.X.o.x"],
        ["..x.o..o",".o.x..o.","..x..o..","..+..o.x"]]
    wood = ["...x..o.",".o..x..o","..o..ox.","...x...o","..x...+.","..o..x.o",".o..x..o",".+..x..."]
    # Open-string lines: degree offsets belong to a five-tone scale, not equal semitone intervals.
    scale = [26,29,31,33,36,38,41,43,45,48,50,53,55,57,60,62,65,67,69,72,74]
    # An explicit rest after each call gives the answering player room to move.
    gestures = [
        [(0,0),(1,3),(2.5,4),(3,5),(5,3),(6,0)],
        [(.5,3),(2,5),(3,4),(4.5,3),(6,1),(7.5,0)],
        [(0,0),(1.5,2),(3,3),(5.5,5),(6.5,4)],
        [(0,0),(2,3),(3,5),(4,3),(5.5,6),(7,5)],
        [(0,0),(2.5,2),(4,3),(7,2)],
        [(.5,0),(1.5,1),(3,3),(4,2),(6,5),(7,4)],
        [(0,0),(1.5,3),(2,5),(3.5,4),(4,3),(5.5,2),(6,3),(7,1)],
        [(0,0),(2,3),(3,2),(5,0),(6.5,3)]]
    variation = [[0,2,0,7,1,2,3,5],[3,5,2,1,7,2,0,4],[2,7,1,3,4,2,5,3],[3,0,6,1,2,6,5,3],
                 [4,7,4,2,7,4,1,3],[5,1,0,2,5,7,2,3],[6,3,0,6,3,1,6,5],[7,0,3,4,2,4,5,0]]
    for b,root in enumerate(roots):
        sec,j = divmod(b,8)
        e = arc[sec]*(1+.055*np.cos(PI*j/2))
        q = (j+int(j>=4))%4
        s.pulse(b,'field',low[sec][q],e*.99,-.11)
        s.pulse(b,'side',side[sec][(j+sec)%4],e*.73,.34,.025)
        if j in (0,4) or sec==6 and j%2==0:
            s.hit(8*b+.056,'deep',e*.83,.04)
        if b%8 in (2,5,6) and sec!=4:
            s.pulse(b,'skin',wood[(b+2)%8],e*.47,-.53,-.064)
        if j%4!=3 or sec==4:
            s.pulse(b,'wood',wood[(j+2*sec)%8],e*.36,-.47,.045)
        if b%4 in (1,3) and sec!=4:
            s.pulse(b,'rim',["..+..o.o",".+.o...+","...o..+."][b%3],e*.19,.55,-.031)
        if j in (3,7):
            p = 6 if j==3 else (4 if sec in [2,5,7] else 5)
            s.flourish(b,p,8-p,(8-p)*(2 if sec!=4 else 1),'side' if j==7 else 'skin',-.20,.64*e)
        if b in (7,23,39,47,55,63):
            s.hit(8*b+7.67,'field',e*.53,.21)
        start = scale.index(root)
        line = gestures[variation[sec][j]]
        for i,(p,degree) in enumerate(line):
            if j==7 and p>=5 or b in (15,33,35,59) and i>2:
                continue
            note = scale[start+degree]
            if note>60:
                note -= 12
            accent = .67 if i==0 else (.56 if p in (3,6) else .36)
            s.pluck(b,p,note,e*accent,-.26,i!=0 and (i+j)%3!=0)
        if j in (1,2,5,6) and sec in (1,2,3,5,6,7):
            response = [0,2,3] if j in (2,6) else [3,1,0]
            for i,d in enumerate(response):
                s.pluck(b,[3.53,5.02,6.47][i],scale[start+5+d],e*[.26,.36,.24][i],.46,i==2)
    # The softer melodic layer alternates between two bowing desks and a single reed.
    for b,p,dur,midi,gain in [
            (0,0,14,38,.30),(2,0,7,36,.23),(3,1,6,33,.25),(4,0,16,38,.24),(6,0,13,31,.30),
            (8,0,12,38,.23),(10,0,13,36,.20),(12,0,22,33,.27),(15,1,8,38,.26),
            (16,0,12,41,.29),(18,0,12,43,.23),(20,0,14,36,.27),(22,0,13,33,.26),
            (24,0,21,38,.31),(27,0,7,36,.24),(28,0,14,38,.34),(30,0,8,43,.27),(31,0,8,33,.30),
            (32,0,16,43,.27),(34,0,8,41,.21),(35,0,9,38,.25),(36,0,14,33,.28),(38,0,14,36,.28),
            (40,0,16,38,.28),(42,0,14,43,.22),(44,0,12,38,.22),(46,0,15,33,.31),
            (48,0,16,38,.33),(50,0,8,41,.28),(51,0,9,43,.30),(52,0,8,36,.26),(53,0,8,33,.30),
            (54,0,17,38,.35),(56,0,14,43,.28),(58,0,13,36,.28),(60,0,15,38,.24),(62,0,14,33,.29)]:
        s.wind(b,p,midi,dur,gain,.07,'bow',2)
    for b,p,key,dur,vol in [
            (2,1,57,4,.21),(2,5,55,3.5,.17),(3,1,50,5,.23),
            (10,3,50,6,.23),(11,2,53,2.8,.21),(11,5,55,8,.21),
            (17,6,60,3,.20),(18,1,57,4,.21),(18,5,55,6,.23),(19,3,50,4,.23),
            (26,1,45,5,.21),(27,0,48,6,.23),(28,0,50,8,.27),
            (32,2,55,7,.30),(33,2,60,4,.24),(33,6,57,5,.27),
            (34,5,53,4,.20),(35,1,50,7,.23),(37,0,45,6,.21),(38,0,48,9,.24),
            (42,4,55,5,.23),(43,2,53,4,.22),(44,0,50,6,.23),
            (49,0,50,7,.28),(50,0,53,5,.24),(50,5,55,7,.27),(51,4,57,4,.27),
            (52,0,60,7,.26),(53,0,57,5,.26),(53,5,50,11,.25),
            (58,2,48,6,.23),(59,2,43,6,.22),(60,0,41,5,.20),(61,0,38,9,.21)]:
        s.wind(b,p,key,dur,vol,.35 if b%3 else -.3,'reed' if b<24 or 32<=b<48 else 'horn',1,.006)
    for b,p,note,gain in [(0,0,50,.25),(7,6,57,.15),(13,3,45,.16),(16,0,53,.21),(22,6,55,.15),
                          (24,0,38,.23),(31,4,45,.16),(36,0,57,.16),(40,0,50,.23),(44,3,62,.15),
                          (48,0,38,.28),(51,4,55,.15),(54,0,50,.19),(58,3,48,.15),(63,6,45,.14)]:
        s.hit(b*8+p,'bell' if note>=50 else 'gong',gain,(-.39 if b%2 else .33),note)
    return s


def host():
    # Six eight-bar spans in a broad 12/8. One drum line carries the dotted pulse,
    # a second answers in groups of two. They meet only at the formation changes.
    C,E,F4,G,B = 36,39,41,43,46
    roots = [C,C,31,31,B,B,C,C, C,C,E,F4,G,G,31,31, C,C,B,B,F4,G,C,C,
             E,E,B,B,31,31,G,G, C,C,E,F4,G,B,C,C, F4,F4,E,C,31,31,C,31]
    arc = [1.02,.95,1.07,.81,1.13,.96]
    s = Take(901728,arc,12,282,roots)
    # Large drums are a second, heavier set of skins. Each player keeps his own attack.
    for i in range(7):
        s.inst.bank['deep',0,i] = s.inst.skin(49.0,1.57)
        s.inst.bank['field',0,i] = s.inst.skin(75.0,1.20)
    left = [
        [[0,6,9],[0,5,9],[0,6],[0,3,8,10]],
        [[0,4,8],[0,6,10],[0,3,7],[0,6,9,11]],
        [[0,3,6,10],[0,5,8,10],[0,3,7,9],[0,4,6,9]],
        [[0,9],[0,5],[0,8],[3,6,10]],
        [[0,3,6,9],[0,2,6,10],[0,4,6,9],[0,3,6,8,10]],
        [[0,6,9],[0,3,8],[0,5,9],[0,6,10]]]
    answer = [
        [[2,5,8,11],[3,4,8,10],[2,4,9,11],[1,5,7,11]],
        [[2,5,7,10],[1,3,6,9,11],[2,5,8,11],[1,4,7,9,10]],
        [[1,2,5,7,9,11],[1,3,5,7,9,11],[2,4,6,8,10],[2,5,7,8,11]],
        [[5,8],[2,7,10],[1,4,6,11],[2,5,8,9]],
        [[1,2,4,5,8,11],[1,3,5,7,9,11],[2,4,5,8,10],[1,2,5,7,9,11]],
        [[1,5,7,10],[2,4,8,11],[2,5,9],[2,4,6,10]]]
    for b,root in enumerate(roots):
        sec,j = divmod(b,8)
        level = arc[sec]*(1+.044*np.sin(j*1.8))
        beat = b*12
        low = left[sec][(j+int(j>=4))%4]
        high = answer[sec][(j+sec)%4]
        for i,p in enumerate(low):
            strike = level*(1.12 if p==0 else (.87 if i%2 else .74))
            s.hit(beat+p,'deep',strike,-.095)
            if p==0 or j%3==2 or sec==4:
                s.hit(beat+p+.112,'field',strike*.78,.30)
            if p==0 and j in (0,4) or p in (3,9) and sec in (2,4):
                s.hit(beat+p-.069,'field',strike*.53,-.39)
        for i,p in enumerate(high):
            gain = level*(.36 if i%2==0 else .61)
            s.hit(beat+p-.026,'field' if (i+j)%3==0 else 'side',gain,-.26 if i%2==0 else .40)
            if j in (2,5) and p in (2,5,8,11):
                s.hit(beat+p+.096,'skin',gain*.58,.61)
        if j in (0,2,6):
            for p in ([2,6,10] if sec%2==0 else [2,5,9,11]):
                s.hit(beat+p+.025,'wood',level*(.25 if p!=6 else .37),-.51)
        if j in (1,3,7):
            steps = 2 if j!=7 else 3
            s.flourish(b,12-steps,steps,steps*2 if j!=1 else 3,'side',.35,level*.60,j==1)
        if j==7:
            s.hit(beat+11.54,'field',level*.50,-.30)
        # Long-bowed open strings and syncopated answering plucks in opposing sections.
        if j%2==0 and roots[b+1]==root:
            s.wind(b,0,root,23.7,level*.40,.07,'bow',3)
        elif not (j%2 and roots[b-1]==root):
            s.wind(b,0,root,11.8,level*.40,.07,'bow',3)
        if (j in (1,2,5,6) and sec!=3) or sec==4:
            for i,p in enumerate(([0,4,8] if j%2 else [0,3,7,10])):
                midi = root+12 if i%2 else root
                s.pluck(b,p,midi,level*(.42 if not i else .33),-.38,i>0)
        if sec in (1,3,5) and j in (0,1,4,5):
            line = [[48,43,51,48],[55,53,51,48],[46,43,41,43],[48,43,46,43]][(j//4)*2+j%2]
            for p,key in zip([0,3,8,10],line):
                s.pluck(b,p,key,level*(.42 if p==0 else .31),.33,False)
    # Three bass-horn statements, two higher answers and a quieter bridge.
    # Relative to the 12-pulse bar, long values carry over the bar line.
    calls = [
        (0,0,36,8,.50),(0,9,43,6,.47),(1,3,48,13,.48),(2,7,43,9,.38),
        (4,0,46,8,.39),(4,9,41,7,.33),(5,4,43,7,.37),(6,0,36,15,.46),
        (8,0,43,9,.36),(8,10,48,8,.37),(9,7,46,5,.35),(10,0,51,9,.36),
        (11,1,53,6,.30),(11,7,51,5,.33),(12,0,43,14,.42),(13,6,36,9,.38),
        (15,4,31,7,.36),(16,0,36,11,.54),(17,0,43,6,.46),(17,6,48,8,.49),
        (18,3,46,8,.42),(19,1,41,7,.37),(19,9,43,5,.37),(20,2,41,6,.39),
        (21,0,43,8,.50),(21,9,48,12,.49),(23,0,36,9,.44),
        (25,3,39,8,.29),(26,1,34,13,.30),(28,4,31,11,.34),(29,10,43,8,.35),
        (30,7,46,8,.36),(31,4,43,8,.42),(32,0,48,16,.55),(33,6,43,5,.42),
        (34,0,51,8,.47),(34,10,53,9,.46),(35,8,48,5,.41),(36,1,43,9,.45),
        (37,0,46,8,.48),(37,9,43,6,.42),(38,3,48,15,.52),(39,7,36,5,.42),
        (40,0,41,10,.38),(41,2,43,5,.38),(41,8,48,7,.42),(42,4,51,7,.40),
        (43,0,48,11,.43),(44,3,43,14,.37),(46,0,36,8,.39),(47,2,31,7,.36)]
    for b,p,key,dur,gain in calls:
        s.wind(b,p,key,dur,gain,-.22 if b%8<4 else .27,'horn',2,.009 if dur>8 else .002)
    for b,p,key,dur,vol in [
            (0,1,43,8,.19),(1,4,55,11,.22),(3,1,43,10,.19),(5,2,46,7,.18),(6,3,43,13,.19),
            (9,4,55,9,.22),(10,2,58,7,.18),(11,6,55,7,.18),(12,0,48,8,.22),(13,0,43,12,.18),
            (16,1,43,11,.25),(17,7,55,8,.23),(18,4,53,8,.21),(20,0,48,9,.24),(21,5,55,14,.24),
            (24,2,51,9,.27),(25,0,55,6,.23),(25,7,53,7,.21),(26,3,46,11,.22),(27,4,48,7,.24),
            (28,2,43,10,.22),(30,4,55,11,.23),(31,3,58,7,.21),(32,1,55,15,.27),
            (33,6,48,5,.24),(34,0,51,8,.20),(35,0,53,8,.22),(36,0,55,9,.22),
            (37,1,53,6,.22),(37,9,55,7,.24),(38,4,60,11,.23),(40,6,53,12,.20),
            (42,0,51,9,.20),(43,1,43,9,.20),(46,1,48,7,.19)]:
        s.wind(b,p,key,dur,vol,.31 if b%8<4 else -.32,'reed',1,.005)
    for b,p,key,gain in [
            (0,0,36,.37),(3,9,43,.19),(6,0,48,.23),(8,0,48,.28),(11,6,53,.15),
            (14,0,43,.22),(15,9,55,.16),(16,0,36,.34),(18,0,46,.22),(20,0,41,.26),
            (22,0,48,.24),(24,0,51,.25),(26,3,46,.19),(28,4,43,.16),(31,6,55,.19),
            (32,0,36,.37),(34,0,51,.27),(36,0,43,.31),(38,0,48,.31),(40,0,41,.26),
            (42,6,51,.18),(44,0,43,.24),(46,0,36,.24),(47,9,43,.15)]:
        s.hit(b*12+p,'bell' if key>=48 else 'gong',gain,-.44 if b%3 else .45,key)
    return s


def circular_filter(y,cut,kind,order=2):
    return filtered(np.r_[y[-SR:],y],cut,kind,order)[SR:]


def court(y,rng,depth):
    # Stereo reflections from two stone walls followed by a frequency-dependent field.
    t = clock(1.86 if depth==0 else 2.53)
    q = np.zeros_like(y)
    direct = y.mean(1)
    for c in range(2):
        wet = np.zeros(len(t),F)
        for lo,hi,rt,level in [(140,810,1.54,.64),(830,3390,1.20,.43),(3500,7800,.76,.15)]:
            z = filtered(rng.standard_normal(len(t), dtype=F),(lo,hi))
            z *= np.exp(-6.908*t/(rt+depth*.38))*np.clip((t-.038)/.057,0,1)
            wet += z*F(level/(np.sum(z*z)**.5))
        for delay,level in [(14,.35),(24,.24),(39,.23),(51,-.2),(69,.17),(94,-.13),(127,.09)]:
            wet[int((delay+rng.uniform(-3,3))*SR/1000)] += level
        a = .66*direct+.34*y[:,1-c]
        conv = signal.oaconvolve(a,wet)
        v = conv[:len(y)]
        v[:len(wet)-1] += conv[len(y):]
        q[:,c] = circular_filter(v,(107,6140),'bandpass')
    return q


def write_mix(s,name):
    OUT.mkdir(exist_ok=True, parents=True)
    full = np.zeros_like(s.stems[0])
    for i,mix in enumerate(s.stems):
        # The rear rank plays into the same room but reaches us through more reflections.
        wet = court(mix,s.rng,i)
        dry = [1,.92,.81][i]
        send = [.14,.19,.30][i]
        full += mix*dry + wet*send
    for c in range(2):
        y = circular_filter(full[:,c],32,'highpass',3)
        y -= .12*circular_filter(y, (128,250),'bandpass',1)
        y += .096*circular_filter(y, (900,3600),'bandpass',1)
        full[:,c] = y
    # Soften the loudest overlapping drum peaks. The envelope looks across the seam.
    meter = pyln.Meter(SR)
    full *= F(10**((-21-meter.integrated_loudness(full))/20))
    peak = maximum_filter1d(np.max(abs(full),axis=1),size=round(.021*SR),mode='wrap')
    gain = np.minimum(1,.61/(peak+1e-6))
    gain = signal.fftconvolve(np.r_[gain[-1500:],gain,gain[:1500]],np.hanning(809)/404,mode='same')[1500:-1500]
    full *= gain[:,None]
    full *= F(10**((-21-meter.integrated_loudness(full))/20))
    # Put the seam just ahead of the first mallet, where both channels are quiet
    # and have little slope. Circular rotation keeps all decays and their phase.
    region = full[-round(.072*SR):-round(.036*SR)]
    costs = np.sum(region[1:]**2 + 25*np.diff(region,axis=0)**2,axis=1)
    full = np.roll(full,round(.072*SR)-1-int(np.argmin(costs)),axis=0)
    # TPDF quantization, no independent edge fade or unused padding in the loop.
    for c in range(2):
        full[:,c] += (s.rng.random(len(full),dtype=F)-s.rng.random(len(full),dtype=F))/65536
    sf.write(OUT/(name+'.wav'),full,SR,subtype="PCM_16")
    y,rate = sf.read(OUT/(name+'.wav'),dtype='float32')
    assert rate==SR and y.shape==full.shape
    true_peak = 0
    for at in range(0,len(y),SR*5):
        part = np.take(y,np.arange(at-32,min(at+SR*5,len(y))+32),axis=0,mode='wrap')
        true_peak = max(true_peak,abs(signal.resample_poly(part,4,1,axis=0)[128:-128]).max())
    def db(x):
        return round(float(20*np.log10(max(abs(x),1e-10))),3)
    def rms(x):
        return db(np.mean(x*x)**.5)
    ends = np.r_[y[-SR:],y[:SR]]
    short = [rms(y[i:i+3*SR]) for i in range(0,len(y)-3*SR,SR)]
    stat = dict(title='短兵相接' if name=='skirmish' else '千军破阵',
                seconds=round(len(y)/SR,6),frames=len(y),rate=rate,channels=2,
                events=s.events,lufs=round(float(meter.integrated_loudness(y)),3),
                true_peak_4x_db=db(true_peak),rms_db=rms(y),first_1s_db=rms(y[:SR]),last_1s_db=rms(y[-SR:]),
                stereo_corr=round(float(np.corrcoef(y.T)[0,1]),4),
                edge_step_db=db(np.max(abs(y[-1]-y[0]))),local_step_p99_db=db(np.quantile(abs(np.diff(ends,axis=0)),.99)),
                rms_3s_min_max_db=[min(short),max(short)])
    print(json.dumps(stat,ensure_ascii=True),flush=True)
    (OUT/(name+'.json')).write_text(json.dumps(stat,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert true_peak<.785 and abs(stat['lufs']+21)<.2 and stat['edge_step_db']<stat['local_step_p99_db']


if __name__=="__main__":
    for title in sys.argv[1:] or ['skirmish','host']:
        print("Rendering",title,flush=True)
        write_mix({"skirmish": skirmish, "host": host}[title](), title)
