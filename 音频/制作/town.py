"""坊巷晨烟 · Morning over the Lanes

An original town cue in 44 freely paced measures. No external sound assets.
Place this file beside cadence.py, then run python town.py. The writing, small
wooden instrument and interpretation are here. Shared instrument models, room,
PCM export, metering and dither live in cadence.py.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time
import numpy as np
from cadence import Band, TAU, at, curve, grid, tail

ROOT = Path(__file__).resolve().parents[1] / "导出预览" / "母带"
LENGTH = 151.20
# Local rubato. Time is continuous across the five scenes. A bar is four beats.
LINES = [ .19, 3.99, 7.64,11.10,14.42,17.95,21.60,25.42,
         28.82,32.08,35.49,38.72,41.89,45.33,48.57,51.89,
         55.70,59.16,62.83,66.49,70.10,73.45,76.71,80.15,
         83.63,86.73,89.78,92.89,95.93,99.08,102.37,105.59,
         108.65,111.64,114.72,117.98,121.24,124.71,128.08,
         131.52,135.17,138.96,142.76,146.68,150.91]


def sec(measure, beat=0):
    return float(np.interp(measure+beat/4, np.arange(len(LINES)), LINES))


def tune(key):
    # Open fifths from D. The third is narrow and the second a little high.
    return key + {2:0, 4:.0391, 6:-.1369, 9:.01955, 11:-.1169}[key % 12]


class Lane(Band):
    def __init__(self, first, end):
        self.origin = max(0,sec(first)-.12)
        super().__init__(min(LENGTH,sec(end)+7.8)-self.origin, 2090829+first*37)
        self.hand = np.random.default_rng(4102+first*67)

    def seat(self, start, *args, **kwargs):
        super().seat(start-self.origin,*args,**kwargs)

    def strings(self, bar, left=(), right=()):
        # The two players have distinct distances from the bridge and touch.
        # Tuples give beat, pitch, strength and optionally ring time in beats,
        # followed by a bend in semitones or 'h' for a natural harmonic.
        g = self.hand
        for player,part in enumerate([left,right]):
            for beat, key, level, *spec in part:
                t = sec(bar, beat)
                ringing = spec[0] if spec else (3.8 if key<56 else 2.84)
                duration = max(.47,sec(bar,beat+ringing)-t)
                accent = spec[1] if len(spec)>1 else 0
                bend = []
                if accent and accent!='h':
                    bend = [(duration*.09,0),(duration*.215,accent*1.04),
                            (duration*.31,accent),(duration*.54,accent*.987)]
                if accent=='h':
                    level *= 1.21
                # The right-hand player moves farther from the bridge under
                # sustained flute phrases and at the quiet end of the cue.
                away = .033 if bar in (1,4,5,9,12,16,17,18,22,25,26,28,31,32,36,37,39,40,41,42,43) else 0.
                pos = (.192 if not player else .144)+g.normal(0,.016)+away
                pan = (-.34 if not player else .32)+g.normal(0,.019)
                # Avoid a sharp foreground pluck on every action in the town.
                amp = level*.001*g.uniform(.92,1.06)*(.88 if not player else .76)
                if key>=62 and accent!='h':
                    amp *= .88
                self.silk(t+g.uniform(-.016,.021),tune(key)+g.normal(0,.008),amp,
                          duration,pan=pan,touch=pos,slide=bend,
                          stop=min(duration*.32,.61),harmonic=accent=='h',
                          room=.32 if not player else .41)

    def warm(self, bar, beat, key, span, level, pan=-.11, center=.5):
        t = sec(bar,beat)
        dur = sec(bar,beat+span)-t
        self.bow(t,tune(key),dur,level*.001,pan,rise=min(1.21,dur*.24),
                 release=min(1.7,dur*.39),count=2,darkness=.18,contour=center)

    def phrase(self, bar, offset, line, strength, vessel=False):
        """Pressure and tonguing are phrased for one uninterrupted breath."""
        when = sec(bar,offset)
        notes = []
        for beat,key,pressure in line:
            t = sec(bar,offset+beat)-when
            pitch = tune(key)-(12 if vessel else 0)
            notes.append((t,pitch,pressure,.079 if not vessel else .109))
        last, key = notes[-1][:2]
        notes.append((last+.41,key-.132,.16,.31))
        self.reed(when,notes,strength*.001,pan=-.158 if vessel else .159,dark=vessel)

    def wood(self, bar, line):
        # Short resonances of two differently sized hollow wooden slabs.
        # Velocity, contact duration and location change with every stroke.
        for beat, size, strength in line:
            g = self.hand
            instant = sec(bar,beat)+g.uniform(-.021,.021)
            f = (367 if size else 518)*g.uniform(.987,1.012)
            t = grid(.37)
            v = np.zeros_like(t)
            for ratio,a,decay in [(1,.85,.043),(1.67,.26,.025),(2.76,.31,.031),
                                 (3.63,.27,.016),(4.9,.16,.019),(6.86,.08,.013)]:
                shape = np.exp(-t/(decay*g.uniform(.82,1.11)))
                v += a*shape*np.sin(TAU*f*ratio*t+g.uniform(-.36,.36))
            v += .174*self.noise(t,214,4800)*np.exp(-t/.009)
            v *= curve(t,0,g.uniform(.0009,.0021))*tail(t,.062)
            self.seat(instant,v,strength*.00143,.32 if size else .42,.35)

    def pot(self, bar, beat, level):
        self.skin(sec(bar,beat)+.015,self.hand.uniform(100.2,105.8),level*.00112,
                  -.26,length=1.63,edge=.72)


# Palette in sounding semitones: D E F-sharp A B, the next octave from 62.
# Three-note turns appear in different contexts. No bars or audio are looped.

def shutters(b):
    """Quiet morning. A single instrument is answered from across the lane."""
    p = b.strings
    p(0,[(0,50,160,5.2),(.19,57,91,4.3),(2.33,62,122,3.7,.12)])
    b.warm(0,.06,45,8.4,67,.19)
    p(1,[(.04,59,110,2.8)],[(2.62,66,72,2.55,'h')])
    b.phrase(1,1.07,[(0,57,.59),(.62,59,.76),(1.64,64,.81),
             (2.38,64,.69),(2.77,62,.62),(3.42,62,.54),(4.74,62,.37)],114,True)
    b.warm(1,3.44,50,8.05,61,-.06,.38)
    p(2,[(.22,50,121),(2.85,54,87,3.38)],[(1.72,69,62,2.71,'h')])
    p(3,[(.04,57,128),(1.08,59,108,2.72,.09),(2.64,54,96)],
      [(.77,64,72,2.39),(3.58,57,60)])
    b.warm(3,.48,47,5.69,59,.17)
    p(4,[(.04,52,126,4.52),(2.06,59,101,2.66)],
      [(1.64,64,69,3.23,'h')])
    b.phrase(4,.37,[(0,62,.62),(.65,64,.69),(.91,66,.73),(1.75,66,.77),
             (2.29,64,.64),(3.48,59,.62),(4.07,62,.73),(5.59,62,.44)],107)
    b.warm(4,2.74,45,7.60,71,-.18,.56)
    p(5,[(.55,57,120,2.93),(2.15,50,136,4.47)],
      [(1.67,69,54,3.13,'h'),(3.52,66,68)])
    p(6,[(.16,62,109,3.75,.18),(2.42,57,88),(3.46,52,103,3.35)],
      [(1.77,64,64,2.11),(2.11,59,57)])
    b.warm(6,1.07,50,7.15,54,.21)
    p(7,[(.05,45,124,5.11),(1.68,57,98),(2.51,59,90)],
      [(.32,64,74,2.5),(2.91,62,89),(3.57,66,82,2.69,'h')])
    b.wood(7,[(2.62,1,40),(3.75,0,33)])


def thresholds(b):
    """The trades begin. The second instrument leaves the downbeats free."""
    p = b.strings
    b.pot(8,.035,74)
    p(8,[(.01,50,150,4.47),(1.66,57,106),(3.09,54,128,2.76)],
      [(.38,62,101),(1.13,66,78,1.86),(2.55,69,73,2.22,'h')])
    b.warm(8,.17,38,7.26,77,.07,.31)
    b.wood(8,[(1.49,1,52),(2.91,0,41),(3.28,1,31)])
    b.phrase(8,2.73,[(0,62,.64),(.4,66,.82),(1.12,69,.84),(1.71,69,.75),
            (2.21,66,.65),(2.71,64,.59),(3.06,66,.76),(4.21,66,.58),
            (4.78,62,.54),(5.24,62,.46)],116)
    p(9,[(.24,47,129,4.19),(1.95,54,105,3.12)],[(3.49,62,81)])
    b.wood(9,[(.92,0,38),(2.58,1,57)])
    b.warm(9,2.99,45,6.82,63,-.21)
    p(10,[(0,52,139,3.64),(2.61,57,94,.93),(3.51,59,84,2.11)],
      [(.12,64,83,2.52),(1.42,69,80,2.5),(1.89,71,57,2.04,'h')])
    b.pot(10,3.44,49)
    p(11,[(.04,50,142,4.16),(2.08,54,82,2.23,2.0)],
      [(.53,66,92,2.26),(1.51,64,85),(2.95,62,117)])
    b.wood(11,[(.33,1,48),(1.82,0,46),(3.52,1,46)])
    b.warm(11,.81,50,8.82,74,.18,.52)
    b.phrase(11,3.35,[(0,59,.54),(.58,62,.65),(1.24,64,.78),
            (2.48,64,.62),(3.21,59,.72),(3.64,57,.69),(4.77,57,.53)],114,True)
    p(12,[(.15,45,120,4.26),(1.44,52,92),(3.23,59,98,2.53,.16)],
      [(.62,69,75,3.19,'h'),(2.53,66,65,2.47)])
    b.wood(12,[(1.69,1,55),(2.47,0,35)])
    p(13,[(.18,47,132,4.03),(2.03,54,110)],[(1.67,62,87),(3.28,59,81)])
    b.warm(13,.58,42,6.30,64,-.15,.38)
    b.pot(13,.18,58)
    p(14,[(.21,50,133,4.24),(1.28,57,112,2.27),(2.94,62,89,2.67)],
      [(.73,66,91,2.49),(2.17,64,69,1.24),(2.66,69,83,2.55,'h')])
    b.wood(14,[(1.03,0,45),(1.53,1,33),(2.42,1,46)])
    b.warm(14,2.76,45,6.88,63,.24,.51)
    p(15,[(.48,54,90,2.56,.19),(2.08,57,112,4.11)],
      [(.03,59,78,2.46),(1.75,62,82,3.17,'h')])


def courtyard(b):
    """At the courtyard gate, two different breaths answer quiet open strings."""
    p = b.strings
    b.warm(16,.03,50,7.48,69,.04,.42)
    p(16,[(.06,50,123,5.47),(.25,57,72,4.18),(3.18,59,101,2.81)],
      [(1.30,66,72,3.42,'h')])
    b.phrase(16,.92,[(0,66,.52),(.73,64,.65),(1.21,62,.72),(2.39,62,.78),
              (3.04,64,.61),(3.38,66,.64),(4.51,66,.46)],103)
    p(17,[(.67,47,118,4.37),(2.52,54,93,3.69)],
      [(3.58,69,69,3.1,'h')])
    b.warm(17,1.66,54,6.90,55,-.19,.49)
    p(18,[(.03,52,135,4.74),(1.59,59,89,3.25,.12)],[(2.45,64,85,3.5)])
    b.phrase(18,.3,[(0,57,.56),(.81,59,.66),(1.36,62,.70),
             (1.77,64,.77),(2.85,64,.67),(3.36,62,.65),
             (4.21,59,.54),(5.03,59,.43)],119,True)
    b.warm(18,2.66,45,8.18,65,.12,.51)
    p(19,[(.46,45,118,5.11),(2.42,52,105,3.49)],[(3.35,62,85)])
    p(20,[(.15,50,113,4.34),(1.73,57,101,3.75),(3.41,59,94,3.61)],
      [(.44,66,64,3.31,'h'),(2.53,64,69)])
    b.warm(20,.88,50,7.83,66,-.16,.55)
    p(21,[(.82,57,102,3.08)],[(.19,64,87,2.51,.11),(1.78,62,81),(2.43,59,83)])
    b.wood(21,[(3.10,1,38),(3.64,0,29)])
    b.phrase(21,2.82,[(0,62,.59),(.61,66,.72),(1.29,69,.77),
             (1.97,69,.66),(2.32,66,.72),(2.89,64,.63),
             (3.21,62,.57),(3.98,62,.43)],105)
    p(22,[(0,47,126,4.33),(1.56,54,100,2.93),(3.51,52,83,2.56)],
      [(.29,59,84,2.74),(2.59,66,66,2.82,'h')])
    b.warm(22,1.24,45,7.72,68,.11)
    p(23,[(.09,45,117,4.33),(2.1,57,100,2.45,2.0)],
      [(1.17,64,71,2.38), (2.98,69,76,2.03), (3.56,66,91,2.13)])
    b.wood(23,[(1.36,1,46),(2.66,0,46),(3.52,1,32)])
    b.pot(23,3.05,48)


def market(b):
    """More footsteps implied in the music. No diegetic sounds or drum loop."""
    p = b.strings
    p(24,[(.02,50,147,4.6),(1.56,57,104,2.34),(2.98,54,112,2.2)],
      [(.35,62,93,2.74),(1.08,66,76,2.21),(2.37,69,81,2.18)])
    b.pot(24,.024,69)
    b.warm(24,.02,38,7.42,71,-.07,.56)
    b.wood(24,[(.93,0,50),(2.42,1,64),(3.51,0,43)])
    p(25,[(0,47,117,3.85),(1.73,54,97),(3.61,57,84,2.27)],
      [(.31,59,91,2.5),(2.57,66,83,2.24,'h')])
    b.phrase(25,.36,[(0,64,.58),(.62,66,.75),(.89,69,.81),(1.81,69,.77),
            (2.11,71,.68),(2.56,69,.79),(3.18,66,.67),(4.1,66,.51),
            (4.78,64,.64),(5.31,62,.63),(6.43,62,.43)],113)
    b.wood(25,[(1.55,1,52),(3.01,0,40),(3.28,0,26)])
    b.warm(25,3.15,45,6.3,69,.12,.56)
    p(26,[(.16,52,129,3.52),(1.68,59,94,2.29),(3.05,57,110,3.21)],
      [(1.07,64,77,2.92),(3.64,62,71,2.21)])
    b.pot(26,1.63,60)
    b.wood(26,[(.31,1,46),(2.49,0,53)])
    p(27,[(.17,50,139,3.92),(2.15,57,112,2.46,.1)],
      [(.13,66,81,2.52),(1.22,64,87,2.8),(2.64,59,77,2.15),(3.46,62,87,2.26)])
    b.warm(27,.08,50,6.49,62,.18)
    b.wood(27,[(1.31,1,63),(2.94,1,47),(3.45,0,40)])
    p(28,[(.03,54,130,3.74),(1.63,59,99,2.35),(3.06,54,89,2.62)],
      [(.48,66,83,2.28),(2.11,71,61,2.73,'h')])
    b.phrase(28,1.23,[(0,59,.6),(.41,62,.73),(1.27,64,.76),(2.25,64,.66),
              (2.77,62,.58),(3.42,57,.61),(4.23,57,.41)],114,True)
    b.pot(28,2.98,60)
    b.wood(28,[(.64,0,46),(2.10,1,56)])
    b.warm(28,2.24,47,6.91,64,-.18,.45)
    p(29,[(.26,52,123,4.08),(2.59,59,97,2.28)],
      [(.82,64,73,2.6),(1.08,69,62,2.56,'h'),(3.41,66,83,2.53)])
    b.wood(29,[(.98,1,53),(1.52,0,45),(3.63,1,58)])
    p(30,[(0,45,134,4.22),(1.54,52,102,2.95),(3.07,57,104,2.64)],
      [(.57,64,93,2.43),(2.29,59,84,1.48),(2.79,62,97,2.78,.13)])
    b.warm(30,.34,45,6.21,61,.22)
    b.pot(30,.06,58)
    p(31,[(.01,50,141,4.39),(1.72,54,94,2.59),(3.54,57,85,2.41)],
      [(.15,57,84,2.34),(.94,62,89,2.21),(2.52,66,81,2.32,'h')])
    b.wood(31,[(.43,0,50),(1.83,1,57),(3.34,0,39)])
    b.phrase(31,.87,[(0,66,.62),(.78,69,.76),(1.59,69,.74),
             (1.99,66,.71),(2.58,64,.68),(3.43,66,.77),(4.49,66,.57),
             (5.18,62,.62),(6.36,62,.43)],109)
    b.warm(31,2.37,50,7.08,67,-.13)
    p(32,[(.02,47,136,4.2),(2.03,54,100,2.49)],
      [(1.27,59,88,2.47),(3.13,66,69,2.24)])
    b.wood(32,[(.95,1,48),(2.58,0,39)])
    b.pot(32,3.46,47)
    p(33,[(.02,52,123,3.53),(1.62,59,89,3.17,.18),(3.31,57,84,2.87)],
      [(.71,64,95,3.12),(2.13,69,64,2.66,'h')])
    b.warm(33,1.2,45,7.21,68,.16,.38)
    b.wood(33,[(.72,1,53),(1.48,0,45),(3.32,1,43)])
    p(34,[(.15,45,125,4.74),(1.85,52,93,2.75)],
      [(.55,57,88,2.88),(2.62,64,94,2.01),(3.14,66,84,2.34)])
    b.pot(34,.21,48)
    b.wood(34,[(1.66,0,40),(3.11,1,33)])
    p(35,[(0,50,137,4.62),(.19,57,88,4.01),(2.59,62,110,3.47,.11)],
      [(1.13,69,63,2.76,'h'),(3.60,66,65,3.28,'h')])
    b.warm(35,.08,50,6.35,58,-.21)


def awning(b):
    """The rising turn returns at a distance and dissolves under an awning."""
    p = b.strings
    p(36,[(.67,54,106,3.78),(2.16,57,115,3.01)])
    b.warm(36,.57,47,7.20,66,.15,.47)
    b.phrase(36,1.31,[(0,57,.56),(.67,59,.68),(1.46,64,.77),
          (2.63,64,.69),(3.01,62,.61),(3.79,66,.67),
          (4.28,64,.64),(5.49,64,.42)],107,True)
    p(37,[(.04,52,133,4.17),(1.86,59,98,3.63)],[(2.51,69,71,2.81,'h')])
    p(38,[(.06,45,129,4.76),(2.58,52,101,2.87)],
      [(.87,57,93,2.99),(1.87,62,84,2.49),(3.47,59,78,2.63)])
    b.warm(38,.13,45,7.48,64,-.07,.58)
    p(39,[(.17,50,132,4.93),(1.72,57,85,2.58),(3.41,54,98,3.12)],
       [(2.52,64,72,2.42)])
    b.phrase(39,.79,[(0,62,.52),(.69,64,.64),(1.08,66,.75),(2.13,66,.73),
                    (2.66,64,.68),(3.47,62,.62),(4.72,62,.46)],103)
    b.warm(39,2.1,50,7.26,62,.19,.44)
    p(40,[(.23,47,117,4.33),(2.17,54,84,2.64,.19)],
      [(1.35,62,85,3.53,'h'),(3.20,59,74,3.57)])
    p(41,[(.21,52,116,3.23),(2.17,57,98,3.62)],[(.97,64,77,3.22),(2.75,62,76,2.92)])
    b.warm(41,.13,45,6.83,58,-.13,.46)
    b.warm(42,.04,50,5.48,54,.12,.31)
    p(42,[(.07,50,126,5.88),(.30,57,75,4.57),(2.65,62,100,4.43,.13)],
      [(1.67,66,60,3.95,'h')])
    p(43,[(.26,50,87,3.63)],[(.57,62,50,3.36,'h')])


def perform(section):
    fn, begin, end = section
    b = Lane(begin,end)
    fn(b)
    print(fn.__name__, 'ready', flush=True)
    return b


def render():
    # Independent performance seeds and fixed summation order make the render
    # reproducible regardless of CPU scheduling. No temporary stems needed.
    score = [(shutters,0,8),(thresholds,8,16),(courtyard,16,24),
             (market,24,36),(awning,36,44)]
    mix = Band(LENGTH,2091226)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for b in pool.map(perform,score):
            start = at(b.origin)
            n = min(len(b.direct),len(mix.direct)-start)
            mix.direct[start:start+n] += b.direct[:n]
            mix.send[start:start+n] += b.send[:n]
    del b
    stats = mix.render('town')
    (ROOT/'town.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')


if __name__ == '__main__':
    t0 = time.monotonic()
    render()
    print('Rendered in %.2f s' % (time.monotonic()-t0))
