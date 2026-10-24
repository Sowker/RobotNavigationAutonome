# -*- coding: utf-8 -*-

import math
import warnings
import Robot as rob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
import Timer as tmr
import Potential

warnings.filterwarnings("ignore", category=RuntimeWarning)   # log10(0) dans Potential

# ============================ PARAMETRES ====================================
DIFFICULTY = 3        # 1, 2 ou 3
RANDOM = False        # True pour les scénarios de validation
SEED = None           # entier pour rejouer un scénario aléatoire, None sinon

# robot
x0 = -20.0
y0 = -20.0
theta0 = np.pi/4.0

# ---- Mission 1 ----
F_SOURCE = 313.2      # pic de la gaussienne 1 (vraie source)
F_TOL = 0.1           # validation à l'arrivée : f >= F_SOURCE - F_TOL
F_DECOY_LIMIT = F_SOURCE - 1.0   # pic prévu en dessous -> leurre
F_MIN_VALID = -9.0    # f <= -10 : zone saturée, mesure inutilisable
H = 1.0               # taille du motif de mesure (m)
RES_TOL = 0.02        # résidu max accepté pour valider le modèle quadratique
EXPLAINED_TOL = 0.1   # |mesure - modèle d'un leurre| pour dire "expliqué"
UPHILL_STEP = 3.0     # pas de montée si le modèle est invalide (zone mixte)
MAX_FITS = 40
MAP_MIN, MAP_MAX = -24.0, 24.0
SAMPLE_STEP = 8.0

# ---- Mission 2 ----
RUN_MISSION2 = True
F_CONTOUR = None      # niveau du contour ; None -> choisi automatiquement (voir R_DESIRED)
R_DESIRED = 15.0      # rayon visé du contour (m) en mode automatique, limité par la carte
V_FOLLOW = 1.5        # vitesse de suivi (m/s)
WN, ZETA = 1.2, 0.8   # dynamique visée de la régulation de contour
OMEGA_MAX = 2.0       # saturation de la vitesse de rotation (rad/s)
SEEK_ANGLE = 0.0      # direction de recherche du contour depuis la source (rad)
CLOSE_DIST = 0.5      # distance au point de départ pour déclarer le contour fermé (m)
SAMPLE_DS = 0.25      # espacement des points mémorisés du contour (m)
MAX_LENGTH = 400.0    # longueur max d'un contour avant abandon (m)
CTRL_PERIOD = 0.05

C_MODEL = 1.0/(2.0*math.log(10.0))

# ============================ COMMANDE EN CASCADE ===========================
kpPos = 0.8
positionCtrlPeriod = 0.2
timerPositionCtrl = tmr.Timer(positionCtrlPeriod)

kpOrient = 2.5
orientationCtrlPeriod = 0.05
timerOrientationCtrl = tmr.Timer(orientationCtrlPeriod)

VMAX = 3.0
epsilonWP = 0.2

# ============================ INITIALISATION ================================
if SEED is not None:
    np.random.seed(SEED)

robot = rob.Robot(x0, y0, theta0)
pot = Potential.Potential(difficulty=DIFFICULTY, random=RANDOM)
WPManager = rob.WPManager([[x0, y0]], epsilonWP)

t0, tf, dt = 0.0, 1500.0, 0.01
simu = rob.RobotSimulation(robot, t0, tf, dt)

Vr, thetar, omegar = 0.0, theta0, 0.0


def wrapAngle(a):
    return math.atan2(math.sin(a), math.cos(a))


def clipToMap(x, y):
    return (min(max(x, pot.xmin), pot.xmax), min(max(y, pot.ymin), pot.ymax))


# ============================ MISSION 1 : OUTILS ============================
def fitQuadratic(pts):
    """pts = liste de (x,y,f). Renvoie (modèle, résidu max). modèle = (xc, yc, c[6])."""
    P = np.array(pts)
    xc, yc = P[:, 0].mean(), P[:, 1].mean()
    u, v, f = P[:, 0] - xc, P[:, 1] - yc, P[:, 2]
    Phi = np.column_stack([np.ones_like(u), u, v, u**2, u*v, v**2])
    c = np.linalg.lstsq(Phi, f, rcond=None)[0]
    return (xc, yc, c), np.max(np.abs(Phi @ c - f))


def modelValue(model, x, y):
    xc, yc, c = model
    u, v = x - xc, y - yc
    return c[0] + c[1]*u + c[2]*v + c[3]*u*u + c[4]*u*v + c[5]*v*v


def modelPeak(model):
    """Renvoie (x*, y*, niveau) si le modèle admet un maximum, sinon None."""
    xc, yc, c = model
    Hm = np.array([[2*c[3], c[4]], [c[4], 2*c[5]]])
    if not (Hm[0, 0] < 0 and np.linalg.det(Hm) > 1e-9):
        return None
    u, v = -np.linalg.solve(Hm, np.array([c[1], c[2]]))
    x, y = xc + u, yc + v
    return x, y, modelValue(model, x, y)


# ============================ MISSION 1 : machine à états ===================
SAMPLE, FIT, GOTO, DONE = 0, 1, 2, 3
OFFSETS = [(0, 0), (H, 0), (H, H), (0, H), (-H, 0), (-H, -H), (0, -H)]


class Mission:
    def __init__(self, xstart, ystart):
        self.decoys = []          # modèles des leurres (maxima locaux) identifiés
        self.decoyPeaks = []      # (x, y, niveau) de ces leurres
        self.nFits = 0
        self.fitCenters = []
        self.samples = []
        self.found = None
        self.candidates = [(x, y)
                           for x in np.arange(MAP_MIN, MAP_MAX + 1e-6, SAMPLE_STEP)
                           for y in np.arange(MAP_MIN, MAP_MAX + 1e-6, SAMPLE_STEP)]
        self.startFit(xstart, ystart)

    def startFit(self, x, y):
        self.nFits += 1
        if self.nFits > MAX_FITS:
            print("Echec : trop de fits")
            self.phase = DONE
            self.target = (x, y)
            return
        self.phase = FIT
        self.center = (x, y)
        self.fitCenters.append((x, y))
        self.targets = [clipToMap(x + dx, y + dy) for dx, dy in OFFSETS]
        self.idx = 0
        self.pts = []
        self.target = self.targets[0]

    def nextSample(self, x, y):
        if not self.candidates:
            print("Echec : plus de point d'échantillonnage")
            self.phase = DONE
            self.target = (x, y)
            return
        d = [math.hypot(cx - x, cy - y) for cx, cy in self.candidates]
        self.target = self.candidates.pop(int(np.argmin(d)))
        self.phase = SAMPLE

    def isExplained(self, x, y, f):
        return any(abs(modelValue(m, x, y) - f) < EXPLAINED_TOL for m in self.decoys)

    def onArrival(self, x, y, f, t):
        if self.phase == SAMPLE:
            self.samples.append((x, y))
            if f <= F_MIN_VALID or self.isExplained(x, y, f):
                self.nextSample(x, y)
            else:
                self.startFit(x, y)

        elif self.phase == FIT:
            self.pts.append((x, y, f))
            self.idx += 1
            if self.idx < len(self.targets):
                self.target = self.targets[self.idx]
            else:
                self.analyse(x, y, t)

        elif self.phase == GOTO:
            if f >= F_SOURCE - F_TOL:
                self.found = (x, y, f)
                print("t=%.1fs  SOURCE LOCALISEE en (%.2f, %.2f), niveau = %.2f"
                      % (t, x, y, f))
                self.phase = DONE
                self.target = (x, y)
            else:
                print("t=%.1fs  niveau %.2f insuffisant à l'arrivée -> nouveau fit" % (t, f))
                self.startFit(x, y)

    def analyse(self, x, y, t):
        if min(p[2] for p in self.pts) <= F_MIN_VALID:
            print("t=%.1fs  mesures saturées -> exploration" % t)
            self.nextSample(x, y)
            return

        model, res = fitQuadratic(self.pts)
        peak = modelPeak(model) if res < RES_TOL else None

        if peak is None:
            g = np.array([model[2][1], model[2][2]])
            n = np.linalg.norm(g)
            print("t=%.1fs  modèle invalide (résidu %.3f) -> pas de montée" % (t, res))
            if n < 1e-6:
                self.nextSample(x, y)
                return
            cx, cy = self.center
            self.target = clipToMap(cx + UPHILL_STEP*g[0]/n, cy + UPHILL_STEP*g[1]/n)
            self.phase = GOTO
            return

        xp, yp, A = peak
        outside = not (pot.xmin - 5 < xp < pot.xmax + 5 and pot.ymin - 5 < yp < pot.ymax + 5)
        if A < F_DECOY_LIMIT or outside:
            print("t=%.1fs  leurre : pic prévu en (%.2f, %.2f), niveau %.2f -> exploration"
                  % (t, xp, yp, A))
            self.decoys.append(model)
            self.decoyPeaks.append((xp, yp, A))
            self.nextSample(x, y)
        else:
            print("t=%.1fs  candidat : pic prévu en (%.2f, %.2f), niveau %.2f"
                  % (t, xp, yp, A))
            self.target = clipToMap(xp, yp)
            self.phase = GOTO


# ============================ MISSION 2 : suivi d'isocontour ================
C_GOTO, C_SEEK, C_ALIGN, C_FOLLOW, C_DONE = 0, 1, 2, 3, 4


def autoContourLevel(xs, ys):
    """Niveau tel que le contour de la source 1 seule ait un rayon ~R_DESIRED (borné par la carte)."""
    dmin = min(pot.xmax - abs(xs), pot.ymax - abs(ys)) - 2.0
    r = max(6.0, min(R_DESIRED, dmin))
    return F_SOURCE - C_MODEL*r*r


def pointSegmentDistances(P, verts_list):
    """Distance de chaque point de P (N,2) au polygone/polylignes verts_list."""
    best = np.full(len(P), np.inf)
    for V in verts_list:
        A, B = V[:-1], V[1:]
        AB = B - A
        L2 = np.maximum(np.sum(AB**2, axis=1), 1e-12)
        for k in range(len(P)):
            t_ = np.clip(np.sum((P[k] - A)*AB, axis=1)/L2, 0.0, 1.0)
            proj = A + t_[:, None]*AB
            best[k] = min(best[k], np.min(np.hypot(*(P[k] - proj).T)))
    return best


class ContourMission:
    def __init__(self, xs, ys, decoyPeaks, f0):
        self.f0 = f0
        self.decoyPeaks = list(decoyPeaks)
        self.contours = []        # liste de tableaux (N,2) : contours fermés mesurés
        self.centers = []         # centres des nuages traités
        self.finished = False
        self.mode = 'wp'          # 'wp' : navigation par WP / 'direct' : (V, omega) imposés
        self.target = (xs, ys)
        self.cmd = (0.0, 0.0)
        self.beginJob(xs, ys, F_SOURCE, goto=False)

    def beginJob(self, cx, cy, peakLevel, goto):
        self.center = (cx, cy)
        self.centers.append((cx, cy))
        # gains calculés à partir du gradient attendu sur le contour : |grad f| ~ 2 sqrt(c (A - f0))
        g0 = max(2.0*math.sqrt(C_MODEL*max(peakLevel - self.f0, 1.0)), 1.0)
        self.Kp = WN**2/(g0*V_FOLLOW)
        self.Kd = 2*ZETA*WN/(g0*V_FOLLOW)
        self.phase = C_GOTO if goto else C_SEEK
        print("Contour à f0 = %.1f autour de (%.1f, %.1f)  [Kp=%.3f Kd=%.3f]"
              % (self.f0, cx, cy, self.Kp, self.Kd))

    def step(self, t, robot, f):
        x, y = robot.x, robot.y
        cx, cy = self.center

        if self.phase == C_GOTO:
            self.mode, self.target = 'wp', (cx, cy)
            if math.hypot(x - cx, y - cy) < epsilonWP:
                if f <= self.f0:
                    print("  nuage trop faible pour ce niveau : ignoré")
                    self.finishJob(None)
                else:
                    self.phase = C_SEEK

        elif self.phase == C_SEEK:
            self.mode = 'wp'
            self.target = (cx + 100.0*math.cos(SEEK_ANGLE), cy + 100.0*math.sin(SEEK_ANGLE))
            if f <= self.f0:
                self.phase = C_ALIGN
                self.mode, self.cmd = 'direct', (0.0, 0.0)

        elif self.phase == C_ALIGN:
            self.mode = 'direct'
            psi = math.atan2(y - cy, x - cx) + math.pi/2.0   # tangente, sens trigonométrique
            err = wrapAngle(psi - robot.theta)
            if abs(err) < 0.05:
                self.phase = C_FOLLOW
                self.startPos, self.thetaStart = (x, y), robot.theta
                self.pts = [(x, y)]
                self.lastPt, self.length = (x, y), 0.0
                self.fLast, self.tLast = f, t
                self.ctrlTimer = tmr.Timer(CTRL_PERIOD, t)
                self.cmd = (V_FOLLOW, 0.0)
            else:
                self.cmd = (0.0, max(-OMEGA_MAX, min(OMEGA_MAX, kpOrient*err)))

        elif self.phase == C_FOLLOW:
            self.mode = 'direct'
            d = math.hypot(x - self.lastPt[0], y - self.lastPt[1])
            if d >= SAMPLE_DS:
                self.length += d
                self.pts.append((x, y))
                self.lastPt = (x, y)

            if self.ctrlTimer.isEllapsed(t):
                fdot = (f - self.fLast)/(t - self.tLast)
                self.fLast, self.tLast = f, t
                w = self.Kp*(self.f0 - f) - self.Kd*fdot
                self.cmd = (V_FOLLOW, max(-OMEGA_MAX, min(OMEGA_MAX, w)))

            closed = (self.length > 5.0
                      and math.hypot(x - self.startPos[0], y - self.startPos[1]) < CLOSE_DIST
                      and abs(robot.theta - self.thetaStart) > 1.5*math.pi)
            if closed:
                self.finishJob(np.array(self.pts + [self.pts[0]]))
            elif self.length > MAX_LENGTH:
                print("  contour non fermé après %.0f m : abandon" % self.length)
                self.finishJob(np.array(self.pts))

    def finishJob(self, contour):
        if contour is not None:
            self.contours.append(contour)
            per = np.sum(np.hypot(*np.diff(contour, axis=0).T))
            xx, yy = contour[:, 0], contour[:, 1]
            area = 0.5*abs(np.sum(xx[:-1]*yy[1:] - xx[1:]*yy[:-1]))
            print("  contour fermé : périmètre %.1f m, aire %.1f m², x∈[%.1f, %.1f], y∈[%.1f, %.1f]"
                  % (per, area, xx.min(), xx.max(), yy.min(), yy.max()))

        # autre nuage séparé ? (maximum local repéré dont le pic dépasse f0 et hors des contours faits)
        for (xp, yp, A) in self.decoyPeaks:
            if A <= self.f0 + 2.0:
                continue
            if any(math.hypot(xp - c[0], yp - c[1]) < 2.0 for c in self.centers):
                continue
            if any(Path(c).contains_point((xp, yp)) for c in self.contours):
                continue
            print("Nuage séparé détecté (pic %.1f en (%.1f, %.1f))" % (A, xp, yp))
            self.beginJob(xp, yp, A, goto=True)
            return

        self.phase = C_DONE
        self.finished = True
        self.mode, self.cmd = 'direct', (0.0, 0.0)


# ============================ BOUCLE DE SIMULATION ==========================
mission = Mission(x0, y0)
contour = None
stage = 1
WPManager.xr, WPManager.yr = mission.target

for t in simu.t:

    posTick = timerPositionCtrl.isEllapsed(t)
    oriTick = timerOrientationCtrl.isEllapsed(t)
    f_now = float(pot.value([robot.x, robot.y]))      # mesure du capteur

    # ---------------- logique de mission ----------------
    if stage == 1:
        if posTick:
            if mission.phase != DONE and WPManager.distanceToCurrentWP(robot.x, robot.y) < epsilonWP:
                mission.onArrival(robot.x, robot.y, f_now, t)
            if mission.phase == DONE:
                if mission.found is None or not RUN_MISSION2:
                    break
                xs, ys, _ = mission.found
                f0 = F_CONTOUR if F_CONTOUR is not None else autoContourLevel(xs, ys)
                print("--- Mission 2 : suivi du contour f = %.1f ---" % f0)
                contour = ContourMission(xs, ys, mission.decoyPeaks, f0)
                stage = 2
                tMission2 = t

    if stage == 2:
        contour.step(t, robot, f_now)
        if contour.finished:
            break

    # ---------------- commande ----------------
    if stage == 1:
        wpMode, target = True, mission.target
    else:
        wpMode, target = (contour.mode == 'wp'), contour.target

    if wpMode:
        WPManager.xr, WPManager.yr = target
        if posTick:
            ex = WPManager.xr - robot.x
            ey = WPManager.yr - robot.y
            thetar = math.atan2(ey, ex)
            if math.fabs(robot.theta - thetar) > math.pi:
                thetar = thetar + math.copysign(2*math.pi, robot.theta)
            dist = math.sqrt(ex**2 + ey**2)
            Vr = min(kpPos*dist, VMAX)
            Vr *= max(0.0, math.cos(thetar - robot.theta))
        if oriTick:
            omegar = kpOrient*(thetar - robot.theta)
    else:
        WPManager.xr, WPManager.yr = np.nan, np.nan
        Vr, omegar = contour.cmd

    robot.setV(Vr)
    robot.setOmega(omegar)
    robot.integrateMotion(dt)

    simu.addData(robot, WPManager, Vr, thetar, omegar, f_now)

# end of loop on simulation time

# ============================ RESULTATS =====================================
n = simu.currentIndex
dx = np.diff(simu.x[:n])
dy = np.diff(simu.y[:n])
dists = np.hypot(dx, dy)
print("Durée : %.1f s  |  distance totale : %.1f m  |  fits : %d  |  leurres : %d"
      % (simu.t[max(n-1, 0)], np.nansum(dists), mission.nFits, len(mission.decoys)))
if mission.found is None:
    print("Source NON trouvée")
elif stage == 2:
    i2 = int(round(tMission2/dt))
    print("Mission 1 : %.1f m  |  Mission 2 : %.1f m" % (np.nansum(dists[:i2]), np.nansum(dists[i2:])))
    if not contour.finished:
        print("Mission 2 NON terminée")
simu.theta[n:] = np.nan

# ============================ AFFICHAGE =====================================
plt.close("all")

fig, ax = simu.plotXY(1)
pot.plot(noFigure=None, fig=fig, ax=ax)
ax.plot(simu.x, simu.y, color='r', lw=1, label='trajet')
if mission.fitCenters:
    a = np.array(mission.fitCenters)
    ax.plot(a[:, 0], a[:, 1], 'k+', markersize=10, label='fits')
if mission.decoyPeaks:
    a = np.array(mission.decoyPeaks)
    ax.plot(a[:, 0], a[:, 1], 'mx', markersize=10, label='leurres')
if mission.found:
    ax.plot(mission.found[0], mission.found[1], 'b*', markersize=14, label='source')

if stage == 2 and contour.contours:
    for k, c in enumerate(contour.contours):
        ax.plot(c[:, 0], c[:, 1], 'o', color='lime', markersize=2,
                label='contour mesuré' if k == 0 else None)
    # contour réel (vérification) et écart
    gx, gy = np.mgrid[pot.xmin:pot.xmax + 1e-6:0.1, pot.ymin:pot.ymax + 1e-6:0.1]
    Z = pot.value(np.dstack((gx, gy)))
    cs = ax.contour(gx, gy, Z, [contour.f0], colors='k', linestyles='--', linewidths=1)
    try:
        segs = [np.asarray(s) for s in cs.allsegs[0] if len(s) > 1]
    except Exception:
        segs = []
    if segs:
        allpts = np.vstack(contour.contours)
        inside = (np.abs(allpts[:, 0]) < pot.xmax) & (np.abs(allpts[:, 1]) < pot.ymax)
        dev = pointSegmentDistances(allpts[inside], segs)
        print("Ecart au contour réel (f=%.1f) : moyen %.3f m, max %.3f m"
              % (contour.f0, dev.mean(), dev.max()))
    ax.plot([], [], 'k--', label='contour réel')
ax.legend(loc='lower right', fontsize=8)

simu.plotXYTheta(2)
simu.plotVOmega(3)
simu.plotPotential(4)

plt.show()