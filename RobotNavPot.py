# -*- coding: utf-8 -*-
"""
Way Point navigtion

(c) S. Bertrand
"""

import math
import Robot as rob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import Timer as tmr
import Potential

# robot
x0 = -20.0
y0 = -20.0
theta0 = np.pi / 4.0
robot = rob.Robot(x0, y0, theta0)


# potential
pot = Potential.Potential(difficulty=3, random=True)


# position control loop: gain and timer
kpPos = 0.8
positionCtrlPeriod = 0.2  # 0.01
timerPositionCtrl = tmr.Timer(positionCtrlPeriod)

# orientation control loop: gain and timer
kpOrient = 2.5
orientationCtrlPeriod = 0.05  # 0.01
timerOrientationCtrl = tmr.Timer(orientationCtrlPeriod)


# list of way points list of [x coord, y coord]
WPlist = [[x0, y0]]
# threshold for change to next WP
epsilonWP = 0.05
# init WPManager
WPManager = rob.WPManager(WPlist, epsilonWP)


# duration of scenario and time step for numerical integration
t0 = 0.0
tf = 1500.0
dt = 0.01
simu = rob.RobotSimulation(robot, t0, tf, dt)


# initialize control inputs
Vr = 0.0
thetar = 0.0
omegar = 0.0

firstIter = True


# suivi du contour
fSeuil = 240.0       # niveau du contour
Vcontour = 1.0       # vitesse pendant l'approche, le tour et les allers vers les coins (m/s)
kpContour = 0.06     # gain sur l'ecart f - fSeuil
kdContour = 0.08     # gain sur df/dt
distEloigne = 5.0    # le robot doit d'abord s'eloigner du point d'entree (m)
distFinTour = 1.5    # fin du tour quand il revient a cette distance (m)
tolContour = 3.0     # ecart max |f - fSeuil| pour enregistrer un point du contour

# decoupage du contour en arcs
nFenetre = 10        # fenetre de points pour mesurer la variation de cap
seuilVirage = 0.3    # baisse de cap (rad) qui signale un virage a droite
nbPtsMin = 50        # arcs plus courts ignores
tolDisque = 2.0      # marge (m) : un point du contour a plus de tolDisque a l'interieur du cercle l'invalide

# finition : recherche pas a pas autour du centre estime
pas = 1.0            # pas initial de la recherche (m)
pasMin = 0.1         # la recherche s'arrete quand le pas devient plus petit (m)

# verification des coins
coins = [[-25.0, 25.0], [25.0, 25.0], [25.0, -25.0]]


# donnees de la mission
phase = 0
fPrev = 0.0
eloigne = False
dedans = pot.value([x0, y0]) >= fSeuil
contourX = []
contourY = []
contourTheta = []
xMeil, yMeil, fMeil = 0.0, 0.0, 0.0  # meilleur point mesure pendant la recherche pas a pas
voisins = [] # voisins restant a mesurer autour du meilleur point
ameliore = False # un voisin meilleur a ete trouve
xEntree, yEntree = x0, y0  # point d'entree du tour en cours
xDepart, yDepart = math.inf, math.inf  # point de depart vers un coin
coinFait = [False] * len(coins)
dCoinPrec = [None] * len(coins)
approcheCoin = [False] * len(coins)
tourInitial = None # tour du nuage initial mis de cote pendant le tour d'une source de coin
xSourceCoin, ySourceCoin, RsourceCoin = 0.0, 0.0, 0.0  # plus grand cercle trouve parmi les sources de coin


# centre et rayon du plus grand cercle valide parmi les arcs du contour
def plusGrandCercle(contourX, contourY, contourTheta):
    # virages : le cap diminue sur la fenetre (virage a droite)
    N = len(contourX)
    contourTheta = np.unwrap(contourTheta)  # le cap peut avoir fait des tours complets pendant un aller-retour au coin
    virage = [False] * N
    for k in range(nFenetre, N):
        if contourTheta[k] - contourTheta[k - nFenetre] < -seuilVirage:
            for j in range(k - nFenetre, k + 1):
                virage[j] = True

    # arcs : suites de points hors des virages
    arcs = []
    arc = []
    for k in range(N):
        if virage[k]:
            arcs.append(arc)
            arc = []
        else:
            arc.append(k)
    arcs.append(arc)

    # cercle x^2 + y^2 + D x + E y + F = 0 sur chaque arc, on garde le plus grand rayon
    # parmi les cercles valides : le disque d'une source est entierement dans le nuage,
    # donc aucun point du contour ne doit etre a l'interieur du cercle
    Xall = np.array(contourX)
    Yall = np.array(contourY)
    Rmax = 0.0
    xc, yc = 0.0, 0.0
    for arc in arcs:
        if len(arc) >= nbPtsMin:
            X = Xall[arc]
            Y = Yall[arc]
            M = np.column_stack([X, Y, np.ones_like(X)])
            D, E, F = np.linalg.lstsq(M, -(X**2 + Y**2), rcond=None)[0]
            R = math.sqrt(D**2 / 4 + E**2 / 4 - F)
            dMin = np.min(np.hypot(Xall + D / 2, Yall + E / 2))  # plus petite distance d'un point du contour au centre
            if dMin > R - tolDisque and R > Rmax:
                Rmax = R
                xc = -D / 2
                yc = -E / 2
    return xc, yc, Rmax


def allerVers(xw, yw):
    WPManager.WPList = [[xw, yw]]
    WPManager.switchToNextWP()


# quitte le contour vers le coin i (sauf s'il n'y a pas la place pour une source plus grande pres du coin)
def partirVersCoin(i):
    global xDepart, yDepart, Rarret, sorti, phase
    coinFait[i] = True
    Rarret = plusGrandCercle(contourX, contourY, contourTheta)[2]
    if math.hypot(coins[i][0] - robot.x, coins[i][1] - robot.y) < max(Rarret, distFinTour):
        return  # coin deja a moins de Rarret : on reste sur le contour
    xDepart, yDepart = robot.x, robot.y
    sorti = False
    allerVers(coins[i][0], coins[i][1])
    phase = 2


# les 4 voisins d'un point a la distance p
def voisinsDe(x, y, p):
    return [[x + p, y], [x, y + p], [x - p, y], [x, y - p]]


# loop on simulation time
for t in simu.t:

    # position control loop
    if timerPositionCtrl.isEllapsed(t):

        potentialValue = pot.value([robot.x, robot.y])

        # phase 0 : approche en ligne droite jusqu'au contour
        if phase == 0:
            Vr = Vcontour
            thetar = theta0
            if (potentialValue >= fSeuil) != dedans:
                xEntree, yEntree = robot.x, robot.y
                allerVers(xEntree, yEntree)
                fPrev = potentialValue
                phase = 1

        # phase 1 : tour du contour f = fSeuil, nuage a gauche
        elif phase == 1:
            # on n'enregistre que les points vraiment sur le contour (pas quand le robot rejoint le contour)
            if abs(potentialValue - fSeuil) < tolContour:
                contourX.append(robot.x)
                contourY.append(robot.y)
                contourTheta.append(robot.theta)

            Vr = Vcontour
            thetar = robot.theta - kpContour * (potentialValue - fSeuil) - kdContour * (potentialValue - fPrev) / positionCtrlPeriod
            fPrev = potentialValue

            dEntree = math.hypot(robot.x - xEntree, robot.y - yEntree)
            if dEntree > distEloigne:
                eloigne = True
            if eloigne and dEntree < distFinTour:
                xc, yc, R = plusGrandCercle(contourX, contourY, contourTheta)
                if tourInitial is not None:
                    # source de coin : on memorise son cercle et on retourne finir le tour du nuage initial
                    if R > RsourceCoin:
                        xSourceCoin, ySourceCoin, RsourceCoin = xc, yc, R
                    contourX, contourY, contourTheta, xEntree, yEntree, eloigne = tourInitial
                    tourInitial = None
                    allerVers(xDepart, yDepart)
                    phase = 3
                elif not all(coinFait):
                    # coin pas encore teste (point le plus proche = point d'entree)
                    partirVersCoin(coinFait.index(False))
                else:
                    # tour initial complet : on garde le plus grand cercle (nuage initial ou source de coin)
                    if RsourceCoin > R:
                        xc, yc = xSourceCoin, ySourceCoin
                    # aller au centre estime
                    allerVers(xc, yc)
                    phase = 4

            # nuage initial : au point le plus proche d'un coin, on part le verifier
            elif tourInitial is None and eloigne and math.hypot(robot.x - xDepart, robot.y - yDepart) > distEloigne:
                for i in range(len(coins)):
                    d = math.hypot(coins[i][0] - robot.x, coins[i][1] - robot.y)
                    # coin a droite du robot = cote exterieur (le nuage est a gauche)
                    aDroite = math.cos(robot.theta) * (coins[i][1] - robot.y) - math.sin(robot.theta) * (coins[i][0] - robot.x) < 0
                    if not coinFait[i] and approcheCoin[i] and d > dCoinPrec[i] and aDroite:
                        partirVersCoin(i)
                        break
                    if dCoinPrec[i] is not None:
                        approcheCoin[i] = d < dCoinPrec[i]
                    dCoinPrec[i] = d

        # phase 2 : vers le coin, jusqu'a une nouvelle source ou a moins de Rarret du coin
        elif phase == 2:
            Vr = Vcontour
            thetar = math.atan2(WPManager.yr - robot.y, WPManager.xr - robot.x)
            if potentialValue < fSeuil:  # sorti de la zone de depart
                sorti = True
            if sorti and potentialValue >= fSeuil:
                # nouvelle source : on en fait le tour
                tourInitial = (contourX, contourY, contourTheta, xEntree, yEntree, eloigne)
                contourX, contourY, contourTheta = [], [], []
                xEntree, yEntree = robot.x, robot.y
                allerVers(xEntree, yEntree)
                eloigne = False
                fPrev = potentialValue
                phase = 1
            elif WPManager.distanceToCurrentWP(robot.x, robot.y) < max(Rarret, distFinTour):
                allerVers(xDepart, yDepart)
                phase = 3

        # phase 3 : retour au point de depart sur le contour, puis reprise du tour
        elif phase == 3:
            Vr = min(kpPos * WPManager.distanceToCurrentWP(robot.x, robot.y), Vcontour)
            thetar = math.atan2(WPManager.yr - robot.y, WPManager.xr - robot.x)
            if WPManager.distanceToCurrentWP(robot.x, robot.y) < epsilonWP:
                allerVers(xEntree, yEntree)
                fPrev = potentialValue
                phase = 1

        # phase 4 : aller au centre estime, phase 5 : recherche pas a pas, phase 6 : aller au pic
        else:
            if WPManager.distanceToCurrentWP(robot.x, robot.y) < epsilonWP:
                if phase == 6:
                    print("Pic trouvé    : f = %.3f en (%.3f, %.3f)" % (pot.value([robot.x, robot.y]), robot.x, robot.y))
                    print("Pic théorique : f = %.3f en (%.3f, %.3f)" % (pot.value(pot.mu1), pot.mu1[0], pot.mu1[1]))
                    break
                if phase == 4:
                    # centre atteint : debut de la recherche
                    xMeil, yMeil, fMeil = robot.x, robot.y, potentialValue
                    voisins, ameliore = voisinsDe(xMeil, yMeil, pas), False
                    phase = 5
                else:
                    # phase 5 : un voisin vient d'etre mesure
                    if potentialValue > fMeil:
                        xMeil, yMeil, fMeil = robot.x, robot.y, potentialValue
                        ameliore = True
                    if not voisins:
                        # les 4 voisins sont mesures : si aucun n'est meilleur, on divise le pas par 2
                        if not ameliore:
                            pas = pas / 2
                        voisins, ameliore = voisinsDe(xMeil, yMeil, pas), False
                if pas < pasMin:
                    allerVers(xMeil, yMeil)
                    phase = 6
                else:
                    allerVers(voisins[0][0], voisins[0][1])
                    voisins.pop(0)

            # velocity control input
            Vr = kpPos * WPManager.distanceToCurrentWP(robot.x, robot.y)

            # reference orientation
            thetar = math.atan2(WPManager.yr - robot.y, WPManager.xr - robot.x)

        while math.fabs(robot.theta - thetar) > math.pi:
            thetar = thetar + math.copysign(2 * math.pi, robot.theta)

    # orientation control loop
    if timerOrientationCtrl.isEllapsed(t):
        # angular velocity control input
        omegar = kpOrient * (thetar - robot.theta)

    # assign control inputs to robot
    robot.setV(Vr)
    robot.setOmega(omegar)

    # integrate motion
    robot.integrateMotion(dt)

    # store data to be plotted
    simu.addData(robot, WPManager, Vr, thetar, omegar, pot.value([robot.x, robot.y]))

# end of loop on simulation time


# close all figures
plt.close("all")

# generate plots
fig, ax = simu.plotXY(1)
pot.plot(noFigure=None, fig=fig, ax=ax)  # plot potential for verification of solution

simu.plotXYTheta(2)
# simu.plotVOmega(3)

simu.plotPotential(4)

simu.plotPotential3D(5)

# show plots
plt.show()


# # Animation *********************************
fig = plt.figure()
ax = fig.add_subplot(111, aspect='equal', autoscale_on=False, xlim=(-25, 25), ylim=(-25, 25))
ax.grid()
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')

robotBody, = ax.plot([], [], 'o-', lw=2)
robotDirection, = ax.plot([], [], '-', lw=1, color='k')
wayPoint, = ax.plot([], [], 'o-', lw=2, color='b')
time_template = 'time = %.1fs'
time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)
potential_template = 'potential = %.1f'
potential_text = ax.text(0.05, 0.1, '', transform=ax.transAxes)
WPArea, = ax.plot([], [], ':', lw=1, color='b')

thetaWPArea = np.arange(0.0, 2.0 * math.pi + 2 * math.pi / 30.0, 2.0 * math.pi / 30.0)
xWPArea = WPManager.epsilonWP * np.cos(thetaWPArea)
yWPArea = WPManager.epsilonWP * np.sin(thetaWPArea)

def initAnimation():
     robotDirection.set_data([], [])
     robotBody.set_data([], [])
     wayPoint.set_data([], [])
     WPArea.set_data([], [])
     robotBody.set_color('r')
     robotBody.set_markersize(20)
     time_text.set_text('')
     potential_text.set_text('')
     return robotBody, robotDirection, wayPoint, time_text, potential_text, WPArea

def animate(i):
     robotBody.set_data([simu.x[i]], [simu.y[i]])
     wayPoint.set_data([simu.xr[i]], [simu.yr[i]])
     WPArea.set_data(simu.xr[i] + xWPArea.transpose(), simu.yr[i] + yWPArea.transpose())
     thisx = [simu.x[i], simu.x[i] + 0.5 * math.cos(simu.theta[i])]
     thisy = [simu.y[i], simu.y[i] + 0.5 * math.sin(simu.theta[i])]
     robotDirection.set_data(thisx, thisy)
     time_text.set_text(time_template % (i * simu.dt))
     potential_text.set_text(potential_template % (pot.value([simu.x[i], simu.y[i]])))
     return robotBody, robotDirection, wayPoint, time_text, potential_text, WPArea

# only animate simulated steps (arrays are NaN-padded after the break), subsampled
nSteps = int(np.count_nonzero(~np.isnan(simu.x)))
frameStep = 50  # one frame every 50*dt = 0.5 s
frames = np.arange(1, nSteps, frameStep)

ani = animation.FuncAnimation(fig, animate, frames, interval=40, blit=True, init_func=initAnimation, repeat=False)
print("Saving robot.gif (%d frames)..." % len(frames))
ani.save('robot.gif', writer='pillow', fps=25)
print("robot.gif saved")

# Show live window
plt.show()
