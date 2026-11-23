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
tf = 500.0
dt = 0.01
simu = rob.RobotSimulation(robot, t0, tf, dt)


# initialize control inputs
Vr = 0.0
thetar = 0.0
omegar = 0.0

firstIter = True


# suivi du contour
fSeuil = 240.0       # niveau du contour
Vcontour = 1.0       # vitesse pendant l'approche et le tour (m/s)
kpContour = 0.06     # gain sur l'ecart f - fSeuil
kdContour = 0.08     # gain sur df/dt
distEloigne = 5.0    # le robot doit d'abord s'eloigner du point d'entree (m)
distFinTour = 1.5    # fin du tour quand il revient a cette distance (m)

# decoupage du contour en arcs
nFenetre = 10        # fenetre de points pour mesurer la variation de cap
seuilVirage = 0.3    # baisse de cap (rad) qui signale un coin (virage a droite)
nbPtsMin = 50        # arcs plus courts ignores

# finition
rLosange = 2.0       # demi-diagonale du losange autour du centre estime (m)


# donnees de la mission
phase = 0
fPrev = 0.0
eloigne = False
dedans = pot.value([x0, y0]) >= fSeuil
contourX = []
contourY = []
contourTheta = []
mesX = []
mesY = []
mesF = []


# centre de l'arc de plus grand rayon
def plusGrandCercle(contourX, contourY, contourTheta):
    # coins : le cap diminue sur la fenetre (virage a droite)
    N = len(contourX)
    coin = [False] * N
    for k in range(nFenetre, N):
        if contourTheta[k] - contourTheta[k - nFenetre] < -seuilVirage:
            for j in range(k - nFenetre, k + 1):
                coin[j] = True

    # arcs : suites de points hors des coins
    arcs = []
    arc = []
    for k in range(N):
        if coin[k]:
            arcs.append(arc)
            arc = []
        else:
            arc.append(k)
    arcs.append(arc)

    # cercle x^2 + y^2 + D x + E y + F = 0 sur chaque arc, on garde le plus grand rayon
    Rmax = 0.0
    for arc in arcs:
        if len(arc) >= nbPtsMin:
            X = np.array(contourX)[arc]
            Y = np.array(contourY)[arc]
            M = np.column_stack([X, Y, np.ones_like(X)])
            D, E, F = np.linalg.lstsq(M, -(X**2 + Y**2), rcond=None)[0]
            R = math.sqrt(D**2 / 4 + E**2 / 4 - F)
            if R > Rmax:
                Rmax = R
                xc = -D / 2
                yc = -E / 2
    return xc, yc


# sommet du paraboloide f = a + b x + c y + d x^2 + e xy + g y^2
def sommetParaboloide(X, Y, F):
    X = np.array(X)
    Y = np.array(Y)
    A = np.column_stack([np.ones_like(X), X, Y, X**2, X * Y, Y**2])
    a, b, c, d, e, g = np.linalg.lstsq(A, np.array(F), rcond=None)[0]
    xPic, yPic = np.linalg.solve([[2 * d, e], [e, 2 * g]], [-b, -c])
    return xPic, yPic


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
                WPManager.WPList.append([robot.x, robot.y])  # point d'entree
                WPManager.switchToNextWP()
                fPrev = potentialValue
                phase = 1

        # phase 1 : tour du contour f = fSeuil, nuage a gauche
        elif phase == 1:
            contourX.append(robot.x)
            contourY.append(robot.y)
            contourTheta.append(robot.theta)

            Vr = Vcontour
            thetar = robot.theta - kpContour * (potentialValue - fSeuil) - kdContour * (potentialValue - fPrev) / positionCtrlPeriod
            fPrev = potentialValue

            dEntree = WPManager.distanceToCurrentWP(robot.x, robot.y)
            if dEntree > distEloigne:
                eloigne = True
            if eloigne and dEntree < distFinTour:
                xc, yc = plusGrandCercle(contourX, contourY, contourTheta)
                # losange autour du centre estime
                WPManager.WPList = [[xc + rLosange, yc], [xc, yc + rLosange], [xc - rLosange, yc], [xc, yc - rLosange], [xc + rLosange, yc]]
                WPManager.switchToNextWP()
                phase = 2

        # phase 2 : aller au losange, phase 3 : parcourir le losange, phase 4 : aller au pic
        else:
            if phase == 3:
                mesX.append(robot.x)
                mesY.append(robot.y)
                mesF.append(potentialValue)

            if WPManager.distanceToCurrentWP(robot.x, robot.y) < epsilonWP:
                if phase == 4:
                    print("Pic trouvé    : f = %.3f en (%.3f, %.3f)" % (pot.value([robot.x, robot.y]), robot.x, robot.y))
                    print("Pic théorique : f = %.3f en (%.3f, %.3f)" % (pot.value(pot.mu1), pot.mu1[0], pot.mu1[1]))
                    break
                if WPManager.isWPListEmpty():
                    xPic, yPic = sommetParaboloide(mesX, mesY, mesF)
                    WPManager.WPList.append([xPic, yPic])
                    phase = 4
                else:
                    phase = 3
                WPManager.switchToNextWP()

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

"""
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
frameStep = 20  # one frame every 20*dt = 0.2 s
frames = np.arange(1, nSteps, frameStep)

ani = animation.FuncAnimation(fig, animate, frames, interval=40, blit=True, init_func=initAnimation, repeat=False)
print("Saving robot.gif (%d frames)..." % len(frames))
ani.save('robot.gif', writer='pillow', fps=25)
print("robot.gif saved")

# Show live window
plt.show()
"""