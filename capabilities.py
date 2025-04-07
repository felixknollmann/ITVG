"""
capabilities.py

show some of the capabilities of ITVG

4/1/25

Dave Reens

"""

from ElectricBoogaloo import VoltageCalculator
from pprint import pprint as ppr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib as mpl

import matplotlib.animation as animation
from matplotlib.animation import PillowWriter

cmap = mpl.colormaps['plasma']


# First I want to show some of the coeffs ITVG calculates for the standard trap.
E = VoltageCalculator()
v1 = E.get_voltages()

def print_matrix(matrix):
    for row in matrix:
        print("\t".join([f'{v:.2e}' for v in row]))
print('Underlying Matrix:')
print_matrix(E.generator.CMats[(0,0,50)].tolist())


# Now I want to show that all angles can be solved. It'd be ideal to make a GIF.
# Let's see if matplotlib is up to the task.
allvoltages = [E.get_standard_voltages(angle=a) for a in range(0,180,5)]

# Above is a list of dictionaries. Let's get it into a double array.
unpackvoltages = [[a[k] for k in range(1,21)] for a in allvoltages]
#print('matrix of voltages v angles:')
#print_matrix(unpackvoltages)

# And then a numpy array
npvoltages = np.array(unpackvoltages)

# I want to keep track of color range of each electrode for coloring.
lowRange = np.min(npvoltages,0)
hiRange = np.max(npvoltages,0)

# Function to decide color based on the range for that electrode
def getColor(elec,value):
    h = hiRange[elec]
    l = lowRange[elec]
    return cmap((value-l)/(h-l))

# Setup a figure with two axes, the left taller than the right.
fig, (ax0, ax1) = plt.subplots(1, 2, width_ratios=[1, 2], figsize=(10, 8))

# wspace adds some extra space between them for all the legends.
plt.subplots_adjust(wspace=0.5)

# suptitle is the overarching title for all subplots
fig.suptitle(f'Tune Tilt Angle = {0}$^\circ$')

# This function has to make the figure look how we want for one frame of the final GIF
def animate(a):

    # Clear any previous plots
    ax0.clear()
    ax1.clear()

    # Reapply labels
    fig.suptitle(f'Tune Tilt Angle = {a}$^\circ$')
    ax0.set_title('Electrode Voltages')
    ax1.set_title('Potential in XZ plane')
    ax1.set_xlabel('X axis (micron)')
    ax1.set_ylabel('Z axis (micron)')
    ax0.set_xlabel('X axis (micron)')
    ax0.set_ylabel('Y axis (micron)')

    # Create rectangle patches for electrodes, color according to their range over angles.
    # I couldn't exactly remember the RF rail width in the Lincoln Standard, so I guessed.
    # TODO. Put in the exact geometry.
    #  Okay- rails are 13 um wide, not 12. I changed that.
    #  But the finger electrodes are actually a full 147 um away from trap axis. Right now it's only 70 um in the figure.
    #  I'll leave this wrong for now so I don't have to totally rejigger the figure. But it's noted here.
    for elec in range(1,10): # Do one side of the trap bottom to top
        col = getColor(elec-1,npvoltages[int(a/5),elec-1])
        col_r = tuple([1-c for c in col[:-1]]+[1])
        rect = patches.Rectangle((70, -660+elec*120), 120, 120, facecolor=col, edgecolor="black", linewidth=2)
        ax0.add_patch(rect)
        ax0.text(x=120, y=-600+elec*120, s=f'{npvoltages[int(a/5),elec-1]:.1f}', ha='center', va='center', color=col_r)

    for elec in [10,11]: # Do the rails
        col = getColor(elec-1,npvoltages[int(a/5),elec-1])
        col_r = tuple([1-c for c in col[:-1]]+[1])
        rect = patches.Rectangle((2-(elec-10)*17,-540), 13, 1080, facecolor=col, edgecolor="black", linewidth=2)
        ax0.add_patch(rect)
        ax0.text(x=-(elec-10.5)*90, y=-510, s=f'{npvoltages[int(a/5),elec-1]:.1f}', ha='center', va='center', color="black")

    for elec in range(12,21): # Do the other side top to bottom
        col = getColor(elec-1,npvoltages[int(a/5),elec-1])
        col_r = tuple([1-c for c in col[:-1]]+[1])
        rect = patches.Rectangle((-190, 540-(elec-11)*120), 120, 120, facecolor=col, edgecolor="black", linewidth=2)
        ax0.add_patch(rect)
        ax0.text(x=-120, y=600-(elec-11)*120, s=f'{npvoltages[int(a/5),elec-1]:.1f}', ha='center', va='center', color=col_r)

    # Set plot limits
    ax0.set_xlim(-170, 170)
    ax0.set_ylim(-530, 530)

    # Now I want a plot that shows the angle of the trap.
    # Need to look along RF axis at Electric fields.
    # Need to take a slice of unit potentials and compute the gradient.
    # Well maybe its enough to just get the potential. It'll show a saddle.
    # Yeah that'll be prettier than a vector plot anyway

    # Get the list of points in X,Z (Y always 0) where the potential will be evaluated
    xlist = np.linspace(-10,10,21)
    zlist = np.linspace(40,60,21)
    lattice_points = E.generator.cartesian_product_ysort(xlist, [0], zlist)

    # Take the weighted sum of the potential due to each electrode, weighted of course by
    # the voltage that electrode is charged to as stored in the npvoltages array.
    pot = 0
    for e in range(1,21):
        pot += E.generator.unit_potentials[e](lattice_points)*npvoltages[int(a/5),e-1]

    # Need to reshape the potential and the array of points to be square for the contourf
    # matplotlib function
    fixer = lambda x:np.reshape(x,(21,21))
    pot = fixer(pot)
    x = fixer(lattice_points[:,0])
    z = fixer(lattice_points[:,2])

    # Let's define potential to be zero at zero in the center for all frames
    pot = pot - pot[10,10]

    # Here's the actual plot. Note I've fixed levels to run from -20 to +20 mV.
    ax1.contourf(x,z,pot, levels = np.linspace(-.02,.02,9))


# This defines an animation based on evaluations of the animate function
ani = animation.FuncAnimation(fig, animate, range(0,180,5), interval=500, blit=False, repeat=True)

# Write the animation and save as GIF
writer = PillowWriter(fps=2)
ani.save('trap_rotation.gif', writer=writer)




# E.specify_fixed_voltages({16:-24})
# v2 = E.get_voltages()
# v3 = {k:i-j for k,i,j in zip(v1.keys(),v1.values(),v2.values())}
# E.get_coefficients(v3)
# #E.get_voltages(R=[(0,1,50)])
# #print(E.get_voltages(R=[(0,1.00001,50)])[1]-E.get_voltages(R=[(0,1,50)])[1])
# out = E.get_trap_frequency((0,0,50),v1,{'RF':(50,37)},'sr88')