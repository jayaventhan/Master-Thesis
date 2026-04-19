import matplotlib.pyplot as plt
import numpy as np
import os

def stability_diagram_3d(settings, logs, results):
    # Remove zeropadding in cluster results -> NaN
    results['fall_red'][results['fall_red'] == 0] = np.nan
    results['Dall_red'][results['Dall_red'] == 0] = np.nan
    results['FoundFrequencies'][results['FoundFrequencies'] == 0] = np.nan
    results['FoundDampings'][results['FoundDampings'] == 0] = np.nan

    fig = plt.figure()
    fig.canvas.set_window_title(f"Stability diagram 3D PJ-Name: {settings['pjname']} Calc.Date: {logs['date']} {logs['start']}")
    ax = fig.add_subplot(111, projection='3d')

    for ii in range(settings['maxorder'], 0, -1):
        ax.scatter3D(ii * np.ones_like(results['fall_red'][ii]), results['fall_red'][ii], results['Dall_red'][ii],
                     c='blue', marker='o', alpha=0.2, label='Pole Reduziert')

    for k in range(results['FoundFrequencies'].shape[1]):
        ax.scatter3D(results['FoundOrders'][:, k], results['FoundFrequencies'][:, k], results['FoundDampings'][:, k],
                     c='red', marker='o', s=25, label=f'Cluster {k} F-Mean {np.nanmean(results["FoundFrequencies"][:, k])} F-Std {np.nanstd(results["FoundFrequencies"][:, k])} D-Mean {np.nanmean(results["FoundDampings"][:, k])} D-Std {np.nanstd(results["FoundDampings"][:, k])}')

    ax.set_xlabel('Order <-')
    ax.set_ylabel('Frequency <-')
    ax.set_zlabel('Damping <-')
    ax.set_title(f"Stability diagram 3D {settings['pjname']} Date {logs['date']}")
    ax.grid(True)
    ax.legend()
    # Adjust font size and name
    plt.rcParams.update({'font.size': 12, 'font.family': 'times new roman'})

    # Get a reference to the current axis
    ax = plt.gca()

    # Set the view angle
    ax.view_init(elev=-115, azim=35)

    # Get a list of all open figures
    FigList = plt.get_fignums()

    # Save each figure
    for iFig in FigList:
        FigHandle = plt.figure(iFig)
        ax = FigHandle.axes[0]
        FigName = ax.get_title()
        FigName = FigName.get_text()
        FigHandle.savefig(os.path.join(settings['savepath'], f'{FigName}.fig'))