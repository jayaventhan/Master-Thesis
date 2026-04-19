import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

def stability_diagramm_2d(data, settings, logs, results):
    results.fall_red[results.fall_red==0] = np.nan
    results.Dall_red[results.Dall_red==0] = np.nan
    results.FoundFrequencies[results.FoundFrequencies==0] = np.nan
    results.FoundDampings[results.FoundDampings==0] = np.nan

    # Plot Spektren
    for ii in range(data.data.shape[1]):
        amp, results.fspec = welch(data.data[:,ii], [], [], len(data.data[:,ii]), data.decfreq)
        amp = amp / np.max(amp)
        results.aspec[:,ii] = 10 * np.log10(amp)
    amp = None

    # Mean of Welch-spectrum
    if data.data.shape[1] > 1:
        results.mean_aspec = np.mean(results.aspec, axis=1)
    else:
        results.mean_aspec = results.aspec[:,0]

    # Normierung der Amplitude auf die Ordnung
    results.mean_aspec = (settings.maxorder-1) * (results.mean_aspec - np.min(results.mean_aspec)) / (np.max(results.mean_aspec) - np.min(results.mean_aspec)) + 1
    results.aspec = (settings.maxorder-1) * (results.aspec - np.min(np.min(results.aspec))) / (np.max(np.max(results.aspec)) - np.min(np.min(results.aspec))) + 1

    stab = plt.figure('Stability diagram 2D PJ-Name: ' + settings.pjname + ' Calc.Date: ' + logs.date + ' ' + logs.start, visible='on')
    ax1 = plt.gca()
    ax1.set_yscale('linear')
    ax1.set_ylabel('PSD [dB] \leftarrow', fontsize=14, fontname='times new roman')
    ax1.set_xlabel('Frequency [Hz] \rightarrow', fontsize=14, fontname='times new roman')
    ax1.set_title('Stability diagram ' + settings.pjname + ' Date ' + logs.date)
    ax1.set_ylim(1, settings.maxorder)
    ax1.plot(results.fspec, results.mean_aspec, color=[80/255, 80/255, 80/255], linestyle='-')
    legend_labels = ['Average Spectrum', 'Pole']

    for nn in range(data.data.shape[1]):
        ax1.plot(results.fspec, results.aspec[:,nn], color=[177/255, 177/255, 176/255, 0.8], linestyle='-', marker='none')
        if nn > len(settings.channelname):
            legend_labels.append('no channelname')
        else:
            legend_labels.append(settings.channelname[nn])

    ax2 = ax1.twinx()
    ax2.set_yscale('linear')
    ax2.set_ylabel('Order \leftarrow')
    ax2.plot(results.fall_red, np.arange(1, settings.maxorder), linestyle='none', marker='.', color=[0, 117/255, 187/255])

    ax1.legend(legend_labels)

    for iFig, fig in enumerate(plt.get_fignums()):
        FigHandle = plt.figure(fig)
        ax = FigHandle.get_axes()[0]
        FigName = ax.get_title()
        FigName = FigName.get_text()
        FigHandle.savefig(settings.savepath + '/' + FigName + '.fig')

    plt.show()
