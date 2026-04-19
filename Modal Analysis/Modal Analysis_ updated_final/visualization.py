

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
import os

def visualization(results, settings, logs, data, mode):
    if settings['mtn']['use'] == "yes":
        frequency = results['mtn_frequency']
        damping = results['mtn_damping']
    else:
        frequency = results['fall_red']
        damping = results['Dall_red']

    if mode == "3d":
        # Remove zero padding in cluster results -> NaN
        frequency[frequency == 0] = np.nan
        damping[damping == 0] = np.nan
        results['FoundFrequencies'][results['FoundFrequencies'] == 0] = np.nan
        results['FoundDampings'][results['FoundDampings'] == 0] = np.nan

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        p = []

        # MATLAB-like colors
        pole_color = (0, 117 / 255, 187 / 255)  # Light blue for 'Pole Reduziert'
        edge_color = (177 / 255, 177 / 255, 176 / 255)
        cluster_colors = ['r', 'g', 'b', 'm', 'c']  # MATLAB default colors

        # Create a scatter plot for 'Pole Reduziert' that will be visible
        pole_reduziert = ax.scatter(frequency[0, :],
                                    np.zeros_like(frequency[0, :]),
                                    damping[0, :],
                                    marker='o',
                                    facecolors=pole_color,
                                    edgecolors=edge_color,
                                    alpha=0.3,
                                    label='Pole Reduziert')

        for ii in range(settings['maxorder'] - 1, 0, -1):  # Start from 1 to avoid duplicating the first row
            ax.scatter(frequency[ii, :], ii * np.ones(frequency[ii, :].shape), damping[ii, :],
                       marker='o', facecolors=pole_color, edgecolors=edge_color,
                       alpha=0.3)

        legend_handles = [pole_reduziert]
        legend_labels = ['Pole Reduziert']

        for k in range(results['FoundFrequencies'].shape[1]):
            cluster_scatter = ax.scatter(
                results['FoundFrequencies'][:, k],
                results['FoundOrders'][:, k],
                results['FoundDampings'][:, k],
                s=10,
                color=cluster_colors[k % len(cluster_colors)],
                marker='o',  # 'o' represents filled circles
            )

            legend_handles.append(cluster_scatter)
            legend_labels.append(
                f'Cluster {k + 1} F-Mean {np.nanmean(results["FoundFrequencies"][:, k]):.4f}'
                f' F-Std {np.nanstd(results["FoundFrequencies"][:, k], ddof=1):.7f} '
                f' D-Mean {np.nanmean(results["FoundDampings"][:, k]):.7f}'
                f' D-Std {np.nanstd(results["FoundDampings"][:, k], ddof=1):.7f}')

        # Create legend
        plt.legend(legend_handles, legend_labels, loc='upper center')

        ax.grid(True)
        ax.set_xlabel('Frequency$\\rightarrow$')
        ax.invert_xaxis()
        ax.set_ylabel('Order$\\rightarrow$')
        ax.invert_yaxis()
        ax.set_zlabel('Damping$\\rightarrow$')
        plt.title(f'Stability diagram 3D {settings["pjname"]} Date {logs["date"]}')
        ax.set_ylim(0, settings["maxorder"])
        ax.set_xlim(0, settings["freqband"])
        ax.set_zlim(0, 0.1)
        ax.set_xticks(np.arange(0, settings["freqband"], 50))
        ax.set_yticks(np.arange(0, settings["maxorder"], 5))
        ax.set_zticks([0, 0.02, 0.04, 0.06, 0.08, 0.1])
        ax.view_init(20, -120)
        plt.show()

        for iFig in plt.get_fignums():
            FigHandle = plt.figure(iFig)
            ax = FigHandle.gca()
            FigName = ax.get_title()
            FigHandle.savefig(f"{settings['savepath']}/{FigName}.png")

    ###########################################
    if mode == "2d":
        frequency[frequency == 0] = np.nan
        damping[damping == 0] = np.nan
        results['FoundFrequencies'][results['FoundFrequencies'] == 0] = np.nan
        results['FoundDampings'][results['FoundDampings'] == 0] = np.nan

        # Plot Spektren
        results['fspec'] = []
        results['aspec'] = []
        for ii in range(data['data'].shape[1]):
            f, amp = welch(data['data'][:, ii], fs=data['decfreq'], window='hamming', nperseg=len(data['data'][:, ii])/8, nfft=len(data['data'][:, ii]))
            amp = np.array(amp)
            amp = amp / np.max(amp)
            results['fspec'] = f[:,np.newaxis]
            results['aspec'].append(10 * np.log10(amp))

        results['aspec'] = np.transpose(np.array(results['aspec']))

        # Mean of Welch-spectrum
        if data['data'].shape[1] > 1:
            results['mean_aspec'] = np.mean(np.transpose(results['aspec']), axis=0)
        else:
            results['mean_aspec'] = results['aspec'][:, 0]

        # Normierung der Amplitude auf die Ordnung
        results['mean_aspec'] = (settings['maxorder'] - 1) * \
                                (results['mean_aspec'] - np.min(results['mean_aspec'])) / \
                                (np.max(results['mean_aspec']) - np.min(results['mean_aspec'])) + 1
        results['aspec'] = (settings['maxorder'] - 1) * (results['aspec'] - np.min(np.min(results['aspec']))) / \
                           (np.max((np.max(results['aspec']) - np.min(results['aspec'])))+ 1)

        # Create plot
        # Initialize lists for plot objects and legend labels
        p = []
        legendcell = []
        fig, ax1 = plt.subplots()
        fig.suptitle(f"Stability diagram {settings['pjname']} Date {logs['date']}")
        # Create second y-axis
        ax2 = ax1.twinx()

        # Set color for right y-axis
        ax2.tick_params(axis='y', colors=[80 / 255, 80 / 255, 80 / 255])

        # Plot aspec for each channel
        for nn in range(data['data'].shape[1]):
            p.append(ax2.plot(results['fspec'], results['aspec'][:, nn],
                              color=[177 / 255, 177 / 255, 176 / 255, 0.8],
                              linestyle='-', marker='None')[0] )

            if nn >= len(settings['channelname']):
                legendcell.append(f'Channel {nn + 1}')
            else:
                legendcell.append(settings['channelname'][nn])

        # Plot mean_aspec
        p.append(ax2.plot(results['fspec'], results['mean_aspec'], color=[80 / 255, 80 / 255, 80 / 255],
                                  linestyle='-')[0])
        legendcell.append('Average Spectrum')

        # Add 'Pole' to the legend
        p.append(ax1.plot([], [], 'b.', label='Pole')[0])  # Empty plot for 'Pole'
        legendcell.append('Pole')

        # Plot the actual poles
        ax1.plot(frequency, range(1, settings['maxorder'] + 1), 'b.', markersize=2)

        # Set x and y limits to start from 0,0
        x_max = max(settings['freqband'], np.max(results['fspec']))
        y_max = max(settings['maxorder'], np.max(results['mean_aspec']))

        ax1.set_xlim(0, x_max)
        ax1.set_ylim(0, settings['maxorder'])
        ax2.set_ylim(0, y_max)

        # Set labels
        ax1.set_xlabel('Frequency [Hz] -->', fontsize=12)
        ax1.set_ylabel(' Order <--', fontsize=12)
        ax2.set_ylabel('PSD [dB]  -->', fontsize=12)

        # Set legend
        plt.legend(p, legendcell)
        plt.show()

        plt.savefig(
            os.path.join(settings['savepath'], f"Stability diagram {settings['pjname']} Date {logs['date']}.png"))

#################################
    if mode == "mac":
        # Calculate MAC
        n_sets, n_points, n_modes = results['FoundModeShapes'].shape

        MAC = np.zeros((n_sets, n_sets))

        for i in range(n_sets):
            for j in range(n_sets):
                mac = 0
                num = 0
                for k in range(n_points):
                    mode_shape_i = results['FoundModeShapes'][i, k, :]
                    mode_shape_j = results['FoundModeShapes'][j, k, :]
                    # Calculate MAC part
                    mac_part = np.abs(np.dot(mode_shape_i, np.conjugate(mode_shape_j).T) ** 2 / (
                            np.dot(mode_shape_i, np.conjugate(mode_shape_i).T) *
                            np.dot(mode_shape_j, np.conjugate(mode_shape_j).T)
                    ))

                    if not np.isnan(mac_part):
                        mac += mac_part
                        num += 1

                # Assign the average MAC value to the matrix
                MAC[i, j] = mac / num if num > 0 else 0


        MAC = np.round(MAC, 4)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        xpos, ypos = np.meshgrid(np.arange(MAC.shape[0]), np.arange(MAC.shape[1]), indexing="ij")
        xpos = xpos.flatten()
        ypos = ypos.flatten()
        zpos = np.zeros_like(xpos)
        dx = dy = 0.8
        dz = MAC.flatten()

        #-------------------------------#
        # Additional codes for getting the color transition of color maps similar to matlab
        cmap_jet = plt.cm.jet

        for i in range(len(xpos)):
            i_index, j_index = divmod(i, MAC.shape[0])
            normalized_value = MAC[i_index, j_index] / 1.0

            num_segments = 75
            gradient_values = np.linspace(0, normalized_value, num_segments)

            for j in range(num_segments):
                segment_height = normalized_value / num_segments
                color = cmap_jet(gradient_values[j])
                ax.bar3d(xpos[i], ypos[i], zpos[i] + j * segment_height, dx, dy, segment_height, shade=False,
                         color=color)
        #--------------------------------#

        sm = plt.cm.ScalarMappable(cmap=cmap_jet, norm=plt.Normalize(vmin=0, vmax=dz.max()))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.1)
        cbar.set_label('MAC Value')

        plt.title(f'MAC-Matrix {settings["pjname"]} Date {logs["date"]}')
        ax.view_init(35, -115)

        results['FoundFrequencies'][results['FoundFrequencies'] == 0] = float('nan')
        results['FoundDampings'][results['FoundDampings'] == 0] = float('nan')

        s = []
        for i in range(results['FoundFrequencies'].shape[1]):
            freq_mean = np.nanmean(results['FoundFrequencies'][:, i])
            damping_mean = np.nanmean(results['FoundDampings'][:, i])
            s.append(f'f={np.round(freq_mean, 4)}, d={np.round(damping_mean, 7)}')

        xtick_positions = np.arange(len(s))
        ytick_positions = np.arange(len(s))
        ax.set_xticks(xtick_positions)
        ax.set_yticks(ytick_positions)
        ax.set_xticklabels(s, rotation=0, verticalalignment='baseline', horizontalalignment='left')
        ax.set_yticklabels(s, rotation=0, verticalalignment='baseline', horizontalalignment='right')
        plt.show()
        for FigHandle in plt.get_fignums():
            FigName = plt.figure(FigHandle).axes[0].get_title()
            plt.figure(FigHandle).savefig(f'{settings["savepath"]}/{FigName}.png')

    return results

#def calculateMeanModeShapes(ModeShapes):
#     meanModeShapes = []
#     num = ModeShapes.shape[2]
#
#     for i in range(num):
#         mean = np.zeros(ModeShapes.shape[1], dtype=np.complex128)
#         ms = ModeShapes[:, :, i]
#
#         for j in range(ms.shape[1]):
#             count = 0
#             for k in range(ms.shape[0]):
#                 if np.real(ms[k, j]) != 0 and np.imag(ms[k, j]) != 0:
#                     if np.real(ms[k, j]) > 0:
#                         mean[j] += ms[k, j]
#                         count += 1
#                     else:
#                         mean[j] += (-1) * ms[k, j]
#                         count += 1
#             if count != 0:
#                 mean[j] /= count
#
#         meanModeShapes.append(mean)
#
#     return np.array(meanModeShapes)
#
# Example:
# meanModeShapes = calculateMeanModeShapes(ModeShapes)