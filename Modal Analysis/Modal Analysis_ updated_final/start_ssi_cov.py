import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd
import openpyxl
import os
import os.path as path

os.system('cls' if os.name == 'nt' else 'clear')
plt.close('all')

# jump to file path, to avoid wrong working directory
filepath = path.abspath(path.dirname('start_ssi_cov.py'))

# Load configuration
configfile = r'C:\Users\jvent\Sciebo\LowCost_MeasurementSystem-Library\Organisation\Library\Python-Code\Modal Analysis\Modal Analysis_ updated_final\ma_start_neu_1.xlsx'
input = pd.read_excel(configfile, skiprows=1)
variants = input.shape[0]

for runs in range(variants):

    if input.iloc[runs, 25] == 'yes':

        # start time for protocol
        import time
        start_time = time.time()
        logs = {'date': time.strftime('%Y-%m-%d', time.localtime()),
                'start': time.strftime('%H:%M:%S', time.localtime())}
        plt.close('all')

        # Load settings and data
        from loadconfig_new import loadconfig_new
        settings, data = loadconfig_new(runs, input)

        # Data preprocessing
        from data_preprocessing import data_preprocessing
        settings, data = data_preprocessing(data, settings)

        # Setting of non-selected parameters
        from order_timeshifts import order_timeshifts
        settings = order_timeshifts(settings)

        # Calculation:

        # Apply bandpass filter to data
        from filtersignal import filtersignal
        if settings['bandpass']['use'] == 'yes':
            data = filtersignal(data, settings['bandpass']['filterband'])

        # Generate Hankel matrix
        from mw_hankel import mw_hankel
        results = {}
        results['H0'], results['H1'] = mw_hankel(data['data'], settings['timeshifts'])

        # Reconstruct hankel matrix from given number of sub-matrices
        if settings['submatrices']['use'] == 'yes':
            U, S, V = svd(results['H0'])
            sumsubmatrix = np.zeros_like(results['H0'])

            for nn in range(settings['submatrices']['num']):
                sumsubmatrix += S[nn] * np.outer(U[:, nn], V[:, nn])

            results['H0'] = sumsubmatrix

        # Calculate modal analysis
        from mshm_ssi_cov import mshm_ssi_cov
        results, logs = mshm_ssi_cov(data, settings, results, logs)

        # Cluster results
        if settings['clustering']['method'] == 'normal':
            from StartClustering import StartClustering
            results = StartClustering(results, settings)

        elif settings['clustering']['method'] == 'kmeans':
            from kmeansClustering import kmeansClustering
            results, settings = kmeansClustering(results, settings)

        # Calculate statistics
        from statistics import statistics
        results = statistics(results, data['data'])

        # Save data
        logs['duration'] = time.time() - start_time
        logs['end'] = time.strftime('%H:%M:%S', time.localtime())

        from savedata import savedata
        settings = savedata(settings, logs, data, results)

        # Plot section
        if settings['stab_save'] == 'yes':
            from visualization import visualization
            visualization(results, settings, logs, data, '2d')
            visualization(results, settings, logs, data, '3d')
            visualization(results, settings, logs, data, 'mac')

        settings['datapath'] = path.abspath(path.dirname('start_ssi_cov.py'))

        # Create data archive
        from archive import archive
        settings = archive(settings, results)

        # Write protocol
        from protocol import protocol
        protocol(settings, logs, data)

        # Opening and updating the settings in the Excel sheet
        wb = openpyxl.load_workbook(configfile)
        sheet = wb.active

        column_index = None
        for col_idx, col in enumerate(sheet.iter_cols(min_row=1, max_row=1), 1):
            if col_idx == 26:  # Check if the column index is 26
                column_index = col_idx
                break

        # Update the cell under "Calculate results" only if a valid column_index is found
        if column_index is not None:
            sheet.cell(row=runs + 3, column=column_index, value='no')
            # Save the modified workbook
            wb.save(configfile)
        else:
            print("Column with index 26 not found in the header.")