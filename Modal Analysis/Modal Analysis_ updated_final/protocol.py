import os
from openpyxl import load_workbook
from openpyxl import Workbook

# Save information about every run of the algorithm for better overview in the excel sheet
def protocol(settings, logs, data):
    # Arrange data to be saved in protocol
    protocol_data = [
        settings['pjname'],
        settings['subname'],
        settings['datapath'],
        settings['structpath'],
        settings['archivename'],
        logs['date'],
        logs['start'],
        logs['end'],
        logs['duration'],
        settings['multicore'],
        settings['redmethod'],
        str(settings['channel']),
        data['fs'],
        settings['freqband'],
        settings['maxorder'],
        settings['timeshifts'],
        settings['clustering']['method'],
        settings['clustering']['freqTol'],
        settings['clustering']['dampTol'],
        settings['clustering']['kmFreq'],
        settings['clustering']['kmDamp'],
        settings['stab_save'],
        settings['savepath'],
        settings['mtn']['use'],
        settings['mtn']['threshold'],
        settings['bandpass']['use'],
        settings['bandpass']['filterband'],
        settings['submatrices']['use'],
        settings['submatrices']['num']
    ]

    # Define the path for the protocol file
    proto_file_path = os.path.join('Ergebnisse', settings['pjname'], 'protocol.xlsx')
    protocol_file_path = os.path.join(settings['datapath'], proto_file_path)

    if not os.path.isfile(protocol_file_path):
        title = [
            "Projectname", 'Subname', 'Rohdaten', 'Struct', 'Ergebniskürzel im Archiv', 'Datum',
            'Start Berechnung', 'Ende Berechnung', 'Dauer Berechnung in [s]', 'Multicore',
            'Methode zur Ordnungsreduzierung', 'Kanäle', 'Abtastfrequenz', 'Frequenzbereich', 'Ordnung',
            'Timeshifts', 'Methode Clustering', 'Toleranz Frequenz', 'Toleranz Dämpfung',
            'kmeans Startfrequenzen', 'kmeans Startdämpfungen', 'StabPlot speichern', 'Ergebnispfad',
            'Nutzung Modale Transfernorm', 'Grenze Modale Transfernorm', 'Nutzung Bandpassfilter',
            'Frequenzbereich Bandpassfilter', 'Nutzung Submatrizen Hankelmatrix',
            'Anzahl Submatrizen Hankelmatrix'
        ]

        # Create a new workbook
        workbook = Workbook()

        # Create a worksheet and write the title
        worksheet = workbook.active
        worksheet.append(title)

        # Save the workbook
        workbook.save(protocol_file_path)

    # If the protocol file exists, append data to the Excel sheet
    workbook = load_workbook(protocol_file_path)
    worksheet = workbook.active

    # Append the data
    worksheet.append(protocol_data)

    # Save the updated workbook
    workbook.save(protocol_file_path)